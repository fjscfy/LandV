"""LiDAR MMD and Jensen–Shannon distance on the LandV-Bench validation split."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon


DATA = Path(__file__).parent / "data"
GRID_MIN = np.array([-50., -50., -3.23])
VOXEL = np.array([0.15625, 0.15625, 0.2])
GRID_SIZE = np.array([640, 640, 35])


def read_json(name):
    return json.loads((DATA / name).read_text())


def unproject(depth_m, valid_mask, beam):
    """Convert native LiDAR [ring, azimuth] ranges to sensor-frame XYZ in metres."""
    valid = np.asarray(valid_mask, dtype=bool)
    ring, col = np.nonzero(valid & np.isfinite(depth_m) & (depth_m > 0))
    azimuth = -np.pi + (col + 0.5) * (2 * np.pi / depth_m.shape[1])
    elevation = np.asarray(beam, dtype=np.float64)[ring]
    radius = depth_m[ring, col]
    horizontal = radius * np.cos(elevation)
    return np.column_stack((horizontal * np.cos(azimuth), horizontal * np.sin(azimuth),
                            radius * np.sin(elevation)))


def read_sweep(path):
    """Rasterize the original nuScenes five-float records, keeping the nearest return."""
    raw = np.fromfile(path, dtype='<f4').reshape(-1, 5)
    xyz = raw[:, :3].astype(np.float64)
    radii = np.linalg.norm(xyz, axis=1)
    rings = raw[:, 4]
    keep = (np.isfinite(radii) & (radii >= 0.5) & (radii <= 120) &
            np.isfinite(rings) & (np.abs(rings - np.rint(rings)) < 1e-5) &
            (np.rint(rings) >= 0) & (np.rint(rings) < 32))
    xyz = xyz[keep]
    yaw = (np.arctan2(xyz[:, 1], xyz[:, 0]) + np.pi) % (2 * np.pi)
    columns = np.floor(yaw * 1024 / (2 * np.pi)).astype(int) % 1024
    ranges = np.full((32, 1024), np.inf, dtype=np.float32)
    np.minimum.at(ranges, (np.rint(rings[keep]).astype(int), columns), radii[keep])
    valid = np.isfinite(ranges)
    ranges[~valid] = 0
    return ranges, valid


def bev_histogram(points):
    """Binary XYZ occupancy, then exact adaptive average pooling to a 100×100 BEV."""
    coords = ((points - GRID_MIN) / VOXEL).astype(np.int32)
    coords = coords[((coords >= 0) & (coords < GRID_SIZE)).all(axis=1)]
    # Collapse occupied voxels along Z; multiple returns in a voxel count once.
    cells = np.unique((coords[:, 0] * 640 + coords[:, 1]) * 35 + coords[:, 2])
    occupancy = np.bincount(cells // 35, minlength=640 * 640).reshape(640, 640)
    integral = np.pad(occupancy.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    start = np.arange(100) * 640 // 100
    end = ((np.arange(100) + 1) * 640 + 99) // 100
    occupied = (integral[np.ix_(end, end)] - integral[np.ix_(start, end)] -
                integral[np.ix_(end, start)] + integral[np.ix_(start, start)])
    # Match float32 adaptive_avg_pool3d rounding along Z, X, then Y.
    width = (end - start).astype(np.float32)
    return occupied.astype(np.float32) / np.float32(35) / width[:, None] / width[None, :]


def check_archive(npz, case, repeat, seed):
    required = {"scene": case["scene"], "tokens": case["tokens"], "repeat": repeat, "seed": seed}
    for key, value in required.items():
        if key not in npz or not np.array_equal(npz[key], value):
            raise ValueError(f"{case['scene']} repeat {repeat}: incorrect {key}")
    depth, valid = npz["depth_m"], npz["valid_mask"]
    if depth.shape != (17, 32, 1024) or valid.shape != depth.shape:
        raise ValueError("Expected [17,32,1024] depth_m and valid_mask")
    if not np.isfinite(depth).all() or not np.isin(valid, [0, 1]).all():
        raise ValueError("Nonfinite ranges or invalid validity mask")
    beam = npz["beam_elevation_rad"]
    if beam.shape != (32,) or not np.allclose(beam, read_json("beam_elevation_rad.json"), atol=1e-6, rtol=0):
        raise ValueError("LiDAR beam calibration differs from the benchmark")
    return depth, valid.astype(bool)


def kernel_mean(x, y, batch=256):
    xx = np.einsum("ij,ij->i", x, x)
    yy = np.einsum("ij,ij->i", y, y)
    total = 0.
    # Block rows so the full 9600×9600 Gram matrix is never held in memory.
    for i in range(0, len(x), batch):
        distance = xx[i:i+batch, None] + yy[None, :] - 2 * (x[i:i+batch] @ y.T)
        total += np.exp(-np.maximum(distance, 0) / 0.5).sum()
    return total / (len(x) * len(y))


def distances(pred, gt):
    a, b = [np.array(x, dtype=np.float64, copy=True).reshape(len(x), -1) for x in (pred, gt)]
    pooled_a, pooled_b = a.sum(0), b.sum(0)
    if pooled_a.sum() == 0 or pooled_b.sum() == 0:
        raise ValueError("JSD requires a nonempty occupied set on both sides")
    for histograms in (a, b):
        histograms /= np.maximum(histograms.sum(1, keepdims=True), 1e-12)
    mmd = kernel_mean(a, a) + kernel_mean(b, b) - 2 * kernel_mean(a, b)
    return {"mmd_x1e4": float(mmd * 1e4), "jsd": float(jensenshannon(pooled_a, pooled_b)),
            "predicted_sweeps": len(a), "reference_sweeps": len(b)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuscenes", type=Path, required=True, help="nuScenes v1.0-trainval root")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", help="Score just this scene for a smoke test")
    args = parser.parse_args()
    windows = read_json("windows.json")["cases"]
    seeds = read_json("seed_table.json")["scenes"]
    sweeps = read_json("lidar_files.json")
    beam = np.asarray(read_json("beam_elevation_rad.json"))
    selected = [c for c in windows if args.scene is None or c["scene"] == args.scene]
    if not selected:
        parser.error("Unknown scene")
    pred, gt = [], []
    for case in selected:
        scene = case["scene"]
        for filename in sweeps[scene][1:]:
            depth, valid = read_sweep(args.nuscenes / filename)
            gt.append(bev_histogram(unproject(depth, valid, beam)))
        for record in seeds[case["scene_token"]]["repeats"]:
            repeat = record["repeat"]
            with np.load(args.predictions / f"{scene}_r{repeat}.npz", allow_pickle=False) as z:
                depth, valid = check_archive(z, case, repeat, record["noise_seed"])
            for frame in range(1, 17):
                pred.append(bev_histogram(unproject(depth[frame], valid[frame], beam)))
    result = distances(pred, gt)
    result["scenes"] = len(selected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
