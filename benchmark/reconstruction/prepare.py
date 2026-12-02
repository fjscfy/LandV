"""Build a calibrated SplatAD scene from public nuScenes files and one predicted clip."""

import json
import sys
from pathlib import Path

import cv2
import ijson
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from initialization import rgb_structure

DATA = Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(DATA.parents[1]))
from lidar import read_sweep

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT")
SCALE = 0.533333


def read(name):
    return json.loads((DATA / name).read_text())


def records(table, name, key, wanted):
    """Keep just the requested physical records from the large nuScenes metadata tables."""
    with (table / (name + ".json")).open("rb") as stream:
        rows = {row[key]: row for row in ijson.items(stream, "item", use_float=True) if row[key] in wanted}
    if rows.keys() != wanted:
        raise ValueError(f"{name}: missing {len(wanted - rows.keys())} required sensor records")
    return rows


class Metadata:
    def __init__(self, dataset, scenes):
        self.dataset = dataset
        self.camera_files = read("camera_files.json")
        self.lidar_files = read("lidar_files.json")
        needed = {f for s in scenes for row in self.camera_files[s] for f in row}
        needed.update(f for s in scenes for f in self.lidar_files[s])
        table = dataset / "v1.0-trainval"
        self.samples = records(table, "sample_data", "filename", needed)
        self.egos = records(
            table, "ego_pose", "token", {row["ego_pose_token"] for row in self.samples.values()}
        )
        self.cal = records(
            table,
            "calibrated_sensor",
            "token",
            {row["calibrated_sensor_token"] for row in self.samples.values()},
        )

    def camera_geometry(self, row):
        cal = self.cal[row["calibrated_sensor_token"]]
        raw_k = np.asarray(cal["camera_intrinsic"])
        aug = np.array([[SCALE, 0, -10], [0, SCALE, 1], [0, 0, 1.0]])
        native_k = aug @ raw_k
        native_k[:2] *= 0.5
        s = 240 / 208
        crop = np.array([[1.0, 0.0, 0.0], [0.0, s, -16 * s + (s - 1) / 2], [0.0, 0.0, 1.0]])
        return crop @ native_k

    def pose(self, row):
        return transform(self.egos[row["ego_pose_token"]]) @ transform(
            self.cal[row["calibrated_sensor_token"]]
        )


def transform(row):
    p = np.eye(4)
    p[:3, :3] = Rotation.from_quat(np.roll(row["rotation"], -1)).as_matrix()
    p[:3, 3] = row["translation"]
    return p


def rgb_target(path):
    with Image.open(path) as im:
        if im.size != (1600, 900):
            raise ValueError(f"Expected native nuScenes camera geometry in {path}")
        native = im.convert("RGB").resize((853, 479), Image.Resampling.BICUBIC).crop((10, -1, 842, 479))
    return common_crop(np.asarray(native))


def common_crop(native):
    down = cv2.resize(native, (416, 240), interpolation=cv2.INTER_AREA)
    return cv2.resize(down[16:224], (416, 240), interpolation=cv2.INTER_LINEAR)


def load_prediction(path, case, beam, modality, k_target, train):
    with np.load(path, allow_pickle=False) as pred:
        for field, expected in [
            ("tokens", case["tokens"]),
            ("scene", case["scene"]),
            ("camera_names", CAMERAS),
        ]:
            if not np.array_equal(pred[field], expected):
                raise ValueError(f"{path}: incorrect {field}")
        video = pred["video"]
        if video.dtype != np.uint8 or video.shape[:3] != (17, 6, 3) or video.ndim != 5:
            raise ValueError(f"{path}: expected [17,6,3,H,W] uint8 RGB")
        if "image_intrinsics" in pred:
            intrinsics = pred["image_intrinsics"]
            if intrinsics.shape != (17, 6, 3, 3) or not np.isfinite(intrinsics).all():
                raise ValueError(f"{path}: image_intrinsics must be [17,6,3,3]")
            pixels = []
            for j in train:
                views = []
                for c in range(6):
                    warp = k_target[j, c] @ np.linalg.inv(intrinsics[j, c])
                    if not np.all(
                        cv2.warpPerspective(np.ones(video.shape[-2:], np.float32), warp, (416, 240)) == 1
                    ):
                        raise ValueError(f"{path}: input does not cover the registered common field of view")
                    views.append(cv2.warpPerspective(video[j, c].transpose(1, 2, 0), warp, (416, 240)))
                pixels.append(views)
            rgb = np.asarray(pixels)
        elif video.shape[-2:] == (480, 832):
            rgb = np.stack([[common_crop(cam.transpose(1, 2, 0)) for cam in video[j]] for j in train])
        else:
            raise ValueError(f"{path}: non-native images require per-frame image_intrinsics")
        if modality == "rgb":
            return rgb, None, None, None, None
        has_pose = "lidar_to_world" in pred
        if has_pose != ("lidar_timestamps_us" in pred):
            raise ValueError(f"{path}: provide both LiDAR poses and acquisition timestamps")
        poses = pred["lidar_to_world"] if has_pose else None
        times = pred["lidar_timestamps_us"] if has_pose else None
        if has_pose and (
            poses.shape != (17, 4, 4)
            or times.shape != (17,)
            or not np.isfinite(poses).all()
            or not np.isfinite(times).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1])
        ):
            raise ValueError(f"{path}: invalid generated LiDAR poses or timestamps")
        depth, mask = pred["depth_m"], pred["valid_mask"]
        if (
            depth.shape != (17, 32, 1024)
            or mask.shape != depth.shape
            or not np.isin(mask, [False, True]).all()
        ):
            raise ValueError(f"{path}: invalid LiDAR grid or mask")
        mask = mask.astype(bool)
        if (
            not np.isfinite(depth[mask]).all()
            or (depth[mask] < 0).any()
            or not np.allclose(pred["beam_elevation_rad"], beam, atol=1e-6, rtol=0)
        ):
            raise ValueError(f"{path}: invalid ranges or incorrect beam calibration")
        return rgb, depth, mask, poses, times


def pack(meta, case, path, scene_dir, detector, modality):
    cv2.setNumThreads(1)
    scene = case["scene"]
    cameras = [[meta.samples[n] for n in row] for row in meta.camera_files[scene]]
    sweeps = [meta.samples[n] for n in meta.lidar_files[scene]]
    if [s["token"] for s in sweeps] != case["sweep_tokens"]:
        raise ValueError(f"{scene}: LiDAR sweep identities differ from the protocol")
    beam = np.array(json.loads((DATA.parents[1] / "data/beam_elevation_rad.json").read_text()))
    first = meta.egos[sweeps[0]["ego_pose_token"]]
    origin = np.asarray(first["translation"])
    L = np.stack([meta.pose(row) for row in sweeps])
    L[:, :3, 3] -= origin
    P = np.array([[meta.pose(row) for row in frame] for frame in cameras])
    P[:, :, :3, 3] -= origin
    K = np.array([[meta.camera_geometry(row) for row in frame] for frame in cameras])
    stamp = np.asarray(case["timestamps"])
    times = (stamp - stamp[0]) / 1e6
    lidar_times = (np.array([s["timestamp"] for s in sweeps]) - stamp[0]) / 1e6
    train, test = case["train"], case["test"]
    # Submillimetre differences between the source metadata's transform composition and
    # an SDK reconstruction can perturb SIFT triangulation. Check the physical records
    # first, then use the original numeric transforms for the scored frames.
    selected = sorted(train + test)
    with np.load(DATA / "camera_geometry.npz", allow_pickle=False) as frozen:
        original_pose = frozen[scene + "_camera_to_world"]
        original_k = frozen[scene + "_intrinsics"]
    if not np.allclose(P[selected, :, :3, :], original_pose, atol=1e-3, rtol=0) or not np.allclose(
        K[selected], original_k, atol=1e-4, rtol=0
    ):
        raise ValueError(f"{scene}: raw sensor calibration differs from the frozen window")
    P[selected, :, :3, :] = original_pose
    K[selected] = original_k

    def images(frames):
        return np.stack([[rgb_target(meta.dataset / c["filename"]) for c in cameras[j]] for j in frames])

    def ranges(frames):
        d, m = zip(*(read_sweep(meta.dataset / sweeps[j]["filename"]) for j in frames))
        return np.stack(d), np.stack(m)

    di, valid = ranges(test)
    old_bottom = round(0.5 * (SCALE * 820 + 1))
    bottom = round((old_bottom - 16) * 240 / 208)
    np.savez(
        scene_dir / "eval.npz",
        images=images(test),
        depth=di,
        valid=valid,
        P=P[test],
        K=K[test],
        times=times[test],
        lidar_pose=L[test],
        lidar_times=lidar_times[test],
        beam=np.rad2deg(beam),
        back_bottom=np.full(len(test), np.clip(bottom, 0, 240)),
        frames=test,
    )
    if path is None:
        rgb = images(train)
        d, m = ranges(train) if modality != "rgb" else (None, None)
    else:
        rgb, depth, mask, poses, acquisition = load_prediction(path, case, beam, modality, K, train)
        if poses is not None:
            L = poses.astype(float)
            L[:, :3, 3] -= origin
            lidar_times = (acquisition - stamp[0]) / 1e6
        d, m = (depth[train], mask[train]) if depth is not None else (None, None)
    inputs = scene_dir / "input"
    inputs.mkdir()
    height = (
        P[train, :, 2, 3]
        + origin[2]
        - np.array([meta.egos[sweeps[j]["ego_pose_token"]]["translation"][2] for j in train])[:, None]
    )
    pts, colors, seed_times, actors = rgb_structure(rgb, K[train], P[train], times[train], height, detector)
    np.savez(
        inputs / "rgb_train.npz",
        images=rgb,
        P=P[train],
        K=K[train],
        times=times[train],
        pts=pts,
        colors=colors,
        seed_times=seed_times,
    )
    (inputs / "actors.json").write_text(json.dumps(actors))
    if d is not None:
        np.savez(
            inputs / "range_train.npz",
            depth=d,
            valid=m,
            P=L[train],
            times=lidar_times[train],
            beam=np.rad2deg(beam),
        )
    return inputs
