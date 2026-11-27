#!/usr/bin/env python3
"""Cross-modal geometric quality on LandV-Bench at native 480 x 832 resolution."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from lidar import check_archive, read_sweep, unproject
from video_protocol import CAMERAS, DATA, prediction, protocol_file

FRAMES = [2, 7, 15]
H, W = 480, 832
MARGIN = round(W * .05)
WEIGHT_SHA = "69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a"
WEIGHT_REV = "bb1deea4d7423de5b30691739cb451a3f57dc1d5"


def read_json(name):
    return json.loads((DATA / name).read_text())


def points_in_box(world, corners):
    corners = np.asarray(corners, np.float64)
    center = corners.mean(axis=0)
    planes = ConvexHull(corners - center).equations
    return np.all((world-center) @ planes[:, :3].T + planes[:, 3] <= 1e-7, axis=1)


def visible_returns(world, pose, k):
    pc = (world - pose[:3, 3]) @ pose[:3, :3]
    z = pc[:, 2]
    pixel = pc @ k.T
    denom = np.maximum(z, 1e-6)
    u, v = pixel[:, 0] / denom, pixel[:, 1] / denom
    keep = np.flatnonzero((z > .5) & (z < 60.) & (u >= MARGIN) & (u < W-MARGIN) &
                          (v >= 0.) & (v < H))
    ordered = keep[np.argsort(z[keep], kind="stable")]
    px = np.rint(v[ordered]).astype(int).clip(0, H-1)*W + np.rint(u[ordered]).astype(int).clip(0, W-1)
    index = ordered[np.unique(px, return_index=True)[1]]
    return index, u[index].astype(np.float32), v[index].astype(np.float32), z[index].astype(np.float32)


def remap(u, v, source_k, target_k):
    pixel = np.column_stack((u, v, np.ones_like(u))) @ (target_k @ np.linalg.inv(source_k)).T
    return pixel[:, 0] / pixel[:, 2], pixel[:, 1] / pixel[:, 2]


def sample_depth(image, u, v):
    u, v = np.clip(u, 0, W-1), np.clip(v, 0, H-1)
    x0, y0 = u.astype(int), v.astype(int)
    x1, y1 = np.minimum(x0+1, W-1), np.minimum(y0+1, H-1)
    fx, fy = u-x0, v-y0
    top = image[y0, x0]*(1-fx) + image[y0, x1]*fx
    bottom = image[y1, x0]*(1-fx) + image[y1, x1]*fx
    return top*(1-fy) + bottom*fy


def agreement(estimated, lidar_z):
    valid = np.isfinite(estimated) & (estimated > 0)
    ratio = np.full(len(lidar_z), np.inf)
    ratio[valid] = np.maximum(estimated[valid] / lidar_z[valid], lidar_z[valid] / estimated[valid])
    return {"points": len(lidar_z),
            "delta_1.15": float(np.mean(ratio < 1.15)) if len(ratio) else None,
            "delta_1.25": float(np.mean(ratio < 1.25)) if len(ratio) else None}


def score_scene(range_m, valid, depth_maps, calibration, donor_k, objects, beam):
    """Return image and object observations; range and depth inputs cover frames 2,7,15."""
    if depth_maps.shape != (3, 6, H, W) or depth_maps.dtype.kind != "f":
        raise ValueError(f"Expected metric RGB depths [3,6,{H},{W}], got {depth_maps.shape} {depth_maps.dtype}")
    k_matrix = np.asarray(calibration["K"], np.float64)
    cams = np.asarray(calibration["world_from_camera"], np.float64)
    lidar_poses = np.asarray(calibration["world_from_lidar"], np.float64)
    by_view = defaultdict(list)
    for obj in objects:
        by_view[obj["frame"], obj["view"]].append(obj)
    images, boxes = [], []
    for fi, frame in enumerate(FRAMES):
        xyz = unproject(range_m[fi], valid[fi].astype(bool), beam)
        world = xyz @ lidar_poses[fi, :3, :3].T + lidar_poses[fi, :3, 3]
        for view in range(6):
            k = k_matrix[fi, view]
            estimate = depth_maps[fi, view]
            indices, u, v, z = visible_returns(world, cams[fi, view], k)
            # The Global scorer samples calibrated coordinates and keeps positive finite depths.
            same_u, same_v = remap(u, v, k, k)
            sampled = sample_depth(estimate, same_u, same_v).astype(np.float32)
            good = np.isfinite(sampled) & (sampled > 0)
            images.append({"frame": frame, "view": view, **agreement(sampled[good], z[good])})
            if not by_view[frame, view]:
                continue
            # The physical-box panel was frozen with valid bilinear support under its controls.
            du, dv = remap(u, v, k, donor_k[fi, view])
            use = ((u-MARGIN >= 0) & (u+MARGIN < W-1) & (v >= 0) & (v < H-1) &
                   (du >= 0) & (du < W-1) & (dv >= 0) & (dv < H-1))
            pts, target = world[indices[use]], z[use]
            d = sample_depth(estimate, u[use], v[use])
            for obj in by_view[frame, view]:
                inside = points_in_box(pts, obj["corners_world"])
                boxes.append({"object_id": obj["object_id"], "frame": frame, "view": view,
                              **agreement(d[inside], target[inside])})
    return images, boxes


def aggregate(rows):
    nonempty = [row for row in rows if row["points"]]
    return {key: float(np.mean([row[key] for row in nonempty])) if nonempty else None
            for key in ("delta_1.15", "delta_1.25")} | {
                "nonempty": len(nonempty), "total": len(rows), "points": sum(row["points"] for row in rows)}


def similarity(target, source):
    a, b = target-target.mean(0), source-source.mean(0)
    u, singular, vt = np.linalg.svd(a.T @ b / len(source))
    sign = np.ones(3)
    sign[-1] = np.sign(np.linalg.det(u @ vt))
    scale = float((singular*sign).sum() / np.mean(np.sum(b*b, axis=1)))
    rotation = u @ np.diag(sign) @ vt
    return scale, rotation, target.mean(0)-scale*rotation@source.mean(0)


def camera_scale(predicted, calibrated):
    # Match the float32 world-to-camera inversion before the float64 alignment.
    def centers(poses):
        return np.linalg.inv(np.linalg.inv(poses).astype(np.float64))[:, :3, 3]
    target, source = centers(predicted), centers(calibrated)
    scale, rot, shift = similarity(target, source)
    aligned = scale*(source @ rot.T)+shift
    threshold = np.median([np.linalg.norm(target-p, axis=1).min() for p in aligned])
    rng = np.random.default_rng(42)
    best = None
    for _ in range(10):
        sample = rng.choice(len(source), size=(len(source)+1)//2, replace=False)
        trial, r, t = similarity(target[sample], source[sample])
        errors = np.linalg.norm(trial*(source @ r.T)+t-target, axis=1)
        ok = errors <= threshold
        score = (int(ok.sum()), -float(errors[ok].mean()) if ok.any() else -np.inf)
        if best is None or score > best[0]:
            best = (score, ok)
    if best[1].sum() >= 3:
        scale = similarity(target[best[1]], source[best[1]])[0]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid camera-derived metric scale {scale}")
    return scale


class DepthEstimator:
    def __init__(self, weights, device):
        import torch
        from pi3.models.pi3x import Pi3X
        from safetensors.torch import load_file
        if weights is None:
            from huggingface_hub import hf_hub_download
            weights = Path(hf_hub_download("yyfz233/Pi3X", "model.safetensors", revision=WEIGHT_REV))
        digest = hashlib.sha256()
        with weights.open("rb") as handle:
            for block in iter(lambda: handle.read(16 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != WEIGHT_SHA:
            raise ValueError("Pi3X weight SHA-256 mismatch")
        self.device = torch.device(device)
        self.model = Pi3X(use_multimodal=True).eval()
        self.model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
        self.model.requires_grad_(False).to(self.device)

    def predict(self, rgb, calibration):
        import torch
        from torch.nn import functional as F
        image = torch.from_numpy(np.ascontiguousarray(rgb)).reshape(18, 3, H, W).float().div_(255)
        image = F.interpolate(image, size=(294, 504), mode="bilinear", align_corners=False)
        k = np.asarray(calibration["K"], dtype=np.float32).reshape(18, 3, 3).copy()
        k[:, 0] *= 504/W
        k[:, 1] *= 294/H
        poses = np.asarray(calibration["world_from_camera"], dtype=np.float32).reshape(18, 4, 4)
        mask = torch.ones((1,18), dtype=torch.bool, device=self.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.model(imgs=image[None].to(self.device),
                             intrinsics=torch.from_numpy(k)[None].to(self.device),
                             poses=torch.from_numpy(poses)[None].to(self.device),
                             mask_add_ray=mask, mask_add_pose=mask, mask_add_depth=torch.zeros_like(mask))
            predicted = out["camera_poses"][0].float().cpu().numpy()
            scale = camera_scale(predicted, poses)
            depth = out["local_points"][0,...,2].float()/scale
            depth = F.interpolate(depth[:,None], size=(H,W), mode="bilinear", align_corners=False)
        return depth[:,0].cpu().numpy().reshape(3,6,H,W)


def real_inputs(root, scene, camera_files, lidar_files, needs_rgb):
    from PIL import Image
    rgbs, ranges, validity = [], [], []
    for f in FRAMES:
        depth, valid = read_sweep(root / lidar_files[scene][f])
        ranges.append(depth)
        validity.append(valid)
        if needs_rgb:
            views = []
            for filename in camera_files[scene][f]:
                with Image.open(root / filename) as image:
                    if image.size != (1600, 900):
                        raise ValueError(f"Expected original nuScenes JPEG at {filename}")
                    native = image.convert("RGB").resize((853, 479), Image.Resampling.BICUBIC)
                    views.append(np.asarray(native.crop((10, -1, 842, 479))).transpose(2, 0, 1))
            rgbs.append(views)
    return np.asarray(ranges), np.asarray(validity), np.asarray(rgbs) if needs_rgb else None


def depth_identity(case, record):
    fields = {"scene": case["scene"], "frames": FRAMES, "tokens": [case["tokens"][f] for f in FRAMES],
              "camera_names": CAMERAS}
    if record is not None:
        fields.update(repeat=record["repeat"], seed=record["noise_seed"])
    return fields


def read_depths(folder, stem, expected):
    packed = folder / (stem+".npz")
    if packed.is_file():
        with np.load(packed, allow_pickle=False) as source:
            for key, value in expected.items():
                if key not in source or not np.array_equal(source[key], value):
                    raise ValueError(f"{packed}: unexpected {key} in supplied depths")
            return source["rgb_depth_m"]
    return np.load(folder / (stem+".npy"), allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path, help="directory of native LandV-Bench prediction NPZs")
    group.add_argument("--nuscenes", type=Path, help="evaluate synchronized real RGB and LiDAR from nuScenes")
    parser.add_argument("--depths", type=Path, help="use precomputed camera-z depths in metres, one NPZ or NPY per clip")
    parser.add_argument("--save-depths", type=Path, help="save estimated metric depth maps with window identities")
    parser.add_argument("--pi3x-weights", type=Path, help="existing public Pi3X model.safetensors (default downloads it)")
    parser.add_argument("--device", default="cuda", help="Pi3X device; paper uses CUDA with bfloat16")
    parser.add_argument("--scene", help="evaluate just one scene for a diagnostic run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.save_depths and args.depths:
        parser.error("Choose either --depths or --save-depths")
    cases = protocol_file("windows.json")["cases"]
    selected = [c for c in cases if args.scene in (None, c["scene"])]
    if not selected:
        parser.error("Unknown scene")
    calibration = read_json("cgq_calibration.json")
    donors = {c["scene"]: cases[(i+1) % len(cases)]["scene"] for i,c in enumerate(cases)}
    by_scene = defaultdict(list)
    for obj in read_json("cgq_objects.json"):
        by_scene[obj["scene"]].append(obj)
    seeds = protocol_file("seed_table.json")["scenes"]
    beam = np.asarray(read_json("beam_elevation_rad.json"))
    camera_files = protocol_file("camera_files.json") if args.nuscenes else None
    lidar_files = read_json("lidar_files.json") if args.nuscenes else None
    if args.save_depths:
        args.save_depths.mkdir(parents=True, exist_ok=True)
    estimator = None
    windows, all_boxes = [], []
    for case in selected:
        scene = case["scene"]
        donor_k = np.asarray(calibration[donors[scene]]["K"])
        for record in (seeds[case["scene_token"]]["repeats"] if args.predictions else [None]):
            fields = depth_identity(case, record)
            stem = f"{scene}_r{record['repeat']}" if record else scene
            verify_rgb = False
            if args.depths and (args.depths / (stem+".npz")).is_file():
                with np.load(args.depths / (stem+".npz"), allow_pickle=False) as packed:
                    verify_rgb = "rgb_sha256" in packed
            needs_rgb = not args.depths or verify_rgb
            if args.predictions:
                path = args.predictions / (stem+".npz")
                video = prediction(path, case, record["repeat"], record["noise_seed"], "landv",
                                   check_only=not needs_rgb)
                rgb = video[FRAMES] if video is not None else None
                del video
                with np.load(path, allow_pickle=False) as source:
                    depth, valid = check_archive(source, case, record["repeat"], record["noise_seed"])
                    ranges, valid = depth[FRAMES], valid[FRAMES]
            else:
                ranges, valid, rgb = real_inputs(args.nuscenes, scene, camera_files, lidar_files, needs_rgb)
            if verify_rgb or args.save_depths:
                fields["rgb_sha256"] = hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()
            if args.depths:
                maps = read_depths(args.depths, stem, fields)
            else:
                if estimator is None:
                    estimator = DepthEstimator(args.pi3x_weights, args.device)
                maps = estimator.predict(rgb, calibration[scene])
                if args.save_depths:
                    from video import write_output
                    target = args.save_depths / (stem+".npz")
                    write_output(target, lambda f: np.savez(f, rgb_depth_m=maps, **fields))
            image_rows, box_rows = score_scene(ranges, valid, maps, calibration[scene], donor_k,
                                              by_scene[scene], beam)
            images = aggregate(image_rows)
            windows.append({"clip": stem, **images})
            for row in box_rows:
                row["clip"] = stem
            all_boxes.extend(box_rows)
            print(f"{stem}: {images['nonempty']}/18 images, "
                  f"{sum(r['points']>0 for r in box_rows)}/{len(box_rows)} supported objects", flush=True)
    scenes = defaultdict(list)
    for window in windows:
        name = window["clip"].split("_r")[0]
        scenes[name].append(window)
    global_scores = {}
    for metric in ("delta_1.15", "delta_1.25"):
        scene_scores = []
        for scene_windows in scenes.values():
            values = [w[metric] for w in scene_windows if w[metric] is not None]
            if values:
                scene_scores.append(np.mean(values))
        global_scores[metric] = float(np.mean(scene_scores)) if scene_scores else None
    global_scores.update(nonempty_images=sum(w["nonempty"] for w in windows),
                         total_images=18*len(windows), points=sum(w["points"] for w in windows))
    report = {"metric": "CGQ", "depth_source": "user-supplied" if args.depths else "Pi3X",
              "inputs": "generated" if args.predictions else "ground truth", "frames": FRAMES,
              "scenes": len(selected), "repeats": 4 if args.predictions else 1,
              "global": global_scores, "object": aggregate(all_boxes),
              "per_clip": windows, "object_frames": all_boxes}
    from video import write_output
    write_output(args.out, lambda f: f.write((json.dumps(report, indent=2, allow_nan=False)+"\n").encode()))
    print(json.dumps({k:report[k] for k in ("global","object")}, indent=2))


if __name__ == "__main__":
    main()
