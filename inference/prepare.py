"""Prepare a 17-frame LandV condition bundle directly from nuScenes."""

import argparse
import bisect
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.map_expansion.map_api import NuScenesMap
from PIL import Image
from pyquaternion import Quaternion
from safetensors import safe_open
from safetensors.numpy import save_file

from preparation.geometry import (
    CLASSES,
    LAYERS,
    VIDEO_CORNERS,
    VIEWS,
    H,
    W,
    batch_boxes,
    camera_objects,
    camera_rays,
    first_range,
    fold,
    ground_map,
    lidar_objects,
    lidar_rays,
    plucker,
    transformed,
)

CAMERA_SCALE = 0.533333


def pose(row):
    matrix = np.eye(4)
    matrix[:3, :3] = Quaternion(row["rotation"]).rotation_matrix
    matrix[:3, 3] = row["translation"]
    return matrix


def transform_sensor(nusc, row):
    cal = nusc.get("calibrated_sensor", row["calibrated_sensor_token"])
    ego = nusc.get("ego_pose", row["ego_pose_token"])
    return pose(ego) @ pose(cal)


def sensor_sequence(nusc, start_token):
    rows = []
    token = start_token
    while token:
        row = nusc.get("sample_data", token)
        rows.append(row)
        token = row["next"]
    return rows


def nearest(rows, stamps, target):
    i = bisect.bisect_left(stamps, target)
    candidates = rows[max(0, i - 1) : i + 1]
    row = min(candidates, key=lambda r: abs(r["timestamp"] - target))
    if abs(row["timestamp"] - target) > 125000:
        raise ValueError(f"No synchronized {row['channel']} observation at {target} us")
    return row


def select_window(nusc, scene, start, cases, case_id):
    sample = nusc.get("sample", scene["first_sample_token"])
    series = {name: sensor_sequence(nusc, sample["data"][name]) for name in (*VIEWS, "LIDAR_TOP")}
    stamps = {name: [r["timestamp"] for r in rows] for name, rows in series.items()}
    if cases is None:
        frames = series["CAM_FRONT"][start : start + 17]
        if start < 0 or len(frames) != 17:
            raise ValueError("The scene must contain 17 camera sweeps beginning at --start-frame")
        times = [r["timestamp"] for r in frames]
        tokens = [r["token"] for r in frames]
    else:
        manifest = json.loads(cases.read_text())
        if isinstance(manifest, dict):
            if manifest.get("cameras", list(VIEWS)) != list(VIEWS):
                raise ValueError("The manifest's camera order differs from LandV's")
            manifest = manifest["cases"]
        matches = [
            c
            for c in manifest
            if c["scene_token"] == scene["token"] and (not case_id or c.get("case_id") == case_id)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one window for {scene['name']}, got {len(matches)}; select --case-id"
            )
        case = matches[0]
        times, tokens = case["timestamps"], case["tokens"]
        if (
            len(times) != 17
            or len(tokens) != 17
            or len(set(tokens)) != 17
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("Expected 17 increasing timestamps and distinct tokens")
    cameras, sweeps = None, None
    if cases is not None:
        by_file = {r["filename"]: r for rows in series.values() for r in rows}
        key = case.get("case_id", scene["name"])
        prefix = "ocpr_" if "case_id" in case else ""
        for sensor in ("camera", "lidar"):
            paths = cases.with_name(f"{prefix}{sensor}_files.json")
            if paths.is_file():
                names = json.loads(paths.read_text())[key]
                if len(names) != 17:
                    raise ValueError(f"Expected 17 frames in {paths.name}")
                if sensor == "camera":
                    cameras = [[by_file[f] for f in row] for row in names]
                else:
                    sweeps = [by_file[f] for f in names]
    if cameras is None:
        cameras = [[nearest(series[v], stamps[v], t) for v in VIEWS] for t in times]
    if sweeps is None:
        sweeps = [nearest(series["LIDAR_TOP"], stamps["LIDAR_TOP"], t) for t in times]
    if any([r["channel"] for r in row] != list(VIEWS) for row in cameras):
        raise ValueError("Invalid camera order")
    if any(r["channel"] != "LIDAR_TOP" for r in sweeps):
        raise ValueError("Invalid LiDAR channel")
    return cameras, sweeps, tokens


def window_boxes(nusc, front, lidar_pose, track_ids):
    # nuScenes interpolates annotated instances across camera sweeps. Match the
    # training convention: width, length, height; upright in the LiDAR frame.
    output = []
    inv = np.linalg.inv(lidar_pose)
    for box in nusc.get_boxes(front["token"]):
        name = category_to_detection_name(box.name)
        if name not in CLASSES:
            continue
        ann = nusc.get("sample_annotation", box.token)
        track = track_ids[ann["instance_token"]]
        orientation = Quaternion(matrix=inv[:3, :3]) * box.orientation
        yaw = orientation.yaw_pitch_roll[0] + np.pi / 2
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        center = transformed(box.center, inv)
        corners = transformed((VIDEO_CORNERS * box.wlh) @ rotation.T + center, lidar_pose)
        output.append((corners, box.wlh, CLASSES.index(name), track, ann["num_lidar_pts"]))
    return output


def resized_camera(row, nusc):
    width, height = row["width"], row["height"]
    cal = nusc.get("calibrated_sensor", row["calibrated_sensor_token"])
    original = np.asarray(cal["camera_intrinsic"])
    dims = (int(width * CAMERA_SCALE), int(height * CAMERA_SCALE))
    x = max(0, dims[0] - W) // 2
    y = dims[1] - H
    aug = np.array([[CAMERA_SCALE, 0, -x], [0, CAMERA_SCALE, -y], [0, 0, 1.0]])
    return aug @ original, dims, (x, y, x + W, y + H)


def rig_intervals(nusc, cameras, sweep):
    lidar_cal = pose(nusc.get("calibrated_sensor", sweep["calibrated_sensor_token"]))
    intervals = []
    for row in cameras:
        cal = nusc.get("calibrated_sensor", row["calibrated_sensor_token"])
        rotation = (np.linalg.inv(lidar_cal) @ pose(cal))[:3, :3]
        k = np.asarray(cal["camera_intrinsic"])
        columns = [0, k[0, 2], row["width"] - 1]
        pixels = np.array([columns, [k[1, 2]] * 3, [1] * 3])
        rays = rotation @ np.linalg.solve(k, pixels)
        intervals.append(np.arctan2(rays[1], rays[0]))
    return np.stack(intervals)


def prepare(nusc, root, scene, start, cases=None, case_id=None, reference_features=None):
    cameras, sweeps, tokens = select_window(nusc, scene, start, cases, case_id)
    location = nusc.get("log", scene["log_token"])["location"]
    town = NuScenesMap(dataroot=str(root), map_name=location)
    poses = [transform_sensor(nusc, row) for row in sweeps]
    anchor = np.linalg.inv(poses[0])
    ego = nusc.get("ego_pose", sweeps[0]["ego_pose_token"])
    center = np.array(ego["translation"][:2])
    mask = town.get_map_mask((*center, 200, 200), 0, list(LAYERS), (2000, 2000)).astype(np.float32)
    beam = np.array(
        json.loads((Path(__file__).parent / "preparation/beam_elevation_rad.json").read_text())
    )
    rays = lidar_rays(beam)
    depth, valid = first_range(root / sweeps[0]["filename"])
    sweep_times = np.array([r["timestamp"] for r in sweeps], dtype=np.int64)
    elapsed = ((sweep_times - sweep_times[0]) / 1e6).astype(np.float32)
    # Shared IDs must refer to the same physical instance in both streams.
    ids = sorted(
        {
            nusc.get("sample_annotation", b.token)["instance_token"]
            for row in cameras
            for b in nusc.get_boxes(row[1]["token"])
            if category_to_detection_name(b.name) in CLASSES
        }
    )
    if len(ids) > 512:
        raise ValueError("Clip exceeds the model limit of 512 track IDs")
    tracks = {token: i for i, token in enumerate(ids)}
    references = {}
    if reference_features:
        with safe_open(reference_features, framework="np") as features:
            for token in set(ids).intersection(features.keys()):
                vector = features.get_tensor(token)
                if (
                    vector.shape != (384,)
                    or vector.dtype not in (np.float16, np.float32)
                    or not np.isfinite(vector).all()
                ):
                    raise ValueError(
                        f"{token} must contain a finite 384-element float16 or float32 vector"
                    )
                references[tracks[token]] = vector
    boxes = [window_boxes(nusc, row[1], p, tracks) for row, p in zip(cameras, poses)]
    output = {
        "first_depth_m": depth,
        "first_valid": valid,
        "beam_elevation_rad": beam.astype(np.float32),
        "rig_intervals": rig_intervals(nusc, cameras[0], sweeps[0]),
    }
    rgb, video_tokens = [], []
    video_grids = {name: [] for name in ("hdmap", "box", "plucker")}
    for view in range(len(VIEWS)):
        group = []
        grids = {name: [] for name in video_grids}
        for frame, (row, frame_boxes) in enumerate(zip(cameras, boxes)):
            cam = row[view]
            k, dims, crop = resized_camera(cam, nusc)
            world = transform_sensor(nusc, cam)
            if frame == 0:
                with Image.open(root / cam["filename"]) as img:
                    rgb.append(
                        np.array(
                            img.convert("RGB").resize(dims, Image.Resampling.BICUBIC).crop(crop)
                        )
                    )
            grids["hdmap"].append(ground_map(mask, center, world, camera_rays(k, 2), True))
            grids["plucker"].append(plucker(camera_rays(k, 8), anchor @ world))
            grids["box"].append(camera_objects(frame_boxes, np.linalg.inv(world), k, frame, group))
        for name, frames in grids.items():
            video_grids[name].append(fold(frames))
        video_tokens.append(group)
    output["first_rgb"] = np.stack(rgb)
    for name, values in video_grids.items():
        output["video." + name] = np.stack(values)
    for key, value in batch_boxes(video_tokens, 46, references).items():
        output["video_boxes." + key] = value

    groups = []
    lidar = {name: [] for name in ("hdmap", "plucker", "box_raster")}
    for f, world in enumerate(poses):
        # nuScenes road layers for the range image are drivable, walkway, carpark.
        local_center = world[:2, 3]
        local_mask = town.get_map_mask(
            (*local_center, 200, 200), 0, ["drivable_area", "walkway", "carpark_area"], (2000, 2000)
        ).astype(np.float32)
        lidar["hdmap"].append(ground_map(local_mask, local_center, world, rays, False))
        lidar["plucker"].append(plucker(rays, anchor @ world, True))
        lidar["box_raster"].append(
            lidar_objects(boxes[f], np.linalg.inv(world), rays, f, elapsed[f], groups)
        )
    for key, values in lidar.items():
        output["lidar." + key] = np.stack(values, axis=1)[None]
    for key, value in batch_boxes([groups], 30, references, elapsed).items():
        output["lidar_boxes." + key] = value
    metadata = {
        "scene": scene["name"],
        "tokens": json.dumps(tokens),
        "sweep_tokens": json.dumps([r["token"] for r in sweeps]),
        "first_camera_files": json.dumps([r["filename"] for r in cameras[0]]),
        "description": scene["description"],
        "instance_tokens": json.dumps(ids),
        "reference_count": str(len(references)),
    }
    return output, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nuscenes",
        type=Path,
        required=True,
        help="Root containing metadata, maps, samples and sweeps",
    )
    parser.add_argument(
        "--version", default="v1.0-trainval", choices=["v1.0-mini", "v1.0-trainval"]
    )
    parser.add_argument("--scene", help="nuScenes scene name, e.g. scene-0061")
    parser.add_argument(
        "--start-frame", default=0, type=int, help="First native front-camera sweep, zero-based"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cases", type=Path, help="Benchmark windows.json or ocpr_windows.json")
    parser.add_argument("--case-id", help="Select a particular OCPR window")
    group.add_argument(
        "--protocol-dir",
        type=Path,
        help="Directory containing frozen windows.json and camera_files.json",
    )
    parser.add_argument(
        "--reference-features",
        type=Path,
        help="Optional DINOv2-S/14 feature safetensors keyed by nuScenes instance token",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    cases = args.cases or (args.protocol_dir / "windows.json" if args.protocol_dir else None)
    if args.case_id and not cases:
        parser.error("--case-id requires --cases or --protocol-dir")
    if args.start_frame and cases:
        parser.error("--start-frame cannot be combined with a frozen window")
    scene_name = args.scene or (args.case_id.split(":", 1)[0] if args.case_id else None)
    if scene_name is None:
        parser.error("Supply --scene or --case-id")
    nusc = NuScenes(version=args.version, dataroot=str(args.nuscenes), verbose=False)
    scene = next((s for s in nusc.scene if s["name"] == scene_name), None)
    if scene is None:
        parser.error(f"{scene_name} is absent from {args.version}")
    data, meta = prepare(
        nusc, args.nuscenes, scene, args.start_frame, cases, args.case_id, args.reference_features
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
        save_file({k: np.ascontiguousarray(v) for k, v in data.items()}, tmp.name, metadata=meta)
        os.link(tmp.name, args.output)
    print(f"Saved {scene_name} to {args.output}")


if __name__ == "__main__":
    main()
