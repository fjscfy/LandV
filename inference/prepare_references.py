"""Encode out-of-window nuScenes crops or user-supplied object images with DINOv2."""

import argparse
import json
import os
import random
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.numpy import save_file

from preparation.references import USER_IMAGES, WINDOW_POLICY, window_id

MODEL = "vit_small_patch14_dinov2.lvd142m"


@dataclass(frozen=True)
class Candidate:
    sample_time: int
    camera_time: int
    path: Path
    bounds: tuple


def scene_candidates(nusc, scene):
    from nuscenes.utils.geometry_utils import view_points

    from preparation.geometry import VIEWS

    candidates = defaultdict(list)
    sample_token = scene["first_sample_token"]
    while sample_token:
        sample = nusc.get("sample", sample_token)
        for cam in VIEWS:
            row = nusc.get("sample_data", sample["data"][cam])
            path, boxes, intrinsic = nusc.get_sample_data(row["token"])
            bounds = np.array([row["width"], row["height"]])
            for box in boxes:
                corners = box.corners()
                if corners[2].min() <= 1:
                    continue
                xy = view_points(corners, intrinsic, normalize=True)[:2]
                lo, hi = xy.min(axis=1), xy.max(axis=1)
                visible_lo, visible_hi = np.clip(lo, 0, bounds), np.clip(hi, 0, bounds)
                size = visible_hi - visible_lo
                area = size.prod()
                if size.min() < 56 or area < 0.8 * (hi - lo).prod():
                    continue
                ann = nusc.get("sample_annotation", box.token)
                low = np.maximum(0, np.floor(visible_lo - 0.1 * size))
                high = np.minimum(bounds, np.ceil(visible_hi + 0.1 * size))
                candidates[ann["instance_token"]].append(
                    Candidate(
                        sample["timestamp"],
                        row["timestamp"],
                        Path(path),
                        tuple(np.r_[low, high].astype(int)),
                    )
                )
        sample_token = sample["next"]
    return candidates


def select_references(candidates, instance_tokens, time_bounds, window, seed):
    """Draw one crop per track whose camera and annotation are both outside the clip."""
    first, last = time_bounds
    crops = {}
    for token in instance_tokens:
        eligible = [
            crop
            for crop in candidates.get(token, ())
            if max(crop.camera_time, crop.sample_time) < first
            or min(crop.camera_time, crop.sample_time) > last
        ]
        if eligible:
            crop = random.Random(f"{seed}:{window}:{token}").choice(eligible)
            crops[token] = (crop.path, crop.bounds)
    return crops


def automatic_references(nusc, scene_name, start_frame, manifests, seed):
    from prepare import select_window, window_instances

    windows = defaultdict(list)
    if scene_name:
        windows[scene_name].append((None, {}))
    for manifest in manifests or ():
        cases = json.loads(manifest.read_text())
        if isinstance(cases, dict):
            cases = cases["cases"]
        for case in cases:
            windows[case["scene"]].append((manifest, case))
    if not windows:
        raise ValueError("No windows requested")

    scenes = {scene["name"]: scene for scene in nusc.scene}
    crops, window_ids = {}, set()
    for index, (name, requests) in enumerate(windows.items(), start=1):
        if name not in scenes:
            raise ValueError(f"{name} is absent from {nusc.version}")
        scene = scenes[name]
        candidates = scene_candidates(nusc, scene)
        for manifest, case in requests:
            cameras, sweeps, tokens = select_window(
                nusc, scene, start_frame, manifest, case.get("case_id")
            )
            window = window_id(tokens)
            if window in window_ids:
                continue
            times = [row["timestamp"] for frame in cameras for row in frame]
            times.extend(row["timestamp"] for row in sweeps)
            times.extend(case.get("timestamps", ()))
            selected = select_references(
                candidates, window_instances(nusc, cameras), (min(times), max(times)), window, seed
            )
            crops.update({f"{window}:{token}": crop for token, crop in selected.items()})
            window_ids.add(window)
        print(f"Selected reference crops for {name} ({index}/{len(windows)})", flush=True)
    return crops, window_ids


def encode(crops, checkpoint, device, batch_size):
    if not crops:
        return {}
    import timm
    import torch
    from torchvision.transforms import (
        Compose,
        InterpolationMode,
        Normalize,
        Resize,
        ToTensor,
    )

    model = timm.create_model(
        MODEL,
        pretrained=True,
        img_size=224,
        num_classes=0,
        pretrained_cfg_overlay={"file": str(checkpoint)} if checkpoint else None,
    )
    model.eval().to(device)
    transform = Compose(
        [
            Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            ToTensor(),
            Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    features = {}
    unique_crops = list(dict.fromkeys(crops.values()))
    for start in range(0, len(unique_crops), batch_size):
        batch = unique_crops[start : start + batch_size]
        images = []
        for path, bounds in batch:
            with Image.open(path) as source:
                image = source.convert("RGB")
                images.append(transform(image.crop(bounds) if bounds else image))
        with (
            torch.inference_mode(),
            torch.autocast(
                "cuda", dtype=torch.float16, enabled=torch.device(device).type == "cuda"
            ),
        ):
            out = model.forward_features(torch.stack(images).to(device))
            patches = (
                out["x_norm_patchtokens"]
                if isinstance(out, dict)
                else out[:, model.num_prefix_tokens :]
            )
            vectors = patches.mean(dim=1).float().cpu().numpy().astype(np.float16)
        for crop, vector in zip(batch, vectors):
            if vector.shape != (384,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid DINOv2 feature for {crop}")
            features[crop] = vector
    return {token: features[crop] for token, crop in crops.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--images",
        type=Path,
        help="JSON mapping nuScenes instance tokens to cropped image paths, relative to the JSON",
    )
    source.add_argument(
        "--nuscenes", type=Path, help="nuScenes root for out-of-window GT crop selection"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scene", help="Scene name for --nuscenes")
    selection.add_argument(
        "--cases", type=Path, nargs="+", help="Build references for every window in these manifests"
    )
    parser.add_argument(
        "--start-frame", type=int, default=0, help="First sweep for --scene (default: 0)"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random crop-selection seed (default: 0)"
    )
    parser.add_argument(
        "--version", default="v1.0-trainval", choices=["v1.0-mini", "v1.0-trainval"]
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Local timm DINOv2-S/14 checkpoint (default downloads pretrained weights)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.start_frame < 0 or (args.start_frame and not args.scene):
        parser.error("--start-frame must be nonnegative and is only used with --scene")
    metadata = {"model": MODEL}
    if args.nuscenes:
        from nuscenes import NuScenes

        if not (args.scene or args.cases):
            parser.error("--nuscenes requires --scene or --cases")
        db = NuScenes(version=args.version, dataroot=str(args.nuscenes), verbose=False)
        crops, window_ids = automatic_references(
            db, args.scene, args.start_frame, args.cases, args.seed
        )
        metadata.update(
            reference_policy=WINDOW_POLICY, windows=json.dumps(sorted(window_ids)), seed=str(args.seed)
        )
    else:
        if args.scene or args.cases:
            parser.error("--scene and --cases require --nuscenes")
        images = json.loads(args.images.read_text())
        crops = {token: (args.images.parent / path, None) for token, path in images.items()}
        if not crops:
            parser.error("No reference images supplied")
        for token in crops:
            if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
                parser.error(f"Invalid nuScenes instance token: {token}")
        metadata["reference_policy"] = USER_IMAGES
    features = encode(crops, args.checkpoint, args.device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
        save_file(features, tmp.name, metadata=metadata)
        os.link(tmp.name, args.output)
    print(f"Saved {len(features)} instance features to {args.output}")


if __name__ == "__main__":
    main()
