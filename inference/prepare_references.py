"""Encode one supplied image or nuScenes ground-truth crop per object with DINOv2."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.numpy import save_file

MODEL = "vit_small_patch14_dinov2.lvd142m"


def scene_references(nusc, scene):
    from nuscenes.utils.geometry_utils import view_points

    # The benchmark chose the clearest eligible crop across all annotated keyframes.
    cams = (
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_FRONT_LEFT",
    )
    best, scores = {}, {}
    sample_token = scene["first_sample_token"]
    while sample_token:
        sample = nusc.get("sample", sample_token)
        for cam in cams:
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
                token = ann["instance_token"]
                score = area * (0.5 + 0.125 * int(ann["visibility_token"]))
                if score > scores.get(token, -1):
                    low = np.maximum(0, np.floor(visible_lo - 0.1 * size))
                    high = np.minimum(bounds, np.ceil(visible_hi + 0.1 * size))
                    best[token] = (Path(path), tuple(np.r_[low, high].astype(int)))
                    scores[token] = score
        sample_token = sample["next"]
    return best


def encode(crops, checkpoint, device, batch_size):
    import timm
    import torch
    from torchvision.transforms import (
        Compose,
        InterpolationMode,
        Normalize,
        Resize,
        ToTensor,
    )

    if batch_size < 1:
        raise ValueError("Batch size must be positive")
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
    tokens = sorted(crops)
    for start in range(0, len(tokens), batch_size):
        batch = tokens[start : start + batch_size]
        images = []
        for token in batch:
            path, bounds = crops[token]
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
        for token, vector in zip(batch, vectors):
            if vector.shape != (384,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid DINOv2 feature for {token}")
            features[token] = vector
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--images",
        type=Path,
        help="JSON mapping nuScenes instance tokens to cropped image paths, relative to the JSON",
    )
    source.add_argument(
        "--nuscenes", type=Path, help="nuScenes root for automatic GT crop selection"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scene", help="Scene name for --nuscenes")
    selection.add_argument(
        "--cases", type=Path, help="Build references for every scene in a benchmark window manifest"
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
    if args.nuscenes:
        from nuscenes import NuScenes

        if not (args.scene or args.cases):
            parser.error("--nuscenes requires --scene or --cases")
        names = [args.scene]
        if args.cases:
            manifest = json.loads(args.cases.read_text())
            cases = manifest["cases"] if isinstance(manifest, dict) else manifest
            names = sorted({case["scene"] for case in cases})
        db = NuScenes(version=args.version, dataroot=str(args.nuscenes), verbose=False)
        scenes = {scene["name"]: scene for scene in db.scene}
        crops = {}
        for index, name in enumerate(names, start=1):
            if name not in scenes:
                parser.error(f"{name} is absent from {args.version}")
            crops.update(scene_references(db, scenes[name]))
            print(f"Selected reference crops for {name} ({index}/{len(names)})", flush=True)
    else:
        if args.scene or args.cases:
            parser.error("--scene and --cases require --nuscenes")
        images = json.loads(args.images.read_text())
        crops = {token: (args.images.parent / path, None) for token, path in images.items()}
    if not crops:
        parser.error("No reference crops found")
    for token in crops:
        if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
            parser.error(f"Invalid nuScenes instance token: {token}")
    features = encode(crops, args.checkpoint, args.device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
        save_file(features, tmp.name, metadata={"model": MODEL})
        os.link(tmp.name, args.output)
    print(f"Saved {len(features)} instance features to {args.output}")


if __name__ == "__main__":
    main()
