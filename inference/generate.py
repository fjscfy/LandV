"""Generate one 17-frame synchronized video and LiDAR clip from a prepared condition file."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from safetensors import safe_open

from landv.pipeline import load_model, load_text_encoder, load_vae, predict
from landv.routing import VIEW_ORDER


def resolve_model(reference, patterns):
    path = Path(reference).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(reference, allow_patterns=patterns))


def read_conditions(path):
    with safe_open(str(path), framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        values = {key: file.get_tensor(key) for key in file.keys()}
    return validate_conditions(meta, values)


def validate_conditions(meta, values):
    scene = meta["scene"]
    tokens = json.loads(meta["tokens"])
    if not scene or not all(c.isalnum() or c in "-_" for c in scene):
        raise ValueError("Invalid scene identifier in the input")
    if (not isinstance(tokens, list) or len(tokens) != 17
            or not all(isinstance(token, str) and token for token in tokens) or len(set(tokens)) != 17):
        raise ValueError("Expected 17 distinct nonempty frame tokens in time order")
    shapes = {"first_rgb": (6, 480, 832, 3), "first_depth_m": (32, 1024), "first_valid": (32, 1024),
              "beam_elevation_rad": (32,), "rig_intervals": (6, 3),
              "video.hdmap": (6, 32, 5, 60, 104), "video.plucker": (6, 24, 5, 60, 104),
              "video.box": (6, 44, 5, 60, 104), "lidar.hdmap": (1, 4, 17, 32, 1024),
              "lidar.plucker": (1, 7, 17, 32, 1024), "lidar.box_raster": (1, 12, 17, 32, 1024)}
    if "first_latent" in values:
        shapes["first_latent"] = (6, 16, 1, 60, 104)
    for key, shape in shapes.items():
        if key not in values or tuple(values[key].shape) != shape:
            raise ValueError(f"Expected {key} of shape {shape}")
    if values["first_rgb"].dtype != torch.uint8 or values["first_valid"].dtype != torch.bool:
        raise ValueError("first_rgb must be uint8 and first_valid must be boolean")
    for prefix, batch, features in (("video_boxes", 6, 46), ("lidar_boxes", 1, 30)):
        boxes = values.get(f"{prefix}.geometry")
        if boxes is None or boxes.ndim != 3 or boxes.shape[::2] != (batch, features):
            raise ValueError(f"Expected {prefix}.geometry of shape [{batch},N,{features}]")
        shape = tuple(boxes.shape[:2])
        fields = {"classes": shape, "instances": shape, "valid": shape}
        if prefix == "video_boxes":
            fields.update(frames=shape, present=(6,))
        else:
            fields.update(times=shape, query_times=(1, 17))
        if f"{prefix}.appearance" in values or f"{prefix}.appearance_valid" in values:
            fields.update(appearance=(*shape, 384), appearance_valid=shape)
        for field, expected in fields.items():
            key = f"{prefix}.{field}"
            if key not in values or tuple(values[key].shape) != expected:
                raise ValueError(f"Expected {key} of shape {expected}")
    return scene, tokens, values


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_identity(weight_hash, values, text, steps, shift):
    digest = hashlib.sha256()
    for name in sorted(values.keys() - {"context"}):
        value = values[name].detach().cpu().contiguous()
        digest.update(f"{name} {value.dtype} {tuple(value.shape)} ".encode())
        digest.update(value.view(torch.uint8).numpy())
    if isinstance(text, str):
        text_bytes = text.encode()
    else:
        text_bytes = text.detach().cpu().contiguous().view(torch.uint8).numpy()
    return dict(model_sha256=weight_hash, condition_sha256=digest.hexdigest(),
                text_condition_sha256=hashlib.sha256(text_bytes).hexdigest(),
                sampling_steps=np.int64(steps), sampling_shift=np.float64(shift))


def write_prediction(out, result, scene, tokens, repeat, seed, values, run_key):
    result.update(**run_key, scene=np.asarray(scene), tokens=np.asarray(tokens), camera_names=np.asarray(VIEW_ORDER),
                  seed=np.uint64(seed), repeat=np.int64(repeat),
                  beam_elevation_rad=values["beam_elevation_rad"].float().numpy())
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".landv-", suffix=".npz") as temp:
        np.savez_compressed(temp, **result)
        temp.flush()
        os.link(temp.name, out)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="LandV directory or Hugging Face model ID")
    parser.add_argument("--wan", default="Wan-AI/Wan2.1-T2V-1.3B", help="Wan assets directory or model ID")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prompt", help="Override the scene text embedding with a new prompt")
    parser.add_argument("--seed", required=True, type=int, help="Actual sampling seed for this clip")
    parser.add_argument("--repeat", type=int, choices=range(4), default=0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--shift", type=float, default=5.)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64 or args.steps < 1 or not math.isfinite(args.shift) or args.shift <= 0:
        parser.error("Use an unsigned 64-bit seed, positive step count, and positive finite shift.")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("A CUDA GPU is required.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        parser.error("The selected GPU must support bfloat16.")
    scene, tokens, values = read_conditions(args.input)
    if "context" not in values and args.prompt is None:
        parser.error("Provide --prompt or a precomputed Wan text embedding under context.")
    out = args.output_dir / f"{scene}_r{args.repeat}.npz"
    if out.exists():
        raise FileExistsError(out)
    model_dir = resolve_model(args.model, ["config.json", "model.safetensors"])
    wan_files = ["Wan2.1_VAE.pth"]
    if args.prompt is not None:
        wan_files += ["models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*"]
    wan_dir = resolve_model(args.wan, wan_files)
    with torch.inference_mode():
        context = (load_text_encoder(wan_dir, device)([args.prompt], device)[0]
                   if args.prompt is not None else values["context"])
        if context.ndim != 2 or context.shape[1] != 4096 or not 0 < context.shape[0] <= 512:
            raise ValueError("Expected a Wan text embedding with shape [1..512,4096]")
        model = load_model(model_dir, values["rig_intervals"].tolist(), device)
        vae = load_vae(wan_dir, device)
        text = args.prompt if args.prompt is not None else context
        key = run_identity(file_sha256(model_dir / "model.safetensors"), values, text, args.steps, args.shift)
        result = predict(model, vae, values, context, steps=args.steps, shift=args.shift,
                         seed=args.seed, device=device)
    write_prediction(out, result, scene, tokens, args.repeat, args.seed, values, key)


if __name__ == "__main__":
    main()
