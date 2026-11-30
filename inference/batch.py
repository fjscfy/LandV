"""Generate LandV-Bench predictions for frozen scene-start or OCPR windows."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from generate import (file_sha256, read_conditions, resolve_model, run_identity, validate_conditions,
                      write_prediction)
from landv.pipeline import check_model_config, first_latent, load_model, load_text_encoder, load_vae, predict
from landv.routing import VIEW_ORDER, assign_views, build_buckets


def read_cases(path, selected_repeat):
    data = json.loads(path.read_text())
    if isinstance(data, list):
        for case in data:
            if selected_repeat is None or case["repeat"] == selected_repeat:
                yield case, [(case["repeat"], case["noise_seed"])], f"{case['scene']}_{case['tokens'][0]}"
    else:
        seeds = json.loads((path.parent / "seed_table.json").read_text())["scenes"]
        for case in data["cases"]:
            entry = seeds[case["scene_token"]]
            if entry["scene"] != case["scene"]:
                raise ValueError(f"Seed table mismatch for {case['scene']}")
            repeats = [(r["repeat"], r["noise_seed"]) for r in entry["repeats"]
                       if selected_repeat is None or r["repeat"] == selected_repeat]
            yield case, repeats, case["scene"]


def benchmark_captions(cases, default_file, override_file=None):
    captions = {}
    for path in (default_file, override_file):
        if path is None or (path == default_file and not path.exists()):
            continue
        rows = json.loads(path.read_text())
        if not isinstance(rows, dict) or not all(isinstance(t, str) and t.strip() for t in rows.values()):
            raise ValueError(f"{path} must map scene or window IDs to nonempty caption strings")
        captions.update(rows)
    selected = {}
    for case, _, stem in cases:
        text = captions.get(case.get("case_id"), captions.get(case["scene"]))
        if text is None:
            raise ValueError(f"No benchmark caption for {stem} in {default_file}; supply --prompts.")
        selected[stem] = text
    return selected


def already_generated(path, expected):
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as saved:
        for key, value in expected.items():
            if key not in saved or not np.array_equal(saved[key], value):
                raise ValueError(f"{path}: {key} differs; choose a fresh output directory")
    shapes = {"video": ((17, 6, 3, 480, 832), "uint8"), "depth_m": ((17, 32, 1024), "float32"),
              "valid_prob": ((17, 32, 1024), "float32"), "valid_mask": ((17, 32, 1024), "bool")}
    with ZipFile(path) as archive:
        for name, (shape, dtype) in shapes.items():
            with archive.open(name + ".npy") as array:
                version = np.lib.format.read_magic(array)
                reader = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}[version]
                actual_shape, _, actual_dtype = reader(array)
                payload = archive.getinfo(name + ".npy").file_size - array.tell()
                if (actual_shape != shape or actual_dtype != np.dtype(dtype)
                        or payload != math.prod(shape) * np.dtype(dtype).itemsize):
                    raise ValueError(f"{path}: incomplete or incorrect {name}")
    return True


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).resolve().parents[1] / "benchmark/data/windows.json")
    parser.add_argument("--model", required=True, help="LandV local directory or HF model ID")
    parser.add_argument("--wan", default="Wan-AI/Wan2.1-T2V-1.3B")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--nuscenes", type=Path, help="Official nuScenes v1.0-trainval data root")
    source.add_argument("--inputs", type=Path, help="Directory containing prepared condition safetensors")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Maximum number of windows in manifest order")
    parser.add_argument("--repeat", type=int, choices=range(4), help="Generate only this repeat")
    parser.add_argument("--prompts", type=Path, help="Override frozen prompts.json captions by scene or OCPR case ID")
    parser.add_argument("--reference-features", type=Path, help="Optional references prepared for these windows or your own images")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--shift", type=float, default=5.)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.steps < 1 or not math.isfinite(args.shift) or args.shift <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("Steps, shift and optional limit must be positive.")
    if args.inputs and args.reference_features:
        parser.error("--reference-features applies to raw --nuscenes preparation.")
    cases = list(read_cases(args.cases, args.repeat))[:args.limit]
    if not cases:
        parser.error("No windows match the selected repeat.")
    captions = benchmark_captions(cases, args.cases.with_name("prompts.json"), args.prompts)
    if args.nuscenes:
        from nuscenes import NuScenes
        from prepare import prepare
        data = NuScenes(version="v1.0-trainval", dataroot=str(args.nuscenes), verbose=False)
    model_dir = resolve_model(args.model, ["model.safetensors", "config.json"])
    check_model_config(model_dir)
    weight_hash = file_sha256(model_dir / "model.safetensors")
    model = vae = encoder = wan_dir = None
    last_rig = None
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", 0)
    for case, repeats, stem in cases:
        scene, tokens = case["scene"], case["tokens"]
        if args.inputs:
            path = args.inputs / (stem + ".safetensors")
            actual_scene, actual_tokens, values = read_conditions(path)
        else:
            scene_row = data.get("scene", case["scene_token"])
            arrays, meta = prepare(data, args.nuscenes, scene_row, 0, args.cases, case.get("case_id"),
                                   reference_features=args.reference_features)
            actual_scene, actual_tokens, values = validate_conditions(meta, {
                k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()})
            del arrays
        if scene != actual_scene or tokens != actual_tokens:
            raise ValueError(f"Input clip does not match {stem}")
        text = captions[stem]
        key = run_identity(weight_hash, values, text, args.steps, args.shift)
        jobs = []
        for repeat, seed in repeats:
            out = args.output_dir / f"{stem}_r{repeat}.npz"
            expected = dict(key, scene=scene, tokens=tokens, camera_names=VIEW_ORDER, repeat=repeat,
                            seed=np.uint64(seed), beam_elevation_rad=values["beam_elevation_rad"].float().numpy())
            if already_generated(out, expected):
                print("Verified existing", out, flush=True)
            else:
                jobs.append((out, repeat, seed))
        if not jobs:
            continue
        if device.type != "cuda" or not torch.cuda.is_available():
            parser.error("A CUDA GPU is required to generate new predictions.")
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            parser.error("The selected GPU must support bfloat16.")
        rig = values["rig_intervals"].tolist()
        if model is None:
            model = load_model(model_dir, rig, device)
            wan_dir = resolve_model(args.wan, ["Wan2.1_VAE.pth"])
            vae = load_vae(wan_dir, device)
        elif last_rig != rig:
            model.video_buckets, model.lidar_buckets = build_buckets(assign_views(rig))
        last_rig = rig
        if encoder is None:
            text_dir = resolve_model(args.wan, ["models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*"])
            encoder = load_text_encoder(text_dir, device)
        context = encoder([text], device)[0]
        values["first_latent"] = first_latent(vae, values, device)
        for out, repeat, seed in jobs:
            result = predict(model, vae, values, context, steps=args.steps, shift=args.shift, seed=seed, device=device)
            write_prediction(out, result, scene, tokens, repeat, seed, values, key)


if __name__ == "__main__":
    main()
