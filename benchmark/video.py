#!/usr/bin/env python3
"""Build nuScenes reference features and score six-camera predictions with LandV-Bench."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from video_features import Extractor, I3D, INCEPTION, WCODA, prepare_backends
from video_protocol import (ALIGNMENT, CAMERAS, FILES, generated_clip, prediction,
                            protocol_file, real_clip)

PROTOCOL = "LandV-Bench-video-future16-v1"


def identity(cases):
    return {"protocol": PROTOCOL, "alignment": ALIGNMENT, "scenes": [c["scene"] for c in cases],
            "cameras": list(CAMERAS), "scored_frames": list(range(1, 17)),
            "cohort_sha256": FILES, "inception_sha256": INCEPTION,
            "i3d_sha256": I3D, "wcoda_revision": WCODA}


def allocate(n, repeats):
    # camera, repeat, scene, local observations, feature dimensions
    return {"fid": np.empty((6, repeats, n, 16, 2048), np.float32),
            "fvd": np.empty((6, repeats, n, 1, 400), np.float32)}


def put_features(features, extractor, view, repeat, n, clip):
    fid, fvd = extractor.features(clip)
    if not np.isfinite(fid).all() or not np.isfinite(fvd).all():
        raise ValueError(f"Non-finite model output for scene index {n}, repeat {repeat}, {CAMERAS[view]}")
    features["fid"][view, repeat, n] = fid
    features["fvd"][view, repeat, n, 0] = fvd


def check_reference(path, cases):
    with np.load(path, allow_pickle=False) as stored:
        if json.loads(str(stored["metadata"])) != identity(cases):
            raise ValueError(f"{path}: reference metadata differ from the requested protocol or scenes")
        features = {}
        for name, shape in (("fid", (6, 1, len(cases), 16, 2048)),
                            ("fvd", (6, 1, len(cases), 1, 400))):
            values = stored[name]
            if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"{path}: invalid reference feature array {name}")
            features[name] = values
    return features


def write_output(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            writer(stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def extractor(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    return Extractor(args.cache, device)


def build_reference(args, cases):
    if args.out.exists():
        check_reference(args.out, cases)
        print(f"Verified existing reference features in {args.out}")
        return
    paths = protocol_file("camera_files.json")
    # Report an incomplete nuScenes download before starting feature extraction.
    for case in cases:
        for row in paths[case["scene"]][1:17]:
            for filename in row:
                if not (args.nuscenes / filename).is_file():
                    raise FileNotFoundError(args.nuscenes / filename)
    model = extractor(args)
    features = allocate(len(cases), 1)
    for n, case in enumerate(cases):
        for view in range(6):
            clip = real_clip(args.nuscenes, paths[case["scene"]], view)
            put_features(features, model, view, 0, n, clip)
        print(f"Reference {n+1}/{len(cases)} {case['scene']}", flush=True)
    metadata = json.dumps(identity(cases), sort_keys=True)
    write_output(args.out, lambda handle: np.savez(handle, metadata=metadata, **features))


def predictions(args, cases):
    seeds = protocol_file("seed_table.json")["scenes"]
    for n, case in enumerate(cases):
        for row in seeds[case["scene_token"]]["repeats"]:
            repeat = row["repeat"]
            yield (n, repeat, args.predictions / f"{case['scene']}_r{repeat}.npz",
                   case, row["noise_seed"])


def validate_predictions(args, cases):
    for _, repeat, path, case, seed in predictions(args, cases):
        prediction(path, case, repeat, seed, args.geometry, check_only=True)
    print(f"Verified {len(cases)*4} prediction headers, token lists and seeds.", flush=True)


def summarize(model, metric, predicted, real):
    def distance(left, right):
        dim = left.shape[-1]
        return float(model.distance(metric, left.reshape(-1, dim), right.reshape(-1, dim)))
    by_view = {camera: distance(predicted[v], real[v]) for v, camera in enumerate(CAMERAS)}
    worst = max(by_view, key=by_view.get)
    return {"pooled": distance(predicted, real), "per_view": by_view,
            "view_mean": float(np.mean(list(by_view.values()))), "worst_camera": worst,
            "view_worst": by_view[worst],
            "per_repeat_pooled": {f"r{r}": distance(predicted[:, r], real) for r in range(4)}}


def score(args, cases):
    if len(cases) < 2:
        raise ValueError("At least two scenes are needed for the per-camera covariance")
    real = check_reference(args.reference, cases)
    validate_predictions(args, cases)
    model = extractor(args)
    features = allocate(len(cases), 4)
    for n, repeat, path, case, seed in predictions(args, cases):
        video = prediction(path, case, repeat, seed, args.geometry)
        for view in range(6):
            put_features(features, model, view, repeat, n, generated_clip(video, view, args.geometry))
        print(f"Prediction {n*4+repeat+1}/{len(cases)*4} {path.name}", flush=True)
    n = len(cases)
    report = {"protocol": PROTOCOL, "full_cohort": n == 150, "method": args.method,
              "prediction_geometry": args.geometry, "reference": identity(cases),
              "counts": {"n_scenes": n, "n_repeats": 4, "n_pred_multiview_clips": 4*n,
                         "n_gt_multiview_clips": n, "n_pred_camera_clips": 24*n,
                         "n_gt_camera_clips": 6*n, "n_pred_fid_images": 384*n,
                         "n_gt_fid_images": 96*n}}
    for metric in ("fid", "fvd"):
        report[metric] = summarize(model, metric, features[metric], real[metric])
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    write_output(args.out, lambda handle: handle.write(output.encode("utf-8")))
    print(f"FID {report['fid']['pooled']:.4f}   FVD {report['fvd']['pooled']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    setup = subs.add_parser("setup", help="download and verify the public scoring backends")
    ref = subs.add_parser("reference", help="build reusable reference features from nuScenes")
    ref.add_argument("--nuscenes", type=Path, required=True)
    ref.add_argument("--out", type=Path, required=True)
    check = subs.add_parser("check", help="validate prediction identities, shapes and dtypes")
    run = subs.add_parser("score", help="score predictions against a previously built reference")
    run.add_argument("--reference", type=Path, required=True)
    run.add_argument("--method", default="predictions")
    run.add_argument("--out", type=Path, required=True)
    for cmd in (setup, ref, run):
        cmd.add_argument("--cache", type=Path, default=Path.home()/".cache"/"landv-bench",
                         help="download directory for the two networks and W-CODA backend")
    for cmd in (ref, run):
        cmd.add_argument("--device", help="torch device, e.g. cuda:0 or cpu; default CUDA when available")
    for cmd in (check, run):
        cmd.add_argument("--predictions", type=Path, required=True)
        cmd.add_argument("--geometry", choices=("landv", "raw", "aligned"), default="landv")
    for cmd in (ref, check, run):
        cmd.add_argument("--limit", type=int, default=150,
                         help="use the first N manifest scenes for a diagnostic run (default 150)")
    args = parser.parse_args()
    if args.command == "setup":
        prepare_backends(args.cache)
        print(f"Verified all four backend files in {args.cache}")
        return
    if not 1 <= args.limit <= 150:
        parser.error("--limit must be in [1,150]")
    cases = protocol_file("windows.json")["cases"][:args.limit]
    {"reference": build_reference, "check": validate_predictions, "score": score}[args.command](args, cases)


if __name__ == "__main__":
    main()
