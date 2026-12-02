"""Fit SplatAD on alternating generated times and score held-out real observations."""

import argparse
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory, NamedTemporaryFile

HERE = Path(__file__).resolve().parent
KEYS = ("psnr", "ssim", "lpips", "depth", "cd", "mae")


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def run_scene(meta, case, archive, out, source, modalities, detector, common_hash):
    from fit import fit
    from prepare import pack, read
    import numpy as np

    scene = case["scene"]
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(common_hash)
    digest.update(json.dumps(case, sort_keys=True).encode())
    digest.update(json.dumps([meta.camera_files[scene], meta.lidar_files[scene]]).encode())
    names = set(meta.lidar_files[scene])
    names.update(f for row in meta.camera_files[scene] for f in row)
    # Include physical data, calibration and poses so resumed results can't belong to an old split.
    for name in sorted(names):
        row = meta.samples[name]
        record = [
            name,
            file_hash(meta.dataset / name),
            row,
            meta.egos[row["ego_pose_token"]],
            meta.cal[row["calibrated_sensor_token"]],
        ]
        digest.update(json.dumps(record, sort_keys=True).encode())
    if archive is not None:
        with np.load(archive, allow_pickle=False) as pred:
            if "repeat" in pred and not np.array_equal(pred["repeat"], 0):
                raise ValueError(f"{archive}: expected repeat 0")
            if source.lower() == "landv" or "condition_sha256" in pred:
                seed = read("seed_table.json")["scenes"][case["scene_token"]]["repeats"][0]["noise_seed"]
                if not np.array_equal(pred["seed"], seed) or not np.array_equal(pred["repeat"], 0):
                    raise ValueError(f"{archive}: incorrect LandV seed or repeat")
        digest.update(file_hash(archive).encode())
    identity = digest.hexdigest()
    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reports = {}
        for mod in modalities:
            saved = out / mod / "metrics.json"
            if saved.exists():
                report = json.loads(saved.read_text())
                if (
                    report.get("identity") != identity
                    or report.get("tokens") != case["tokens"]
                    or report["inputs"] != mod
                    or report["source"] != source
                ):
                    raise ValueError(f"{saved}: protocol or inputs changed. Select a fresh --work-dir.")
                reports[mod] = report
        if len(reports) < len(modalities):
            with TemporaryDirectory(dir=out) as directory:
                inputs = pack(
                    meta,
                    case,
                    archive,
                    Path(directory),
                    detector,
                    "rgb" if modalities == ["rgb"] else "rgb_range",
                )
                for mod in modalities:
                    if mod not in reports:
                        reports[mod] = fit(scene, source, mod, inputs, out / mod, case["tokens"], identity)
        if len(reports) == 2:
            for key in ("rgb_hash", "rgb_order_hash", "init_hash"):
                if reports["rgb"][key] != reports["rgb_range"][key]:
                    raise RuntimeError(f"{scene}: RGB ablation arms differ at {key}")
        return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nuscenes", required=True, type=Path)
    p.add_argument("--predictions", type=Path, help="directory of native LandV-format <scene>_r0.npz files")
    p.add_argument("--ground-truth", action="store_true", help="fit on real observations as a reference")
    p.add_argument("--source", help="method label for the results")
    p.add_argument("--scene", help="evaluate one frozen window")
    p.add_argument("--inputs", choices=("both", "rgb", "rgb_range"), default="both")
    p.add_argument("--detector", default="yolov8m.pt", help="Ultralytics YOLOv8m weights")
    p.add_argument("--device", default="cuda", help="cuda or cuda:N")
    p.add_argument("--work-dir", type=Path, help="save per-scene metrics and reuse matching completed fits")
    p.add_argument("--out", type=Path, default=Path("runs/reconstruction.json"))
    args = p.parse_args()
    if bool(args.predictions) == args.ground_truth:
        p.error("specify either --predictions or --ground-truth")
    source = args.source or ("gt" if args.ground_truth else "prediction")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", source):
        p.error("--source must be a short filename-safe label")
    match = re.fullmatch(r"cuda(?::([0-9]+))?", args.device)
    if not match:
        p.error("SplatAD requires a CUDA device")
    if match[1] is not None:
        # Upstream gsplat and YOLO use logical cuda:0. Isolate the requested device
        # before importing either library, respecting any pre-existing visibility mask.
        i = int(match[1])
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = visible.split(",") if visible is not None else None
        if ids is not None and i >= len(ids):
            p.error("--device exceeds the visible CUDA device list")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(i) if ids is None else ids[i]
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    from prepare import Metadata, read
    from ultralytics import YOLO
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        p.error("CUDA unavailable in this environment")
    torch.set_num_threads(2)
    cases = [c for c in read("windows.json")["cases"] if not args.scene or c["scene"] == args.scene]
    if not cases:
        p.error("unknown GS scene")
    work = args.work_dir or args.out.parent / "gs-fits"
    detector = YOLO(args.detector)
    digest = hashlib.sha256()
    for f in (
        HERE / "run.py",
        HERE / "prepare.py",
        HERE / "fit.py",
        HERE / "initialization.py",
        HERE / "small_actors.py",
        HERE / "scoring.py",
        HERE / "data/camera_geometry.npz",
        HERE.parent / "lidar.py",
        HERE.parent / "data/beam_elevation_rad.json",
        Path(detector.ckpt_path),
    ):
        digest.update(file_hash(f).encode())
    for library in ("torch", "ultralytics", "numpy", "opencv-python", "torchmetrics"):
        digest.update(version(library).encode())
    # Identify the actual renderer code and its loaded CUDA implementation even for editable installs.
    import nerfstudio
    import gsplat
    from gsplat.cuda._backend import _C

    for module in (nerfstudio, gsplat):
        for path in sorted(Path(module.__path__[0]).rglob("*.py")):
            digest.update(file_hash(path).encode())
    if _C is None:
        raise RuntimeError("The SplatAD CUDA extension did not load. Check the installation instructions.")
    digest.update(file_hash(Path(_C.__file__)).encode())
    modalities = ["rgb", "rgb_range"] if args.inputs == "both" else [args.inputs]
    meta = Metadata(args.nuscenes, [c["scene"] for c in cases])
    details = {}
    for case in cases:
        scene = case["scene"]
        archive = args.predictions / (scene + "_r0.npz") if args.predictions is not None else None
        if archive is not None and not archive.is_file():
            p.error(f"missing frozen prediction {archive}")
        reports = run_scene(
            meta, case, archive, work / scene / source, source, modalities, detector, digest.digest()
        )
        details[scene] = {}
        for mod, report in reports.items():
            details[scene][mod] = {
                k: float(np.mean([r[k] for r in report["images" if k in KEYS[:3] else "scans"]]))
                for k in KEYS
            }
        print(scene, details[scene], flush=True)
    scores = {
        mod: {k: float(np.mean([s[mod][k] for s in details.values()])) for k in KEYS} for mod in modalities
    }
    write_json(args.out, {"source": source, "scenes": len(details), "scores": scores, "details": details})
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
