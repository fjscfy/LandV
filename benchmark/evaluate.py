"""Evaluate LandV-Bench predictions and write the selected metrics to one JSON file."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
DEFAULT_GROUPS = ("video", "lidar", "cgq", "ocpr")
GROUPS = (*DEFAULT_GROUPS, "reconstruction")


def interpreter(name):
    python = HERE.parent / ".venvs" / name / "bin" / "python"
    return str(python) if python.is_file() else sys.executable


def run(python, script, *args):
    subprocess.run([python, HERE / script, *args], check=True)


def scores_from(reports):
    scores = {}
    if "video" in reports:
        for key in ("fid", "fvd"):
            scores[key] = reports["video"][key]["pooled"]
    if "lidar" in reports:
        for key in ("mmd_x1e4", "jsd"):
            scores[key] = reports["lidar"][key]
    if "cgq" in reports:
        for group in ("global", "object"):
            fraction = reports["cgq"][group]["delta_1.25"]
            scores[f"{group}_cgq_percent"] = 100 * fraction if fraction is not None else None
    if "ocpr" in reports:
        scores["ocpr_percent"] = reports["ocpr"]["overall"]["ocpr_percent"]
    if "reconstruction" in reports:
        for arm, label in (("rgb", "rgb"), ("rgb_range", "rgb_lidar")):
            metrics = reports["reconstruction"]["scores"][arm]
            scores[f"gs_{label}_psnr_db"] = metrics["psnr"]
            scores[f"gs_{label}_range_mae_m"] = metrics["mae"]
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path, help="prediction directory with val150/ and ocpr/")
    parser.add_argument("--nuscenes", type=Path, help="nuScenes trainval root for real video and LiDAR")
    parser.add_argument("--out", type=Path, default=Path("runs/scores.json"))
    parser.add_argument("--metrics", nargs="+", choices=GROUPS, default=DEFAULT_GROUPS,
                        help="default: video lidar cgq ocpr; reconstruction fits a 3D scene per window")
    parser.add_argument("--reference", type=Path, help="reusable real video features (default: video-reference.npz beside the report)")
    parser.add_argument("--ocpr-predictions", type=Path, help="override the OCPR prediction directory")
    parser.add_argument("--device", help="torch device, e.g. cuda:0")
    parser.add_argument("--pi3x-weights", type=Path, help="local Pi3X checkpoint")
    parser.add_argument("--depths", type=Path, help="precomputed RGB depth maps for CGQ")
    parser.add_argument("--ocpr-model", help="local Qwen3.5-9B model directory")
    parser.add_argument("--ocpr-python", help="Python interpreter with the OCPR dependencies")
    parser.add_argument("--reconstruction-python", help="Python interpreter with the SplatAD dependencies")
    parser.add_argument("--reconstruction-scene", help="evaluate one reconstruction window, e.g. scene-0003")
    parser.add_argument("--reconstruction-work-dir", type=Path, help="persistent fit directory (default: gs-fits beside the report)")
    args = parser.parse_args()

    metrics = set(args.metrics)
    root = args.predictions
    main_dir = root / "val150" if (root / "val150").is_dir() else root
    ocpr_dir = args.ocpr_predictions or root / "ocpr"
    if metrics == {"ocpr"} and not args.ocpr_predictions and not ocpr_dir.is_dir():
        ocpr_dir = root
    if metrics & {"video", "lidar", "cgq"} and not main_dir.is_dir():
        parser.error(f"Missing predictions: {main_dir}")
    if "ocpr" in metrics and not ocpr_dir.is_dir():
        parser.error(f"Missing OCPR windows: {ocpr_dir}. Set --ocpr-predictions to their directory.")
    reference = args.reference or args.out.parent / "video-reference.npz"
    if "video" in metrics and reference.resolve() == args.out.resolve():
        parser.error("--reference and --out must be different files")
    if metrics & {"lidar", "reconstruction"} or ("video" in metrics and not reference.is_file()):
        if args.nuscenes is None or not args.nuscenes.is_dir():
            parser.error("Supply --nuscenes for LiDAR, reconstruction or video reference features.")
    gs_dir = root / "gs150"
    if "reconstruction" in metrics:
        if metrics == {"reconstruction"} and not gs_dir.is_dir():
            gs_dir = root
        if not gs_dir.is_dir():
            parser.error(f"Missing reconstruction windows: {gs_dir}")

    device = ["--device", args.device] if args.device else []
    python = interpreter("bench")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp)
        if "video" in metrics:
            if not reference.is_file():
                run(python, "video.py", "reference", "--nuscenes", args.nuscenes, "--out", reference, *device)
            run(python, "video.py", "score", "--predictions", main_dir, "--reference", reference,
                "--method", root.name, "--out", work / "video.json", *device)
        if "lidar" in metrics:
            run(python, "lidar.py", "--predictions", main_dir, "--nuscenes", args.nuscenes, "--out", work / "lidar.json")
        if "cgq" in metrics:
            options = ["--depths", args.depths] if args.depths else []
            if args.pi3x_weights:
                options.extend(["--pi3x-weights", args.pi3x_weights])
            run(python, "cgq.py", "--predictions", main_dir, "--out", work / "cgq.json", *device, *options)
        if "ocpr" in metrics:
            model = ["--model", args.ocpr_model] if args.ocpr_model else []
            run(args.ocpr_python or interpreter("ocpr"), "ocpr.py", "--predictions", ocpr_dir,
                "--out", work / "ocpr.json", *device, *model)
        if "reconstruction" in metrics:
            scene = ["--scene", args.reconstruction_scene] if args.reconstruction_scene else []
            run(args.reconstruction_python or interpreter("reconstruction"), "reconstruction/run.py",
                "--predictions", gs_dir, "--nuscenes", args.nuscenes,
                "--work-dir", args.reconstruction_work_dir or args.out.parent / "gs-fits",
                "--out", work / "reconstruction.json", *scene, *device)

        reports = {group: json.loads((work / f"{group}.json").read_text()) for group in GROUPS if group in metrics}
        scores = scores_from(reports)
        report = work / "scores.json"
        report.write_text(json.dumps({"scores": scores, "details": reports}, indent=2, allow_nan=False) + "\n")
        report.replace(args.out)
    print(json.dumps(scores, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
