"""Rebuild the scene-weighted reconstruction table and paired comparisons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
IMAGE_METRICS = ("psnr", "ssim", "lpips")
SCAN_METRICS = ("depth", "cd", "mae")
METRICS = IMAGE_METRICS + SCAN_METRICS
INPUTS = ("rgb", "rgb_range")
BOOTSTRAP_SEED = 19
BOOTSTRAP_SAMPLES = 10000


def run_rows(root, windows):
    paths = sorted(root.rglob("metrics.json"))
    if not paths:
        raise ValueError(f"No metrics.json files under {root}")
    for path in paths:
        run = json.loads(path.read_text())
        scene = run["scene"]
        source = run.get("source") or run["route"]
        inputs = run.get("inputs") or run["modality"]
        case = windows[scene]
        if "tokens" in run and run["tokens"] != case["tokens"]:
            raise ValueError(f"{path}: window tokens differ")
        if "window_first_token" in run and run["window_first_token"] != case["tokens"][0]:
            raise ValueError(f"{path}: window start differs")
        if (run["rgb_updates"], run["range_updates"]) != (4000, 1000 if inputs == "rgb_range" else 0):
            raise ValueError(f"{path}: unexpected fitting budget")
        frames = case["test"]
        images, scans = run["images"], run["scans"]
        if sorted((i["frame"], i["camera"]) for i in images) != [(f, k) for f in frames for k in range(6)]:
            raise ValueError(f"{path}: held-out images differ")
        if sorted(s["frame"] for s in scans) != frames:
            raise ValueError(f"{path}: held-out scans differ")
        row = dict(scene=scene, source=source, inputs=inputs, train_frames=run["frames"], test_frames=len(frames))
        for records, metrics in [(images, IMAGE_METRICS), (scans, SCAN_METRICS)]:
            for name in metrics:
                row[name] = np.mean([r[name] for r in records])
        yield row


def group_rows(rows, windows):
    groups = {}
    for row in rows:
        scene, source, inputs = row["scene"], row["source"], row["inputs"]
        if scene not in windows or not source or inputs not in INPUTS:
            raise ValueError(f"Unknown scene, missing source, or invalid GS inputs: {(scene, source, inputs)}")
        expected = windows[scene]
        if (int(row["train_frames"]), int(row["test_frames"])) != (len(expected["train"]), len(expected["test"])):
            raise ValueError(f"{scene}: split counts differ")
        group = groups.setdefault((source, inputs), {})
        if scene in group:
            raise ValueError(f"Duplicate scene {scene} for {source}/{inputs}")
        values = np.asarray([float(row[name]) for name in METRICS])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite scores for {(scene, source, inputs)}")
        group[scene] = values
    if not groups:
        raise ValueError("No scene scores")
    return groups


def summarize(groups, windows, pair):
    means = []
    for (source, inputs), by_scene in sorted(groups.items()):
        train = sum(len(windows[s]["train"]) for s in by_scene)
        test = sum(len(windows[s]["test"]) for s in by_scene)
        averages = np.mean(list(by_scene.values()), axis=0)
        means.append(dict(source=source, inputs=inputs, scenes=len(by_scene), train_times=train,
                          test_images=6 * test, test_scans=test, scores=dict(zip(METRICS, averages))))

    comparisons = []
    for mode in INPUTS:
        if not pair or any((source, mode) not in groups for source in pair):
            continue
        left, right = [groups[source, mode] for source in pair]
        if left.keys() != right.keys():
            raise ValueError(f"Cannot pair {pair[0]} and {pair[1]} in {mode}: different scene sets")
        scenes = sorted(left)
        diffs = np.stack([left[s] - right[s] for s in scenes])
        diffs[:, 2:] *= -1  # PSNR and SSIM increase; the four errors decrease.
        scores = {}
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        samples = rng.integers(0, len(scenes), (BOOTSTRAP_SAMPLES, len(scenes)))
        for i, name in enumerate(METRICS):
            d = diffs[:, i]
            scores[name] = dict(gain=float(d.mean()), wins=int((d > 0).sum()))
            if len(scenes) > 1:
                scores[name]["ci95"] = np.percentile(d[samples].mean(axis=1), [2.5, 97.5]).tolist()
        comparisons.append(dict(method=pair[0], baseline=pair[1], inputs=mode, scenes=len(scenes), scores=scores))
    return dict(protocol_scenes=len(windows), groups=means, paired=comparisons,
                bootstrap=dict(unit="scene", resamples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--scores", type=Path, default=DATA / "per_scene.csv", help="Per-scene CSV (default: release scores)")
    source.add_argument("--runs", type=Path, help="Read per-fit metrics.json files recursively instead of the CSV")
    p.add_argument("--compare", nargs=2, metavar=("METHOD", "BASELINE"), help="Paired gains; default: landv vs uniscene if present")
    p.add_argument("--output", type=Path, help="Save the full-precision report as JSON")
    args = p.parse_args()
    cases = json.loads((DATA / "windows.json").read_text())["cases"]
    windows = {case["scene"]: case for case in cases}
    if args.runs:
        groups = group_rows(run_rows(args.runs, windows), windows)
    else:
        with args.scores.open(newline="") as stream:
            groups = group_rows(csv.DictReader(stream), windows)
    report = summarize(groups, windows, args.compare or ("landv", "uniscene"))
    if args.compare and (args.compare[0] == args.compare[1] or not report["paired"]):
        p.error("--compare needs two different sources evaluated in a common GS input mode")
    print("Source / GS inputs\tScenes\t" + "\t".join(METRICS))
    for row in report["groups"]:
        print(f"{row['source']} / {row['inputs']}\t{row['scenes']}/{len(windows)}\t" +
              "\t".join(f"{row['scores'][k]:.3f}" for k in METRICS))
    for comp in report["paired"]:
        print(f"\n{comp['method']} vs {comp['baseline']}, {comp['inputs']} (positive favors {comp['method']})")
        for name, score in comp["scores"].items():
            ci = score.get("ci95")
            interval = f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""
            print(f"{name}: {score['gain']:+.3f}{interval}, {score['wins']}/{comp['scenes']} wins")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
