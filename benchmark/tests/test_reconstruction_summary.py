"""Check the held-out reconstruction protocol without fitting a Gaussian scene."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from reconstruction import summary


class ReconstructionTests(unittest.TestCase):
    def test_release_scores_and_paired_intervals(self):
        cases = json.loads((summary.DATA / "windows.json").read_text())["cases"]
        windows = {case["scene"]: case for case in cases}
        camera_files = json.loads((summary.DATA / "camera_files.json").read_text())
        lidar_files = json.loads((summary.DATA / "lidar_files.json").read_text())
        seeds = json.loads((summary.DATA / "seed_table.json").read_text())["scenes"]
        self.assertEqual(len(windows), 150)
        for case in cases:
            scene = case["scene"]
            seen = set()
            chosen = []
            for i, (cameras, scan) in enumerate(zip(camera_files[scene], lidar_files[scene])):
                ids = set(cameras) | {scan}
                self.assertEqual(len(ids), 7)
                if seen.isdisjoint(ids):
                    seen.update(ids)
                    if i:
                        chosen.append(i)
            self.assertEqual((case["train"], case["test"]), (chosen[::2], chosen[1::2]))
            self.assertEqual(seeds[case["scene_token"]]["repeats"], [{"repeat": 0, "noise_seed": 2026112601}])
        with (summary.DATA / "per_scene.csv").open() as f:
            groups = summary.group_rows(csv.DictReader(f), windows)
        report = summary.summarize(groups, windows, ("landv", "uniscene"))
        self.assertEqual(len(report["groups"]), 6)
        for group in report["groups"]:
            self.assertEqual((group["scenes"], group["test_images"], group["test_scans"]), (150, 6474, 1079))
        paired = next(r["scores"] for r in report["paired"] if r["inputs"] == "rgb_range")
        self.assertAlmostEqual(paired["mae"]["gain"], 2.150, places=3)
        self.assertEqual([round(x, 3) for x in paired["mae"]["ci95"]], [1.970, 2.323])
        self.assertEqual(paired["mae"]["wins"], 145)

    def test_rejects_missing_held_out_camera(self):
        case = {"train": [1, 3], "test": [2], "tokens": list(range(17))}
        result = dict(scene="test", source="landv", inputs="rgb", rgb_updates=4000, range_updates=0,
                      images=[dict(frame=2, camera=i) for i in range(5)], scans=[dict(frame=2)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "metrics.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "held-out images"):
                list(summary.run_rows(path, {"test": case}))


if __name__ == "__main__":
    unittest.main()
