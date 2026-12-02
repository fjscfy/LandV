import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import evaluate


class EvaluationTests(unittest.TestCase):
    def test_all_groups_use_their_own_windows_and_write_one_report(self):
        details = {
            "video": {"fid": {"pooled": 1.0}, "fvd": {"pooled": 2.0}},
            "lidar": {"mmd_x1e4": 3.0, "jsd": 0.04},
            "cgq": {"global": {"delta_1.25": 0.75}, "object": {"delta_1.25": None}},
            "ocpr": {"overall": {"ocpr_percent": 90.0}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("val150", "ocpr", "nuscenes"):
                (root / directory).mkdir()
            out = root / "runs" / "scores.json"
            calls = []

            def scorer(python, script, *args):
                calls.append(script)
                dest = args[args.index("--out") + 1]
                if args[0] == "reference":
                    dest.touch()
                    return
                cohort = "ocpr" if script == "ocpr.py" else "val150"
                self.assertEqual(args[args.index("--predictions") + 1], root / cohort)
                if script == "ocpr.py":
                    self.assertEqual(python, "judge-python")
                dest.write_text(json.dumps(details[Path(script).stem]))

            argv = ["evaluate.py", "--predictions", str(root), "--nuscenes", str(root / "nuscenes"),
                    "--ocpr-python", "judge-python", "--out", str(out)]
            with patch.object(sys, "argv", argv), patch.object(evaluate, "run", scorer):
                evaluate.main()
            self.assertEqual(calls, ["video.py", "video.py", "lidar.py", "cgq.py", "ocpr.py"])
            result = json.loads(out.read_text())
            self.assertEqual(result["details"], details)
            self.assertEqual(result["scores"], {"fid": 1.0, "fvd": 2.0, "mmd_x1e4": 3.0, "jsd": 0.04,
                             "global_cgq_percent": 75.0, "object_cgq_percent": None, "ocpr_percent": 90.0})

    def test_cached_video_runs_without_nuscenes_and_preserves_report_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "video-reference.npz").touch()
            out = root / "scores.json"
            out.write_text("previous report")
            argv = ["evaluate.py", "--predictions", str(root), "--metrics", "video", "--out", str(out)]
            with patch.object(sys, "argv", argv), patch.object(evaluate, "run") as scorer:
                scorer.side_effect = subprocess.CalledProcessError(1, "video.py")
                with self.assertRaises(subprocess.CalledProcessError):
                    evaluate.main()
            self.assertEqual(scorer.call_count, 1)
            self.assertEqual(scorer.call_args.args[1:3], ("video.py", "score"))
            self.assertEqual(out.read_text(), "previous report")

    def test_reconstruction_uses_separate_windows_and_persistent_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("val150", "gs150", "nuscenes"):
                (root / folder).mkdir()
            output = root / "runs" / "scores.json"
            details = {"scores": {"rgb": {"psnr": 20, "mae": 12}, "rgb_range": {"psnr": 21, "mae": 3}}}

            def scorer(python, script, *args):
                self.assertEqual((python, script), ("splat-python", "reconstruction/run.py"))
                options = dict(zip(args[::2], args[1::2]))
                self.assertEqual(options["--predictions"], root / "gs150")
                self.assertEqual(options["--work-dir"], output.parent / "gs-fits")
                self.assertEqual(options["--scene"], "scene-0003")
                options["--out"].write_text(json.dumps(details))

            argv = ["evaluate.py", "--metrics", "reconstruction", "--predictions", str(root),
                    "--nuscenes", str(root / "nuscenes"), "--reconstruction-python", "splat-python",
                    "--reconstruction-scene", "scene-0003", "--out", str(output)]
            with patch.object(sys, "argv", argv), patch.object(evaluate, "run", scorer):
                evaluate.main()
            report = json.loads(output.read_text())
            self.assertEqual(report["details"]["reconstruction"], details)
            self.assertEqual(report["scores"]["gs_rgb_range_mae_m"], 12)
            self.assertEqual(report["scores"]["gs_rgb_lidar_range_mae_m"], 3)
