"""Run from the repository root with python -m unittest discover -s benchmark -p test_video.py."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from video import summarize
from video_features import Extractor
from video_protocol import CAMERAS, LANDV_BOX, RAW_BOX, align_rgb, prediction, protocol_file


class VideoProtocolTests(unittest.TestCase):
    def test_cohort_and_seeds(self):
        windows = protocol_file("windows.json")
        seeds = protocol_file("seed_table.json")
        paths = protocol_file("camera_files.json")
        self.assertEqual(tuple(windows["cameras"]), CAMERAS)
        self.assertEqual(len(windows["cases"]), 150)
        self.assertEqual(len(seeds["scenes"]), 150)
        for case in windows["cases"]:
            tokens = case["tokens"]
            self.assertEqual(len(set(tokens)), 17)
            self.assertEqual(tokens[0], case["first_sample_token"])
            self.assertTrue(all(a < b for a, b in zip(case["timestamps"], case["timestamps"][1:])))
            rows = paths[case["scene"]]
            self.assertEqual(len(rows), 17)
            self.assertTrue(all(len(row) == 6 for row in rows))
            scene = case["scene_token"]
            for r, record in enumerate(seeds["scenes"][scene]["repeats"]):
                self.assertEqual(r, record["repeat"])
                for kind in ("noise", "box"):
                    key = f"{seeds['protocol_id']}|{seeds['base_seed']}|{scene}|{r}|{kind}"
                    digest = hashlib.sha256(key.encode()).digest()
                    self.assertEqual(record[kind+"_seed"], int.from_bytes(digest[:8], "big") % (2**63-1))

    def test_input_identity_and_crop(self):
        case = protocol_file("windows.json")["cases"][0]
        seed = protocol_file("seed_table.json")["scenes"][case["scene_token"]]["repeats"][0]["noise_seed"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.npz"
            data = np.zeros((17, 6, 3, 224, 400), dtype=np.uint8)
            np.savez_compressed(path, video=data, scene=case["scene"], repeat=0,
                                seed=seed, tokens=case["tokens"], camera_names=CAMERAS)
            self.assertIsNone(prediction(path, case, 0, seed, "aligned", check_only=True))
            with self.assertRaisesRegex(ValueError, "seed"):
                prediction(path, case, 0, seed-1, "aligned", check_only=True)
            with self.assertRaisesRegex(ValueError, "expected uint8"):
                prediction(path, case, 0, seed, "landv", check_only=True)
        for h, w, box in ((480, 832, LANDV_BOX), (900, 1600, RAW_BOX)):
            rgb = np.full((h, w, 3), [20, 41, 120], dtype=np.uint8)
            image = align_rgb(rgb, box)
            self.assertEqual(image.shape, (224, 400, 3))
            self.assertTrue((image == [20, 41, 120]).all())

    def test_small_sample_distance(self):
        extractor = object.__new__(Extractor)
        a = np.arange(40, dtype=np.float64).reshape(4, 10)
        b = a + 2
        self.assertAlmostEqual(extractor.distance("fid", a, b), 40.)

    def test_pooled_features_and_single_real_cohort(self):
        # A nonlinear diagnostic distance distinguishes pooling from averaging distances.
        class Probe:
            def distance(self, metric, pred, real):
                self_counts.append((len(pred), len(real)))
                return (pred.mean() - real.mean())**2
        self_counts = []
        fake = np.arange(6*4*3, dtype=np.float64).reshape(6, 4, 3, 1, 1)
        real = np.zeros((6, 1, 3, 1, 1))
        score = summarize(Probe(), "fid", fake, real)
        self.assertIn((72, 18), self_counts)
        self.assertEqual(score["pooled"], fake.mean()**2)
        self.assertNotEqual(score["pooled"], score["view_mean"])


if __name__ == "__main__":
    unittest.main()
