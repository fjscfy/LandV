"""Run with python -m unittest discover -s inference -p test_references.py."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from preparation.references import WINDOW_POLICY, load_references, window_id
from prepare_references import Candidate, automatic_references, select_references


class ReferenceTests(unittest.TestCase):
    def test_sample_only_outside_the_closed_window(self):
        def crop(name, annotation_time, camera_time):
            return Candidate(annotation_time, camera_time, Path(name), (0, 0, 64, 64))

        before = crop("before", 9, 8)
        after = crop("after", 21, 22)
        excluded = [
            crop("first", 10, 10),
            crop("last", 20, 20),
            crop("inside", 15, 15),
            crop("camera-at-start", 9, 10),
            crop("annotation-at-end", 20, 21),
        ]
        candidates = {"car": [before, after, *excluded], "bus": excluded, "van": [after]}
        seen = set()
        for seed in range(32):
            selected = select_references(candidates, ["bus", "car"], (10, 20), "clip", seed)
            self.assertEqual(set(selected), {"car"})
            self.assertEqual(
                selected, select_references(candidates, ["car", "bus"], (10, 20), "clip", seed)
            )
            seen.add(selected["car"][0])
        self.assertEqual(seen, {before.path, after.path})

    def test_same_track_in_two_windows(self):
        first = [str(i) for i in range(17)]
        second = [str(i) for i in range(8, 25)]
        empty = [str(i) for i in range(16, 33)]
        windows = [window_id(tokens) for tokens in (first, second, empty)]
        features = {
            windows[0] + ":car": np.ones(384, dtype=np.float16),
            windows[1] + ":car": np.full(384, 2, dtype=np.float16),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "refs.safetensors"
            metadata = {"reference_policy": WINDOW_POLICY, "windows": json.dumps(windows)}
            save_file(features, path, metadata=metadata)
            for tokens, expected in ((first, 1), (second, 2)):
                refs, _ = load_references(path, tokens, {"car": 0, "bus": 1})
                self.assertEqual(set(refs), {0})
                self.assertTrue(np.all(refs[0] == expected))
            self.assertEqual(load_references(path, empty, {"car": 0})[0], {})
            with self.assertRaises(ValueError):
                load_references(path, list(reversed(first)), {"car": 0})

    def test_one_scene_with_two_manifest_windows(self):
        cases = [
            {
                "scene": "scene-a",
                "case_id": case_id,
                "tokens": [str(t) for t in times],
                "timestamps": list(times),
            }
            for case_id, times in (("early", range(10, 27)), ("late", range(30, 47)))
        ]
        scene = {"name": "scene-a"}
        bounds = (0, 0, 64, 64)
        candidates = {"car": [Candidate(t, t, Path(str(t)), bounds) for t in (15, 35)]}

        def sensor_rows(nusc, scene, start, manifest, case_id):
            case = next(case for case in cases if case["case_id"] == case_id)
            rows = [{"timestamp": t} for t in case["timestamps"]]
            return [[row] for row in rows], rows, case["tokens"]

        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "windows.json"
            manifest.write_text(json.dumps(cases))
            with (
                patch("prepare_references.scene_candidates", return_value=candidates),
                patch("prepare.select_window", side_effect=sensor_rows),
                patch("prepare.window_instances", return_value=["car"]),
            ):
                crops, covered = automatic_references(
                    SimpleNamespace(scene=[scene]), None, 0, [manifest], seed=0
                )
        early, late = (window_id(case["tokens"]) for case in cases)
        self.assertEqual(covered, {early, late})
        self.assertEqual(crops, {
            early + ":car": (Path("35"), bounds),
            late + ":car": (Path("15"), bounds),
        })
