"""Small CPU regression checks for the LiDAR and OCPR protocols."""
import json
import unittest

import numpy as np

import lidar
import ocpr


class LidarTests(unittest.TestCase):
    def test_pooling_and_set_metrics(self):
        # Occupancy counts binary voxels, not returns. Cell (0,0) belongs only
        # to the first adaptive bin; that bin spans 7×7×35 voxels.
        corner = lidar.GRID_MIN + np.array([[0.02, 0.02, 0.03]])
        h = lidar.bev_histogram(np.repeat(corner, 3, axis=0))
        self.assertEqual(np.count_nonzero(h), 1)
        self.assertAlmostEqual(h[0, 0], 1 / (7 * 7 * 35), places=10)
        shifted = np.roll(h, 2, axis=1)
        values = lidar.distances([h, shifted], [h, shifted])
        self.assertAlmostEqual(values["jsd"], 0)
        self.assertAlmostEqual(values["mmd_x1e4"], 0)
        distinct = lidar.distances([h], [shifted])
        self.assertAlmostEqual(distinct["mmd_x1e4"], 1e4 * (2 - 2 * np.exp(-4)), places=6)


class OcprTests(unittest.TestCase):
    def test_stages_and_order(self):
        protocol = ocpr.read("ocpr_protocol.json")
        pair = ocpr.read("ocpr_pairs.json")[0]
        calls = []
        def ask(images, prompt):
            calls.append(tuple(images))
            if len(images) == 1:
                return '```json\n{"recognizable":"yes","reason":"clear"}\n```'
            return json.dumps({"consistent": "yes" if images[0] == 1 else "uncertain"})
        row = ocpr.evaluate_pair(pair, [1, 2], protocol, ask)
        self.assertEqual(calls, [(1,), (2,), (1, 2), (2, 1)])
        self.assertFalse(row["passed"])
        self.assertEqual(ocpr.summary([row])["recognized"], 1)

    def test_unrecognized_and_invalid(self):
        protocol = ocpr.read("ocpr_protocol.json")
        pair = ocpr.read("ocpr_pairs.json")[0]
        def ask(images, prompt):
            self.assertEqual(len(images), 1)
            return '{"recognizable":"no","reason":"missing"}'
        row = ocpr.evaluate_pair(pair, ["a", "b"], protocol, ask)
        self.assertEqual(row["consistency_ab_ba"], [])
        with self.assertRaises(ValueError):
            ocpr.decision('{"consistent":"yes"} {"consistent":"no"}', "consistent", {"yes", "no"})


if __name__ == "__main__":
    unittest.main()
