"""Small protocol tests independent of Pi3X and nuScenes downloads."""
import unittest

import numpy as np

from cgq import H, W, agreement, camera_scale, points_in_box, sample_depth, visible_returns


class GeometryTests(unittest.TestCase):
    def test_full_cloud_occlusion_and_3d_box(self):
        world = np.array([[0., 0, 9.], [0, 0, 5.], [0.1, 0, 9.]])
        k = np.array([[500., 0., 416.], [0., 500., 240.], [0., 0., 1.]])
        indices, _, _, _ = visible_returns(world, np.eye(4), k)
        corners = [[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (8.,10.)]
        np.testing.assert_array_equal(np.sort(indices), [1,2])
        np.testing.assert_array_equal(points_in_box(world[indices], corners), [False,True])

    def test_threshold_and_sampling(self):
        result = agreement(np.array([10., 12.5, np.nan]), np.array([10.,10.,10.]))
        self.assertEqual(result["delta_1.25"], 1/3)
        self.assertIsNone(agreement(np.array([]), np.array([]))["delta_1.25"])
        image = np.broadcast_to(np.arange(W, dtype=np.float32), (H,W))
        np.testing.assert_allclose(sample_depth(image, np.array([4.75]), np.array([7.1])), [4.75])

    def test_metric_scale(self):
        poses = np.broadcast_to(np.eye(4), (18,4,4)).astype(np.float32).copy()
        poses[:, :3, 3] = np.random.default_rng(42).normal(size=(18,3))
        predicted = poses.copy()
        predicted[:, :3, 3] = .45*poses[:, :3, 3] + [1.,3.,5.]
        self.assertAlmostEqual(camera_scale(predicted, poses), .45, places=6)
