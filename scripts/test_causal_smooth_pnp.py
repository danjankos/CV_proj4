"""Regression checks for the continuous frozen-depth PnP refinement."""

import unittest

import cv2
import numpy as np

from causal_anchored_pose import pnp, smooth_pnp_refinement


class SmoothPnpTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(24)
        self.xyz = rng.normal(size=(84, 3)) * [1.7, 1.0, 0.65] + [0.1, 0, 6.0]
        self.K = np.array([[510., 0., 256.], [0., 490., 170.], [0., 0., 1.]])
        self.rotation = np.array([.04, -.025, .03])
        self.translation = np.array([.35, -.13, .2])
        projected = cv2.projectPoints(self.xyz, self.rotation, self.translation, self.K, None)[0]
        self.xy = projected[:, 0, :].copy()
        self.xy[:-20] += rng.normal(0, .25, (64, 2))
        self.xy[-20:] += rng.normal(0, 65, (20, 2))

    def test_bounded_refinement_handles_large_outliers(self):
        pose, support = pnp(self.xyz, self.xy, self.K, seed=876, smooth=True)
        self.assertIsNotNone(pose)
        self.assertGreaterEqual(len(support), 60)
        w2c = np.linalg.inv(pose)
        recovered = cv2.Rodrigues(w2c[:3, :3])[0].ravel()
        self.assertLess(np.linalg.norm(recovered - self.rotation), .004)
        self.assertLess(np.linalg.norm(w2c[:3, 3] - self.translation), .025)

    def test_crossing_old_inlier_boundary_is_continuous(self):
        projected = cv2.projectPoints(self.xyz[:1], self.rotation, self.translation, self.K, None)[0][0, 0]
        solutions = []
        for delta in (-1e-6, 1e-6):
            moved = self.xy.copy()
            moved[0] = projected + [2.5 + delta, 0]
            rotation, translation = smooth_pnp_refinement(
                self.xyz, moved, self.K, self.rotation, self.translation)
            solutions.append(np.r_[rotation, translation])
        self.assertLess(np.max(np.abs(solutions[1] - solutions[0])), 2e-6)

    def test_motion_hint_with_strong_support_supplies_a_pnp_solution(self):
        transform = np.eye(4)
        transform[:3, :3] = cv2.Rodrigues(self.rotation)[0]
        transform[:3, 3] = self.translation + [.004, 0., 0.]
        diagnostics = {}
        pose, support = pnp(self.xyz, self.xy, self.K, seed=876, smooth=True,
                            motion_hint=np.linalg.inv(transform), diagnostics=diagnostics)
        self.assertTrue(diagnostics["motion_warm_start"])
        self.assertGreaterEqual(len(support), 60)
        self.assertLess(np.linalg.norm(np.linalg.inv(pose)[:3, 3] - self.translation), .025)


if __name__ == "__main__":
    unittest.main()
