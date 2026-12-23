"""Cross-check the physical simulator, row scaling and paired scoring."""
import unittest

import numpy as np

from experiments.metrics import angle, summarize
from experiments.model import (
    AXES, CENTER, FOCAL_PX, HALF, N_POINTS, Case, lift, perspective_matrix,
    project, sample, solve,
)
from experiments.run import Job, simulate
from spherical_flow.estimators import ma_2000 as ma


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_pixel_calibration_and_speed_ratio(self):
        self.assertAlmostEqual(HALF * FOCAL_PX, 256)
        q = np.array([[0., 0., 1.]])
        z = np.array([CENTER])
        c = Case()
        translation = project(q, z, c.velocity, np.zeros(3))
        rotation = project(q, z, np.zeros(3), c.omega)
        self.assertAlmostEqual(np.linalg.norm(translation) / np.linalg.norm(rotation), 5.)
        for r, factor in (("X", 0), ("-X", 2)):
            c = Case(translation="Y", rotation=r, ratio=1.)
            np.testing.assert_allclose(project(q, z, c.velocity, c.omega),
                                       -factor * rotation, atol=1e-14)

    def test_projection_by_finite_difference(self):
        p = self.rng.uniform(1, 200, (N_POINTS, 3))
        q = p / p[:, 2:3]
        c = Case(rotation="Z")
        dp = np.cross(c.omega, p) + c.velocity
        h = 1e-6
        plus, minus = p + h*dp, p - h*dp
        numeric = (plus / plus[:, 2:3] - minus / minus[:, 2:3]) / (2*h)
        np.testing.assert_allclose(project(q, p[:, 2], c.velocity, c.omega), numeric,
                                   atol=1e-8, rtol=1e-7)

    def test_pixel_noise_only_on_first_two_coordinates(self):
        q, u = sample(Case(), self.rng, 0)
        q2, u2 = sample(Case(), np.random.default_rng(42), 1.7)
        np.testing.assert_array_equal(q, q2)
        np.testing.assert_array_equal(u2[:, 2], 0)
        # sample() consumes the Gaussian draw even at sigma=0.
        reference = np.random.default_rng(42)
        reference.random(3*N_POINTS)  # two coordinates and one depth per point
        np.testing.assert_allclose((u2-u)[:, :2]*FOCAL_PX,
                                   reference.normal(size=(N_POINTS, 2))*1.7, atol=1e-13)
        obs = lift(q, u2)
        np.testing.assert_allclose(np.sum(obs.bearings * obs.optical_flow, axis=1), 0, atol=1e-15)

    def test_perspective_matches_equation_50(self):
        q, u = sample(Case(), self.rng, 1)
        x, y = q[:, :2].T
        a, b = u[:, :2].T
        direct = np.column_stack((-b, a, x*b-y*a, x*x, 2*x*y, 2*x, y*y, 2*y, np.ones_like(x)))
        obs = lift(q, u)
        np.testing.assert_allclose(perspective_matrix(obs, q), direct, atol=1e-14)
        self.assertGreater(np.linalg.norm(direct - ma.build_design_matrix(obs)), 0.1)

    def test_noiseless_both_projections_all_axis_pairs_and_signs(self):
        for t in AXES:
            for r in ("X", "Y", "Z", "-X"):
                c = Case(translation=t, rotation=r)
                q, u = sample(c, self.rng, 0)
                for projection in ("perspective", "sphere"):
                    for sign in (-1, 1):
                        pair = solve(q, sign*u, projection)
                        self.assertEqual(pair.status, "ok")
                        self.assertLess(angle(pair.v0, sign*AXES[t]), 1e-9)
                        self.assertLess(angle(pair.star, sign*AXES[t]), 1e-4)

    def test_candidate_agrees_with_direct_spectral_formula(self):
        # Independent check of Eq. 65 without rotation matrices or acos.
        # The extreme eigenvectors are the sum/difference bisectors.
        for r in ("X", "Y", "Z", "-X"):
            for sigma in (0.01, 0.9, 2.):
                q, u = sample(Case(rotation=r), self.rng, sigma)
                pair = solve(q, u, "perspective")
                self.assertEqual(pair.status, "ok")
                x, y = q[:, :2].T
                a, b = u[:, :2].T
                rows = np.column_stack((-b, a, x*b-y*a, x*x, 2*x*y, 2*x, y*y, 2*y, np.ones_like(x)))
                e = np.linalg.svd(rows, full_matrices=False)[2][-1]
                e /= np.linalg.norm(e[:3])
                e *= np.sign(e[:3] @ pair.v0)
                np.testing.assert_allclose(e[:3], pair.v0, atol=1e-11)
                s = e[[[3, 4, 5], [4, 6, 7], [5, 7, 8]]]
                (low, mid, high), basis = np.linalg.eigh(s)
                low, high = min(low, 0), max(high, 0)
                first = (2*high + mid - low)/3
                last = (2*low + mid - high)/3
                p = basis[:, 2] * np.sqrt(-last/(first-last))
                m = basis[:, 0] * np.sqrt(first/(first-last))
                options = np.array([p+m, p-m, -p+m, -p-m])
                best = options[np.argmax(options @ e[:3])]
                np.testing.assert_allclose(best, pair.star, atol=1e-9)

    def test_no_fabricated_pair_for_degenerate_input(self):
        q = np.tile([0., 0., 1.], (12, 1))
        for projection in ("perspective", "sphere"):
            p = solve(q, np.zeros_like(q), projection)
            self.assertEqual(p.status, "rank_deficient")
            self.assertIsNone(p.star)

    def test_metrics_and_pairing(self):
        # Opposite +/-10 deg estimates cancel in the mean, but each misses
        # truth by 10 deg. The second method always misses by 20 deg.
        theta = np.deg2rad([[10., 20.], [-10., 20.]])
        v = np.stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)), axis=-1)
        s = summarize(v, AXES["X"])
        for name, value in [("bias_v0", 0), ("bias_star", 20),
                            ("sensitivity_v0", 0), ("mean_error_v0", 10),
                            ("gap", 10), ("ci_low", 10), ("win_v0", 1)]:
            self.assertAlmostEqual(s[name], value)
        self.assertIsNone(s["corr_error"])
        self.assertAlmostEqual(angle(AXES["X"], -AXES["X"]), 180.)

    def test_shared_streams_and_independent_blocks(self):
        def draw(block):
            return simulate(Job("test", Case(), 1., 1234, block=block, count=5))[1]
        np.testing.assert_array_equal(draw(0), draw(0))
        self.assertFalse(np.allclose(draw(0), draw(1)))
