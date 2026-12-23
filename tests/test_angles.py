import unittest
import numpy as np
from experiments.angles import clouds, vectors, flow, ANGLES, PROFILES
from experiments.batch import paired
from experiments.model import Case, solve, sample


class SweepTests(unittest.TestCase):
    def test_axes(self):
        for a in ANGLES:
            for profile in PROFILES:
                w, v, _, _ = vectors(a, profile)
                self.assertAlmostEqual(np.linalg.norm(w), 1)
                self.assertAlmostEqual(np.linalg.norm(v), 1)
                self.assertAlmostEqual(w @ v, np.cos(np.deg2rad(a)))

    def test_figure8_limit(self):
        q, z, n = clouds(20261223, 0)
        ref_q, ref_u = sample(Case(), np.random.default_rng(20261223), .9)
        np.testing.assert_array_equal(q[0], ref_q)
        np.testing.assert_allclose((flow(q,z,0,"matched")+.9*n)[0], ref_u, atol=1e-14)

    def test_against_reference(self):
        q, z, n = (x[:8] for x in clouds(317, 0))
        for profile in PROFILES:
            for a in (5,45,90,135,175,180):
                for sigma in (0, .9, 2):
                    u = flow(q,z,a,profile)+sigma*n
                    estimates, statuses, _ = paired(q,u)
                    for i in range(len(q)):
                        ref = solve(q[i],u[i],"perspective")
                        self.assertEqual(statuses[i],ref.status)
                        if ref.status == "ok":
                            np.testing.assert_allclose(estimates[i], [ref.v0,ref.star],
                                                       rtol=0,atol=2e-6 if not sigma else 1e-7)
