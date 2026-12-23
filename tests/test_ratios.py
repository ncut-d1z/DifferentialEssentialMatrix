import unittest
from pathlib import Path
import numpy as np
from experiments.batch import paired
from experiments.metrics import angle
from experiments.model import solve, RATE, CENTER
from experiments.ratios import clouds, observe, score, TRANS, ROT
from experiments.plot import read, col


class RatioTests(unittest.TestCase):
    def test_center_and_reference(self):
        q, z, noise = clouds(1, size=6)
        for r in (.25, 1, 5, 10):
            center = np.array([[[0.,0.,1.]]])
            np.testing.assert_allclose(observe(center, CENTER, 0, r)[0,0],
                                       RATE*(r-1)*TRANS, atol=1e-14)
            u = observe(q, z, noise, r)
            pair, status, w = paired(q,u)
            for j in range(len(u)):
                ref = solve(q[j],u[j],"perspective")
                self.assertEqual(ref.status,status[j])
                if ref.status == "ok":
                    np.testing.assert_allclose(w[j],ref.omega,atol=1e-8)
                    np.testing.assert_allclose(pair[j],[ref.v0,ref.star],atol=1e-8)

    def test_mean_before_angle(self):
        h = np.stack((ROT*2,TRANS))
        row = score(1,0,{"omega":h},np.array(["ok","ok"]))
        self.assertAlmostEqual(row["bias_omega"],np.degrees(np.arctan(.5)))
        self.assertAlmostEqual(row["unit_bias_omega"],45.)
        self.assertAlmostEqual(row["mean_error_omega"],45.)

    def test_reconstruct_saved_means(self):
        folder = Path(__file__).resolve().parents[1]/"results"/"ratios"
        groups = read(folder,"blocks")
        for total, band in zip(read(folder,"pooled"), read(folder,"percentiles"),strict=True):
            rows = [r for r in groups if r['ratio']==total['ratio']]
            self.assertEqual(len(rows),20)
            weights = col(rows,'ok')
            self.assertEqual(sum(weights),int(total['ok']))
            for name in ("v0","star","omega"):
                mu = [np.average(col(rows,f"mean_{name}_{k}"),weights=weights) for k in "xyz"]
                self.assertAlmostEqual(angle(mu,ROT if name=="omega" else TRANS),
                                       float(total["bias_"+name]),places=7)
                for p in (10,90):
                    self.assertAlmostEqual(np.percentile(col(rows,"bias_"+name),p),
                                           float(band[f"bias_{name}_p{p}"]),places=7)

    def test_first_run_can_exceed_p95(self):
        folder = Path(__file__).resolve().parents[1]/"results"/"angles"
        h = np.stack([col(read(folder,"example_trials"),k) for k in "xyz"],1)
        ref = read(folder,"example_summary")[0]
        self.assertEqual(len(h),200)
        self.assertAlmostEqual(angle(h.mean(0), ROT),float(ref["first"]))
        self.assertGreater(min(angle(h.sum(0)-h, ROT)),float(ref["p95"]))
