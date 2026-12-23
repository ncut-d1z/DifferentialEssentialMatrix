"""Reconstruct the 15 deg, 2 px example. No reweighting or sign changes."""
import argparse
import json
from pathlib import Path
import numpy as np
from .angles import clouds, flow, BLOCKS, TRIALS
from .batch import paired, norm
from .model import AXES
from .metrics import angle
from .plot import read, col
from .run import save_table


def audit(out):
    seed = json.loads((out/"run.json").read_text())["seed"]
    ref = AXES["X"]
    matched = [r for r in read(out,"blocks") if r["profile"] == "matched"]
    grid = {}
    for r in matched:
        if float(r["sigma_px"]) > 0:
            key = (int(r["angle_deg"]), float(r["sigma_px"]))
            grid.setdefault(key, {})[int(r["block"])] = float(r["bias_star"])
    bias_grid = np.array([[values[i] for i in range(BLOCKS)] for values in grid.values()])
    p90, p95 = np.percentile(bias_grid,[90,95],axis=1)
    rows = [r for r in matched if int(r["angle_deg"]) == 15 and float(r["sigma_px"]) == 2]
    assert len(rows) == BLOCKS
    estimates, diagnostics = [], []
    for i, row in enumerate(rows):
        q, z, noise = clouds(seed,i)
        pair, status, _ = paired(q, flow(q,z,15,"matched")+2*noise)
        h = pair[:,1]
        assert int(row['block']) == i and np.all(status == "ok") and len(h) == TRIALS
        np.testing.assert_allclose(norm(h),1,atol=1e-12,rtol=0)
        estimates.append(h)
        m = h.mean(0)
        bias = angle(m, ref)
        np.testing.assert_allclose(bias, float(row["bias_star"]), atol=1e-8)
        leave = angle((h.sum(0)-h)/(len(h)-1),ref)
        diagnostics.append(dict(block=i, n=len(h), weight=1/len(h), mean_x=m[0],
                                mean_y=m[1], mean_z=m[2], resultant=norm(m), bias=bias,
                                p95_error= np.percentile(angle(h,ref),95),
                                max_error=angle(h,ref).max(), over90=int((h[:,0]<0).sum()),
                                loo_min=leave.min(), loo_max=leave.max(),
                                largest_drop=bias-leave.min(), drop_trial=int(leave.argmin())))
        if i == 0:
            save_table(out/"example_trials.csv",[
                dict(trial=j, x=v[0], y=v[1], z=v[2], error=angle(v,ref),
                     bias_without=leave[j]) for j,v in enumerate(h)])
    b = col(diagnostics,"bias")
    save_table(out/"example_blocks.csv",diagnostics)
    y = estimates[0][:,1]
    summary = dict(first=b[0], mean_of_biases=b.mean(),
                   negative_y=int((y<0).sum()), positive_y=int((y>0).sum()),
                   mean_negative_y=y[y<0].mean(), mean_positive_y=y[y>0].mean(),
                   grid_cells=len(grid), first_above_p90=int((bias_grid[:,0]>p90).sum()),
                   first_above_p95=int((bias_grid[:,0]>p95).sum()),
                   mean_above_p95=int((bias_grid.mean(1)>p95).sum()),
                   pooled_bias=angle(np.concatenate(estimates).mean(0),ref),
                   **{f"p{p}": np.percentile(b,p) for p in (5,10,90,95)})
    save_table(out/"example_summary.csv",[summary])
    print(diagnostics[0],summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("results/angles"))
    audit(p.parse_args().out)
