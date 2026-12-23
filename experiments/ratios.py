"""Fix noise at 1 px/frame. Scan center image-speed ratios as in Ma §3.1."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from .batch import paired, norm
from .metrics import angle
from .model import AXES, CENTER, RATE, HALF, NEAR, FAR, FOCAL_PX, N_POINTS
from .run import save_table, BLOCKS

SEED, SIZE = 20261224, 500
RATIOS = np.arange(1, 41) / 4
ROT, TRANS = AXES['X'], AXES['Y']


def clouds(block, seed=SEED, size=SIZE):
    rng = np.random.default_rng(np.random.SeedSequence([seed, block, 34]))
    q = np.ones((size, N_POINTS, 3))
    q[..., :2] = rng.uniform(-HALF, HALF, q[..., :2].shape)
    z = rng.uniform(NEAR, FAR, q.shape[:2]+(1,))
    noise = np.zeros_like(q)
    noise[..., :2] = rng.normal(size=q[..., :2].shape) / FOCAL_PX
    return q, z, noise


def observe(q, z, noise, ratio):
    rate = np.cross(RATE*ROT, q) + (ratio*CENTER*RATE)*TRANS/z
    return rate - q*rate[..., 2:] + noise


def score(ratio, block, estimates, status):
    ok = status == "ok"
    row = dict(ratio=ratio, sigma_px=1, block=block, attempted=len(ok), ok=int(ok.sum()),
               failures=json.dumps(Counter(status[~ok]), sort_keys=True))
    for k, values in estimates.items():
        h = values[ok]
        if len(h) < 2 or norm(h.mean(0)) < 1e-12 or np.any(norm(h) < 1e-12):
            raise ValueError(f"Undefined direction for {k} at R={ratio} in block {block}")
        truth = ROT if k == "omega" else TRANS
        # Ma's bias of the vector mean. Do not normalize individual omegas.
        row["bias_"+k] = angle(h.mean(0), truth)
        row["mean_error_"+k] = angle(h, truth).mean()
        row["resultant_"+k] = norm((h/norm(h)[:, None]).mean(0))
        row["over90_"+k] = int((h @ truth < 0).sum())
        if k == "omega":
            row["unit_bias_omega"] = angle((h/norm(h)[:, None]).mean(0), ROT)
            row["rate_bias_deg"] = np.rad2deg(norm(h).mean()-RATE)
        for axis, mean in zip("xyz", h.mean(0)):
            row[f"mean_{k}_{axis}"] = mean
    return row


def run_ratio(args):
    ratio, seed = args
    q, z, noise = [np.concatenate(t) for t in zip(*(clouds(b, seed) for b in range(BLOCKS)))]
    pair, status, w = paired(q, observe(q, z, noise, ratio))
    h = dict(v0=pair[:, 0], star=pair[:, 1], omega=w)
    rows = []
    for b in range(BLOCKS):
        sl = slice(b*SIZE, (b+1)*SIZE)
        rows.append(score(ratio, b, {k: v[sl] for k, v in h.items()}, status[sl]))
    return rows, score(ratio, "all", h, status)


def summarize_blocks(rows):
    table = []
    for r in RATIOS:
        group = [d for d in rows if d['ratio'] == r]
        assert len(group) == BLOCKS
        item = dict(ratio=r)
        for k in ("bias_v0", "bias_star", "bias_omega", "mean_error_v0",
                  "mean_error_star", "mean_error_omega", "rate_bias_deg"):
            for p, value in zip((10, 90), np.percentile([d[k] for d in group], [10, 90])):
                item[f"{k}_p{p}"] = value
        table.append(item)
    return table


def run(out, seed, workers):
    out.mkdir(exist_ok=True, parents=True)
    rows, totals = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group, total in pool.map(run_ratio, [(r, seed) for r in RATIOS]):
            rows.extend(group)
            totals.append(total)
    save_table(out/"blocks.csv", rows)
    save_table(out/"pooled.csv", totals)
    save_table(out/"percentiles.csv", summarize_blocks(rows))
    run = dict(seed=seed, ratios=RATIOS.tolist(), sigma_px=1, trials=SIZE, blocks=BLOCKS,
               attempted=sum(t["attempted"] for t in totals), ok=sum(t["ok"] for t in totals))
    (out/"run.json").write_text(json.dumps(run, indent=2)+"\n")
    print(run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/ratios"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
