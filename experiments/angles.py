"""Sweep translation/rotation separation with common Figure 8 draws."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from .batch import paired
from .metrics import summarize
from .model import CENTER, HALF, NEAR, FAR, FOCAL_PX, RATE, N_POINTS, AXES
from .run import LEVELS, TRIALS, BLOCKS, save_table

ANGLES = tuple(range(5, 181, 5))
PROFILES = ("matched", "mirror", "unit_rates", "unit_omega")


def vectors(deg, profile):
    """Unit angular velocity per second, unit translation direction, speed, dt."""
    theta = np.deg2rad(deg)
    sense = -1 if profile == "mirror" else 1
    omega = np.array([np.cos(theta), sense*np.sin(theta), 0.])
    omega[np.abs(omega) < 1e-15] = 0.
    speed = 1. if profile == "unit_rates" else 5*CENTER
    dt = 1. if profile in ("unit_rates", "unit_omega") else RATE
    return omega, AXES["X"], speed, dt


def clouds(seed, block):
    rng = np.random.default_rng(np.random.SeedSequence([seed, block]))
    q = np.ones((TRIALS, N_POINTS, 3))
    z = np.empty((TRIALS, N_POINTS, 1))
    noise = np.zeros_like(q)
    for i in range(TRIALS):
        q[i, :, :2] = rng.uniform(-HALF, HALF, (N_POINTS, 2))
        z[i, :, 0] = rng.uniform(NEAR, FAR, N_POINTS)
        noise[i, :, :2] = rng.standard_normal((N_POINTS, 2))/FOCAL_PX
    return q, z, noise


def flow(q, z, deg, profile):
    w, v, speed, dt = vectors(deg, profile)
    t = np.cross(w*dt, q) + v*(speed*dt)/z
    return t - q*t[..., 2:3]


def record(profile, deg, sigma, block, pairs, status):
    good = status == "ok"
    return dict(profile=profile, angle_deg=deg, sigma_px=sigma, block=block,
                attempted=len(status), ok=int(good.sum()),
                failures=json.dumps(Counter(status[~good]), sort_keys=True),
                **summarize(pairs[good], AXES["X"], sigma == 0))


def group(args):
    seed, profile, deg = args
    count = BLOCKS if profile == "matched" else 1
    q, z, noise = [np.concatenate(xs) for xs in zip(*(clouds(seed, b) for b in range(count)))]
    clean = flow(q, z, deg, profile)
    rows, pooled = [], []
    for sigma in LEVELS:
        pairs, status, _ = paired(q, clean+sigma*noise)
        pooled.append(record(profile, deg, sigma, "all", pairs, status))
        for b in range(count):
            sl = slice(b*TRIALS,(b+1)*TRIALS)
            rows.append(record(profile, deg, sigma, b, pairs[sl], status[sl]))
    return rows, pooled


def run(out, seed, workers):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, p, a) for p in PROFILES for a in ANGLES]
    reps, totals = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (blocks, combined) in enumerate(pool.map(group, jobs), 1):
            reps.extend(blocks)
            totals.extend(combined)
            if i % 12 == 0:
                print(i, "of", len(jobs), flush=True)
    save_table(out/"blocks.csv", reps)
    save_table(out/"summary.csv", totals)
    save_table(out/"first.csv", [r for r in reps if r["block"] == 0 and r["profile"] == "matched"])
    info = dict(seed=seed, angles=ANGLES, noise=LEVELS, points=N_POINTS, trials=TRIALS,
                blocks={p: BLOCKS if p == "matched" else 1 for p in PROFILES},
                attempted=sum(r["attempted"] for r in totals), ok=sum(r["ok"] for r in totals))
    (out/"run.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(info["ok"], "/", info["attempted"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/angles"))
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
