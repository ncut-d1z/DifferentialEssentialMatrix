"""Run from the repository root with python -m experiments.run."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, ExitStack
import csv
from dataclasses import asdict, dataclass
import gzip
import io
import json
from pathlib import Path
import platform

import numpy as np

from .metrics import angle, summarize
from .model import AXES, Case, N_POINTS, sample, solve

LEVELS = tuple(i / 10 for i in range(21))
TRIALS = 200
BLOCKS = 20
AXIS_TRIALS = 1000
CHECK_TRIALS = 5000
SMALL_SIGMAS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)


@dataclass(frozen=True)
class Job:
    name: str
    case: Case
    sigma: float
    seed: int
    block: int = 0
    count: int = TRIALS


def jobs(seed):
    for sigma in LEVELS:
        for i in range(BLOCKS):
            yield Job("figure8", Case(), sigma, seed, i)
        yield Job("native", Case(projection="sphere"), sigma, seed)
        yield Job("literal", Case(z_ref=1.0), sigma, seed)
    # Match the Fig. 5 axis combinations and noise, adding ratio 5 as a control.
    for ratio in (1.0, 5.0):
        for t in AXES:
            for r in AXES:
                yield Job("axes", Case(translation=t, rotation=r, ratio=ratio),
                          0.9, seed, BLOCKS, AXIS_TRIALS)

    # New streams for checking an observed reversal and the low-noise mechanism.
    for projection in ("perspective", "sphere"):
        for r in ("X", "-X"):
            case = Case(projection=projection, translation="Y", rotation=r, ratio=1.0)
            yield Job("confirmation", case, 0.9, seed, BLOCKS + 1, CHECK_TRIALS)
    for r in ("X", "Y"):
        for sigma in SMALL_SIGMAS:
            yield Job("small_noise", Case(rotation=r), sigma, seed, BLOCKS + 2, AXIS_TRIALS)


def simulate(job):
    # Common random numbers across noise levels and projections. Independent
    # streams between Monte Carlo blocks. No observations depend on success.
    rng = np.random.default_rng(np.random.SeedSequence([job.seed, job.block]))
    pairs = np.full((job.count, 2, 3), np.nan)
    statuses = []
    for i in range(job.count):
        q, u = sample(job.case, rng, job.sigma)
        result = solve(q, u, job.case.projection)
        statuses.append(result.status)
        if result.status == "ok":
            pairs[i] = result.v0, result.star
    return job, pairs, statuses


def row(job, pairs, statuses, block=None):
    counts = Counter(statuses)
    good = pairs[np.asarray(statuses) == "ok"]
    if not np.isfinite(good).all():
        raise ValueError("Nonfinite successful direction")
    if len(good) < 2:
        raise ValueError(f"{job}: too few successful pairs {counts}")
    return dict(case=job.name, **asdict(job.case), sigma_px=job.sigma,
                block=job.block if block is None else block,
                attempted=len(statuses), ok=counts["ok"],
                failures=json.dumps({k: v for k, v in counts.items() if k != "ok"},
                                    sort_keys=True),
                **summarize(good, AXES[job.case.translation], job.sigma == 0))


def raw_rows(job, pairs, statuses):
    errors = angle(pairs, AXES[job.case.translation])
    for i, status in enumerate(statuses):
        values = [*pairs[i].ravel(), *errors[i]]
        yield [job.name, job.case.projection, job.case.translation, job.case.rotation,
               job.case.ratio, job.case.z_ref,
               job.sigma, job.block, i, status,
               *(format(v, ".12g") if np.isfinite(v) else "" for v in values)]


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for data in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in data.items()})


@contextmanager
def trial_writer(path):
    with path.open("wb") as file, \
            gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("case projection translation rotation ratio z_ref sigma_px block trial status "
                        "v0_x v0_y v0_z star_x star_y star_z error_v0 error_star".split())
        yield writer


def run(out, seed, workers, all_trials):
    out.mkdir(exist_ok=True, parents=True)
    tables = {name: [] for name in ("figure8", "replicates", "pooled", "controls", "axes",
                                     "confirmation", "small_noise")}
    raw_name = "all_trials.csv.gz" if all_trials else "figure8_trials.csv.gz"
    total = valid = 0
    with ExitStack() as stack, ProcessPoolExecutor(max_workers=workers) as pool:
        primary_writer = stack.enter_context(trial_writer(out / "figure8_trials.csv.gz"))
        full_writer = stack.enter_context(trial_writer(out / raw_name)) if all_trials else None
        for job, pairs, statuses in pool.map(simulate, jobs(seed)):
            data = row(job, pairs, statuses)
            total += data["attempted"]
            valid += data["ok"]
            primary = job.name == "figure8" and job.block == 0
            if full_writer is not None:
                full_writer.writerows(raw_rows(job, pairs, statuses))
            if primary:
                primary_writer.writerows(raw_rows(job, pairs, statuses))
            if job.name == "figure8":
                if primary:
                    tables["figure8"].append(data)
                    chunks, status_list = [], []
                tables["replicates"].append(data)
                chunks.append(pairs)
                status_list.extend(statuses)
                if job.block == BLOCKS - 1:
                    tables["pooled"].append(row(job, np.concatenate(chunks), status_list, "all"))
                    print(f"{job.sigma:.1f} px: {len(status_list)} primary and repeat trials", flush=True)
            elif job.name in tables:
                tables[job.name].append(data)
            else:
                tables["controls"].append(data)
    for name, records in tables.items():
        save_table(out / (name + ".csv"), records)
    manifest = dict(seed=seed, n_points=N_POINTS, trials_per_level=TRIALS,
                    blocks_including_primary=BLOCKS, sigma_px=LEVELS,
                    axis_trials=AXIS_TRIALS, check_trials=CHECK_TRIALS,
                    small_sigmas=SMALL_SIGMAS, attempted=total, successful=valid,
                    python=platform.python_version(), numpy=np.__version__, raw=raw_name)
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Paired successes: {valid}/{total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--all-trials", action="store_true", help="also save every control and repeat trial")
    run(**vars(parser.parse_args()))
