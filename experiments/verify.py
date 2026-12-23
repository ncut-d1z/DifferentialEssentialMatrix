"""Audit saved trial counts and reconstruct the primary metrics from the CSV."""
import argparse
from collections import Counter
from itertools import groupby
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row):
    return (row["case"], row["projection"], row["translation"], row["rotation"],
            float(row["ratio"]), float(row["z_ref"]), float(row["sigma_px"]), int(row["block"]))


def check_group(row, trials):
    ids = [int(r["trial"]) for r in trials]
    if ids != list(range(int(row["attempted"]))):
        raise ValueError("Missing or repeated trial")
    ok = [r for r in trials if r["status"] == "ok"]
    if len(ok) != int(row["ok"]):
        raise ValueError("Invalid pair count")
    failures = Counter(r["status"] for r in trials if r["status"] != "ok")
    if failures != json.loads(row["failures"]):
        raise ValueError("Wrong rejection counts")
    axis = "XYZ".index(row["translation"])

    def error(v):
        x, y, z = np.moveaxis(np.roll(v, -axis, axis=-1), -1, 0)
        return np.degrees(np.arctan2(np.hypot(y, z), x))

    diffs = []
    for method in ("v0", "star"):
        points = np.array([[float(r[method+"_"+d]) for d in "xyz"] for r in ok])
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1, atol=2e-12, rtol=0)
        center = points.mean(axis=0)
        center /= np.linalg.norm(center)
        # Independent scoring via atan2(yz,x) and unit-chord distance.
        angles = error(points)
        dist = np.linalg.norm(points-center, axis=1)
        spread = np.degrees(2*np.arcsin(np.minimum(1, dist/2))).std(ddof=1)
        np.testing.assert_allclose(angles, [float(r["error_"+method]) for r in ok], atol=1e-8)
        for name, value in [("bias", error(center)), ("sensitivity", spread),
                            ("mean_error", angles.mean())]:
            np.testing.assert_allclose(value, float(row[name+"_"+method]), atol=1e-8)
        diffs.append(angles)
    delta = diffs[1] - diffs[0]
    np.testing.assert_allclose(delta.mean(), float(row["gap"]), atol=1e-8)
    if row["ci_low"]:
        half = 1.959963984540054 * np.std(delta, ddof=1)/np.sqrt(len(ok))
        np.testing.assert_allclose([delta.mean()-half, delta.mean()+half],
                                   [float(row["ci_low"]), float(row["ci_high"])], atol=1e-8)
        np.testing.assert_allclose(np.mean(delta > 0), float(row["win_v0"]), atol=1e-8)
        np.testing.assert_allclose(np.corrcoef(diffs)[0, 1], float(row["corr_error"]), atol=1e-8)


def verify(folder):
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    main = read(folder, "figure8")
    reps = read(folder, "replicates")
    if main != [r for r in reps if r["block"] == "0"]:
        raise ValueError("Block zero mismatch")
    if [float(r["sigma_px"]) for r in main] != run["sigma_px"]:
        raise ValueError("Wrong noise grid")
    counts = Counter()
    rows = (reps + read(folder, "controls") + read(folder, "axes")
            + read(folder, "confirmation") + read(folder, "small_noise"))
    for r in rows:
        failures = json.loads(r["failures"])
        if int(r["attempted"]) != int(r["ok"]) + sum(failures.values()):
            raise ValueError(f"Unaccounted trials {r}")
        counts.update(failures)
        counts["ok"] += int(r["ok"])
    if sum(counts.values()) != run["attempted"] or counts["ok"] != run["successful"]:
        raise ValueError("Manifest totals mismatch")
    source = rows if run["raw"] == "all_trials.csv.gz" else main
    expected = {key(r): r for r in source}
    if len(expected) != len(source):
        raise ValueError("Duplicate group")
    verified = 0
    with gzip.open(folder / run["raw"], "rt", encoding="utf-8") as f:
        for index, records in groupby(csv.DictReader(f), key=key):
            trials = list(records)
            check_group(expected.pop(index), trials)
            verified += len(trials)
    if expected:
        raise ValueError("Missing groups in raw CSV")
    pooled = read(folder, "pooled")
    for row in pooled:
        group = [r for r in reps if row["sigma_px"] == r["sigma_px"]]
        if len(group) != run["blocks_including_primary"]:
            raise ValueError("Missing repeat")
        weights = [int(r["ok"]) for r in group]
        if sum(weights) != int(row["ok"]):
            raise ValueError("Pooled count mismatch")
        for field in ("mean_error_v0", "mean_error_star", "gap"):
            mean = np.average([float(r[field]) for r in group], weights=weights)
            np.testing.assert_allclose(mean, float(row[field]), atol=1e-8)
    print(f"Verified {verified} trial rows and run totals: {dict(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    verify(parser.parse_args().out)
