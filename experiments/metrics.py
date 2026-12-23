"""Angles are directed (0 to 180 deg). Truth is used only in scoring."""
import numpy as np


def angle(a, b):
    # atan2 remains accurate for the noiseless and nearly parallel cases.
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                                np.sum(a * b, axis=-1)))


def correlation(x, y):
    if min(np.std(x), np.std(y)) <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize(pairs, truth, noiseless=False):
    """pairs has shape (n,2,3) with only jointly successful signed estimates."""
    if len(pairs) < 2:
        raise ValueError("At least two successful pairs required")
    average = pairs.mean(axis=0)
    if np.min(np.linalg.norm(average, axis=1)) <= 1e-12:
        raise ValueError("Undefined direction of mean")
    bias = angle(average, truth)
    sensitivity = np.std(angle(pairs, average), axis=0, ddof=1)
    errors = angle(pairs, truth)
    axis_errors = np.minimum(errors, 180 - errors)
    metrics = {}
    for j, name in enumerate(("v0", "star")):
        metrics.update({
            "bias_" + name: bias[j],
            "sensitivity_" + name: sensitivity[j],
            "mean_error_" + name: errors[:, j].mean(),
            "median_error_" + name: np.median(errors[:, j]),
            "mean_axis_error_" + name: axis_errors[:, j].mean(),
            "over_90_" + name: int(np.sum(errors[:, j] > 90)),
        })
    # Pair before forming the standard error. These are pointwise normal CIs.
    diff = errors[:, 1] - errors[:, 0]
    gap = diff.mean()
    radius = 1.959963984540054 * diff.std(ddof=1) / np.sqrt(len(diff))
    metrics.update(gap=gap, ci_low=gap-radius, ci_high=gap+radius,
                   win_v0=np.mean(diff > 0),
                   tie=np.mean(diff == 0),
                   corr_error=correlation(errors[:, 0], errors[:, 1]))
    for j, name in enumerate("xyz"):
        metrics["corr_" + name] = (correlation(pairs[:, 0, j], pairs[:, 1, j])
                                   if truth[j] == 0 else None)
    if noiseless:
        # Machine roundoff of coincident candidates has no statistical meaning.
        for key in ("ci_low", "ci_high", "win_v0", "tie", "corr_error",
                    "corr_x", "corr_y", "corr_z"):
            metrics[key] = None
    return metrics
