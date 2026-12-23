"""Generate the README figures solely from saved CSV tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, SLATE = "#086980", "#bb491e", "#142e43", "#446073"
METHODS = (("v0", BLUE, "o", r"$v_0$"), ("star", ORANGE, "s", r"$v^*$"))
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": SLATE,
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.edgecolor": "#b2c5cf",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True, "ytick.major.size": 0, "legend.frameon": False,
    "axes.titleweight": "bold", "axes.titlepad": 12, "axes.labelpad": 8,
})


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def col(rows, field):
    return np.array([float(r[field]) for r in rows])


def canvas(title, note):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.85))
    fig.subplots_adjust(left=.075, right=.965, bottom=.16, top=.71, wspace=.28)
    fig.text(.05, .91, title, size=17, weight="bold")
    fig.text(.05, .84, note, color=SLATE, size=10)
    for ax in axes:
        ax.grid(axis="y", color="#e1e9ed")
    return fig, axes


def save(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=180, facecolor="white")
    plt.close(fig)


def fig8(folder):
    main, reps = read(folder, "figure8"), read(folder, "replicates")
    fig, axes = canvas("Translation direction  /  Figure 8 replication",
                       "X translation and X rotation   ·   ratio 5   ·   50 points   ·   "
                       "Lines show the first 200 trials per level. Shading spans the 10th–90th percentiles of 20 runs.")
    x = col(main, "sigma_px")
    for ax, metric, title in zip(axes, ("bias", "sensitivity"),
                                 ("Bias of the mean direction", "Sensitivity about the mean")):
        ax.set_title(title, loc="left")
        for key, color, marker, label in METHODS:
            field = metric + "_" + key
            band = np.array([np.percentile(col([r for r in reps if float(r["sigma_px"]) == s],
                                               field), [10, 90]) for s in x])
            ax.fill_between(x, *band.T, color=color, alpha=.13, linewidth=0)
            ax.plot(x, col(main, field), color=color, marker=marker, ms=4, lw=2, label=label)
        ax.set(xlim=(0, 2.02), ylim=(0, None), xticks=np.arange(0, 2.1, .5),
               ylabel="Angle (deg)", xlabel="Flow noise SD (pixels / frame)")
        ax.legend(loc="upper left", ncol=2, fontsize=12)
    save(fig, folder, "figure8")


def paired(folder):
    pooled = read(folder, "pooled")[1:]
    cases = read(folder, "confirmation")
    fig, (ax, bx) = canvas("Which estimate is closer to the true direction?",
                            "Mean paired difference in angular error, with pointwise 95% intervals.   "
                            "Positive values favor the skew-symmetric estimate.")
    ax.set_title("X translation, X rotation  /  ratio 5", loc="left")
    x = col(pooled, "sigma_px")
    ax.fill_between(x, col(pooled, "ci_low"), col(pooled, "ci_high"), color=BLUE, alpha=.3)
    ax.plot(x, col(pooled, "gap"), color=BLUE, marker="o", ms=3, lw=1.6)
    ax.set(xlim=(0, 2.02), ylim=(0, 26), xticks=np.arange(0, 2.1, .5),
           ylabel=r"Error of $v^*$ minus error of $v_0$ (deg)", xlabel="Flow noise SD (pixels / frame)")
    ax.text(.05, .89, "4,000 pairs per level", transform=ax.transAxes, color=SLATE)
    bx.set_title("Y translation  /  ratio 1  /  0.9 px", loc="left")
    bx.axvline(0, color=SLATE, linewidth=1)
    bx.grid(False)
    bx.grid(axis="x", color="#e1e9ed")
    for i, row in enumerate(cases):
        gap = float(row["gap"])
        color = BLUE if gap > 0 else ORANGE
        bx.barh(i, gap, color=color, height=.45, alpha=.85)
        bx.errorbar(gap, i, xerr=gap-float(row["ci_low"]), color=INK, capsize=4, lw=1)
        bx.text(gap + np.sign(gap)*.8, i, f"{gap:+.2f}°", va="center",
                ha="left" if gap > 0 else "right", color=color, weight="bold")
    bx.set_yticks(range(4), ["Plane   +X", "Plane   −X", "Sphere   +X", "Sphere   −X"])
    bx.set(xlim=(-12, 19.5), ylim=(3.7, -.7), xlabel=r"Error of $v^*$ minus error of $v_0$ (deg)")
    save(fig, folder, "paired")


def scaling(folder):
    data = read(folder, "small_noise")
    fig, axes = canvas("Small-noise behavior  /  X translation, ratio 5",
                       "Both axes use logarithmic scales.   Exponents are fitted to the seven mean errors in each series.")
    for ax, axis, title in zip(axes, "XY", ("Parallel  /  X rotation", "Orthogonal  /  Y rotation")):
        rows = [r for r in data if r["rotation"] == axis]
        x = col(rows, "sigma_px")
        ax.set_title(title, loc="left")
        for key, color, marker, label in METHODS:
            y = col(rows, "mean_error_" + key)
            slope = np.polyfit(np.log(x), np.log(y), 1)[0]
            print(axis, key, f"{slope:.6f}")
            ax.loglog(x, y, marker=marker, color=color, lw=2, ms=5,
                      label=label + f"   exponent {slope:.3f}")
        ax.set(ylim=(.0008, 10), xlabel="Flow noise SD (pixels / frame)",
               ylabel="Mean angular error (deg)")
        ax.tick_params(which="minor", length=0)
        ax.legend(loc="lower right")
    save(fig, folder, "scaling")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    folder = parser.parse_args().out
    fig8(folder)
    paired(folder)
    scaling(folder)
