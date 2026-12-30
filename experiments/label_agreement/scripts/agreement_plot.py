"""Plot label agreement vs test accuracy from curve.csv (needs matplotlib and pandas; run anywhere).

The band is the 95% interval of the mean over users (percentile bootstrap, 10,000 resamples of
users). --methods takes a CSV with columns user,method,agreement,accuracy (Siyi's
analysis/gradient_100_109_seed0/scores.csv) and adds each retrieval method at its own mean
label agreement and mean test accuracy, for the users in the curve."""
import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EMB, GRAD, TWO, GREY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#333333"
# method -> name, colour, marker, label offset in points, horizontal alignment
METHODS = dict(
    random=("Random", GREY, "X", (6, -3), "left"),
    emb_user=("Emb-User", EMB, "o", (-5, 1), "right"),
    maxsim=("Emb-MaxSim", EMB, "o", (-3, 8), "center"),
    mean=("Emb-Sample", EMB, "o", (4, -8), "left"),
    grad_sample=("Grad-Sample", GRAD, "s", (6, -6), "left"),
    two_stage=("Two-Stage", TWO, "^", (9, -5), "left"),
    grad_user=("Grad-User", GRAD, "s", (6, 0), "left"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("curve")
    ap.add_argument("out", help="output file, e.g. curve.pdf or curve.png")
    ap.add_argument("--methods")
    a = ap.parse_args()
    d = pd.read_csv(a.curve)
    t = 100 * d.assign(level=(100 * d.agreement).round().astype(int)).pivot(
        index="user", columns="level", values="accuracy").dropna()
    if len(t) < 2:
        raise SystemExit("need at least two users with all levels")
    x, y = t.columns.to_numpy(), t.to_numpy()
    boot = y[np.random.default_rng(0).integers(0, len(y), (10000, len(y)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    mean = y.mean(0)

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                         "axes.linewidth": 0.6, "xtick.color": "#444444", "ytick.color": "#444444",
                         "pdf.fonttype": 42, "legend.frameon": False})
    fig, ax = plt.subplots(figsize=(3.35, 2.5))
    ax.fill_between(x, lo, hi, color="#e6e6e6", lw=0, zorder=1, label="95% interval over users")
    ax.plot(x, mean, color=INK, lw=1.5, marker="o", ms=3.5, zorder=2,
            label=f"Same 500 pairs, controlled labels ({len(t)} users)")
    if a.methods:
        m = pd.read_csv(a.methods)
        m = m[m.user.isin(t.index)].groupby("method")[["agreement", "accuracy"]].mean() * 100
        for key, (name, color, marker, off, ha) in METHODS.items():
            p = m.loc[key]
            ax.scatter(p.agreement, p.accuracy, s=24, color=color, marker=marker, edgecolor="white", lw=0.5, zorder=4)
            ax.annotate(name, (p.agreement, p.accuracy), xytext=off, textcoords="offset points", ha=ha,
                        va="center", fontsize=6.3, color=color, zorder=5)
    ax.set_xlabel("Label agreement of the 500 borrowed pairs (%)")
    ax.set_ylabel("Mean test accuracy (%)")
    ax.set_xticks(x)
    ax.grid(axis="y", color="#eeeeee", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=6.5, borderpad=0.1)
    ax.set_ylim(top=max(hi) + 3.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(a.out, dpi=300)


if __name__ == "__main__":
    main()
