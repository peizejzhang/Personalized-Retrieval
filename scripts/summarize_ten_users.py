"""Paired bootstrap for the verified ten-user DPO panel."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "analysis"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gradients", action="store_true")
    args = parser.parse_args()
    folder = ROOT / ("gradient_100_109_seed0" if args.gradients else "dpo_100_109_seed0")
    methods = {"own", "random", "mean", "maxsim", "emb_user"}
    pairs = [("emb_user", "maxsim")]
    if args.gradients:
        methods.update(["grad_user", "grad_sample", "two_stage"])
        pairs += [("grad_user", "emb_user"), ("grad_sample", "mean"),
                  ("grad_sample", "maxsim"), ("grad_user", "two_stage")]
    rows = pd.read_csv(folder / "scores.csv")
    acc = rows.pivot(index="user", columns="method", values="accuracy")
    if (list(acc.index) != list(range(100, 110)) or not np.isfinite(acc).all().all()
            or set(acc.columns) != methods):
        raise ValueError("Incomplete panel")
    draws = np.random.default_rng(0).integers(0, len(acc), (10000, len(acc)))
    report = []
    for m, b in [(m, "own") for m in acc if m != "own"] + pairs:
        gap = 100 * (acc[m] - acc[b]).to_numpy()
        lo, hi = np.percentile(gap[draws].mean(1), [2.5, 97.5])
        report.append(dict(method=m, baseline=b, wins=sum(gap > 0), ties=sum(gap == 0),
                           gap_pp=gap.mean(), lower_95_pp=lo, upper_95_pp=hi))
    pd.DataFrame(report).to_csv(folder / "paired.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
