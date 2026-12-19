"""Paired bootstrap intervals for mean differences across synthetic users."""
import csv
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parents[1] / "analysis"


def main():
    with (folder / "agreement_y.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["target_user"]) for r in rows] != list(range(100, 110)):
        raise ValueError("Expected one row for each reserved user")
    scores = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "target_user"}
    draws = np.random.default_rng(0).integers(len(rows), size=(10000, len(rows)))
    with (folder / "agreement_y_paired.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "baseline", "wins", "ties", "gap_pp", "lower_95_pp", "upper_95_pp"])
        for method, baseline in [("mean", "random"), ("maxsim", "random"), ("emb_user", "random"),
                                 ("mean", "maxsim"), ("mean", "emb_user"), ("mean", "pool_expected"),
                                 ("maxsim", "pool_expected"), ("emb_user", "pool_expected")]:
            gap = 100 * (scores[method] - scores[baseline])
            low, high = np.percentile(gap[draws].mean(axis=1), [2.5, 97.5])
            writer.writerow([method, baseline, sum(gap > 0), sum(gap == 0),
                             f"{gap.mean():.2f}", f"{low:.2f}", f"{high:.2f}"])


if __name__ == "__main__":
    main()
