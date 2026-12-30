"""Collect the label-agreement runs: one table on screen and results_agreement/curve.csv."""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr.common import load_config, load_json, out_dir  # noqa: E402

LEVELS = [50, 60, 70, 80, 90, 100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    d = out_dir(cfg, "results_agreement")
    acc, rows = {}, []
    for f in sorted(glob.glob(os.path.join(d, "u*_a*.json"))):
        r = load_json(f)
        level = round(100 * r["agreement"])
        acc[r["target_user"], level] = r["acc_all"]
        rows.append(dict(user=r["target_user"], agreement=r["agreement"], accuracy=r["acc_all"],
                         test_pairs=r["n_all"], train_pair_acc=r["train_pair_acc"],
                         train_s=round(r["train_s"], 1), eval_s=round(r["eval_s"], 1)))
    if not rows:
        sys.exit(f"no finished runs in {d}")
    with open(os.path.join(d, "curve.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)

    users = sorted({u for u, _ in acc})
    print("Test accuracy (%) by label agreement")
    print("user   " + "".join(f"{l:>7}%" for l in LEVELS))
    for u in users:
        print(f"{u:<7}" + "".join(f"{100 * acc[u, l]:8.2f}" if (u, l) in acc else "       -" for l in LEVELS))
    full = [u for u in users if all((u, l) in acc for l in LEVELS)]
    if len(full) > 1:
        A = 100 * np.array([[acc[u, l] for l in LEVELS] for u in full])
        print(f"mean   " + "".join(f"{x:8.2f}" for x in A.mean(0)) + f"   ({len(full)} complete users)")
        print("change from the previous level, mean +/- standard error over users:")
        for k in range(1, len(LEVELS)):
            diff = A[:, k] - A[:, k - 1]
            print(f"  {LEVELS[k - 1]}% -> {LEVELS[k]}%: {diff.mean():+.2f} +/- {diff.std(ddof=1) / len(full) ** 0.5:.2f}"
                  f"   (up for {(diff > 0).sum()}/{len(full)} users)")
    print(f"{len(rows)} finished runs -> {os.path.join(d, 'curve.csv')}")


if __name__ == "__main__":
    main()
