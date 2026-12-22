"""Summarize diagnostic selection, GPU time and paired held-out scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    archive = ROOT / "analysis/gradient_100_109_seed0"
    seconds = sum(read(archive / f"gradient_{i}.json")["grad_s"] for i in range(4))
    with (archive / "scores.csv").open() as f:
        baseline = {(int(r["user"]), r["method"]): float(r["accuracy"]) for r in csv.DictReader(f)}
    report = args.folder / "pool.json"
    if not report.exists():
        report = args.folder / "first.json"
    result = read(report)
    for key in ["replay", "paired"]:
        cs = result["probe"][key]
        print(key, "min", min(cs), "median", np.median(cs))
    rows = result["rows"]
    for method in ["two_stage", "grad_sample"]:
        group = [r for r in rows if r["method"] == method]
        if not group:
            continue
        total = sum(r["seconds"] for r in rows if method == "grad_sample" or r["method"] == method)
        print(method, len(group), "GPU seconds", total, "reduction", 1 - total/seconds)
        for r in group:
            user = r["user"]
            old = baseline[user, method]
            metrics = args.folder / f"{user}_{method}.json"
            if r["same_order"]:
                value, status = old, "identical input"
            elif metrics.exists():
                value, status = read(metrics)["acc_all"], "diagnostic rerun"
            else:
                value, status = None, "not evaluated"
            print(user, "overlap", r["overlap"], "changed positions", r["changed_positions"],
                  "old", old, "new", value, status)


if __name__ == "__main__":
    main()
