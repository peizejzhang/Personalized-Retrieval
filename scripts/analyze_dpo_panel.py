"""Compare retrieval diagnostics with held-out DPO accuracy within each user."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["random", "mean", "maxsim", "emb_user"]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diversity(vectors, owners):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid preference vectors")
    unit = vectors.astype(np.float64) / norms
    n = len(unit)
    total = unit.sum(axis=0)
    mean_cos = (total @ total - np.square(unit).sum()) / (n * (n - 1))
    counts = np.unique(owners, return_counts=True)[1]
    return dict(source_users=len(counts), effective_users=1 / np.square(counts / n).sum(),
                mean_pairwise_cosine=mean_cos)


def compare(rows):
    x = np.array([row["agreement"] for row in rows])
    y = np.array([row["accuracy"] for row in rows])
    rho = float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else None
    signs = [np.sign(x[i]-x[j])*np.sign(y[i]-y[j])
             for i, j in itertools.combinations(range(len(rows)), 2)]
    return dict(spearman=rho, concordant=signs.count(1), discordant=signs.count(-1),
                tied=signs.count(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--users", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--gradients", action="store_true")
    args = parser.parse_args()
    methods = METHODS + (["grad_user", "grad_sample", "two_stage"] if args.gradients else [])
    label = "dpo_pilot" if args.pilot else "dpo_full"
    work = ROOT / "runs" / label
    settings = json.loads((work / "settings.json").read_text())
    data = ROOT / settings["out_dir"]
    vectors = np.load(data / "reps/emb_y_pool.npy")
    owners = np.array([json.loads(line)["user"] for line in (data / "data/pool.jsonl").open()])
    details, correlations = [], []
    for u in args.users:
        rows = []
        for m in ["own"] + methods:
            r = json.loads((work / f"{u}_{m}.json").read_text())
            if r["target_user"] != u or r["method"] != m or not np.isfinite(r["acc_all"]):
                raise ValueError(f"Invalid result for {u} {m}")
            ids = r["pool_indices"]
            if m == "own":
                own, n = r["acc_all"], r["n_all"]
                diag = dict(source_users=None, effective_users=None, mean_pairwise_cosine=None)
            else:
                if len(ids) != settings["K"] or len(set(ids)) != len(ids) or r["n_all"] != n:
                    raise ValueError("Unmatched sample counts")
                diag = diversity(vectors[ids], owners[ids])
            rows.append(dict(user=u, method=m, test_pairs=n, agreement=r["agreement"],
                             accuracy=r["acc_all"], delta_vs_own_pp=100*(r["acc_all"]-own), **diag))
        details.extend(rows)
        correlations.append(dict(user=u, **compare(rows[1:])))
    out = ROOT / "analysis" / label
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "scores.csv", details)
    write_csv(out / "within_user.csv", correlations)
    for m in ["own"] + methods:
        scores = [r["accuracy"] for r in details if r["method"] == m]
        print(m, np.mean(scores))
    print(correlations)


if __name__ == "__main__":
    main()
