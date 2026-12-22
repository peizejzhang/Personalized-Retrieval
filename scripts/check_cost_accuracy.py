"""Verify diagnostic accuracy and bootstrap differences over paired test prompts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path, help="Write verified paired scores")
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs/gradient-374078")
    args = parser.parse_args()
    cfg = json.loads((args.baseline / "settings.json").read_text())
    data = ROOT / cfg["out_dir"] / "data"
    w = np.load(data / "user_weights.npy")
    z = np.load(data / "test_z_scores.npy")
    ref = np.load(args.baseline / "reference.npy")
    i, j = np.triu_indices(8, 1)
    delta = z[:, i] - z[:, j]
    votes = delta @ w[:cfg["n_pool_users"]].T
    threshold = cfg["tie_margin"]
    pos, neg = (votes > threshold).sum(-1), (votes < -threshold).sum(-1)
    valid = np.minimum(pos, neg) / np.maximum(1, pos + neg) >= cfg["contested_min_minority"]
    files = sorted(args.folder.glob("[0-9]*_*.json"))
    if not files:
        raise ValueError("No completed diagnostic runs")
    rows = []
    for path in files:
        old_path = args.baseline / path.name
        old, new = [json.loads(p.read_text()) for p in (old_path, path)]
        user = old["target_user"]
        assert new["target_user"] == user and old["method"] == new["method"]
        y = z @ w[user]
        diff = y[:, i] - y[:, j]
        mask = valid & (np.abs(diff) >= threshold)
        counts = mask.sum(axis=1)
        wins = []
        for p, row in [(old_path, old), (path, new)]:
            scores = cfg["beta"] * (np.load(p.with_suffix(".npy")) - ref)
            assert np.isfinite(scores).all() and mask.sum() == row["n_all"]
            assert len(set(row["pool_indices"])) == cfg["K"]
            pred = scores[:, i] - scores[:, j]
            wins.append((((1 + np.sign(diff)*np.sign(pred))/2)*mask).sum(axis=1))
            np.testing.assert_allclose(wins[-1].sum()/counts.sum(), row["acc_all"], atol=1e-12, rtol=0)
        rng = np.random.default_rng(0)
        gap = wins[1] - wins[0]
        estimates = []
        for _ in range(100):
            ix = rng.integers(len(z), size=(100, len(z)))
            estimates.extend(100*gap[ix].sum(1)/counts[ix].sum(1))
        overlap = len(set(old["pool_indices"]) & set(new["pool_indices"]))
        lo, hi = np.percentile(estimates, [2.5, 97.5])
        rows.append(dict(user=user, method=old["method"], overlap=overlap,
                         pairs=counts.sum(), baseline=old["acc_all"], optimized=new["acc_all"],
                         delta_pp=100*gap.sum()/counts.sum(), prompt_ci_low_pp=lo,
                         prompt_ci_high_pp=hi))
        print(path.stem, "overlap", overlap, "pairs", counts.sum(), "old", old["acc_all"],
              "new", new["acc_all"], "delta_pp", 100*gap.sum()/counts.sum(),
              "CI", (float(lo), float(hi)))
    for method in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == method]
        delta_pp = [r["delta_pp"] for r in group]
        boot = np.random.default_rng(0).choice(delta_pp, (10000, len(group))).mean(1)
        print(method, "users", len(group), "mean delta (pp)", np.mean(delta_pp),
              "paired user bootstrap 95% CI", np.percentile(boot, [2.5, 97.5]))
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
