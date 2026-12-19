"""Recompute reference metrics from archived rewards and regenerated user labels."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from plr.evaluate import accuracy, eval_pair_mask, pair_labels


def main():
    cfg = json.loads((root / "configs/contested.json").read_text())
    data = root / cfg["out_dir"] / "data"
    archive = root / "results"
    stats = json.loads((data / "stats.json").read_text())
    if stats != json.loads((archive / "stats.json").read_text()):
        raise ValueError("Data statistics differ from the reference run")
    def prompt_rows(filename):
        with (data / filename).open() as f:
            return [json.loads(line)["prompt_row"] for line in f]

    pool = prompt_rows("pool.jsonl")
    seen = set(pool)
    if len(seen) != stats["n_pool_records"]:
        raise ValueError("Unexpected pool size or duplicate prompt")
    for user in stats["target_users"]:
        own = prompt_rows(f"own_user{user}.jsonl")
        if len(set(own)) != stats["n_own_per_target"][str(user)] or seen.intersection(own) or len(own) != len(set(own)):
            raise ValueError(f"Unexpected size or prompt overlap for user {user}")
        seen.update(own)
    w = np.load(data / "user_weights.npy")
    z = np.load(data / "test_z_scores.npy")
    u, n = stats["target_user"], stats["n_pool_users"]
    mask = eval_pair_mask(cfg, z, w, u, n)
    with (archive / "summary.csv").open() as f:
        rows = {row["method"]: row for row in csv.DictReader(f)}
    target = np.sign(pair_labels(z, w[u]))
    wins = {}
    for method in cfg["methods"]:
        reward = (np.zeros(z.shape[:2]) if method == "base"
                  else np.load(archive / f"{method}_test_reward.npy"))
        if reward.shape != z.shape[:2] or not np.isfinite(reward).all():
            raise ValueError(f"Invalid rewards for {method}")
        metrics = accuracy(reward, z, w[u], w[:n].mean(0), cfg["tie_margin"], mask)
        for key in ("acc_all", "acc_non_tie", "acc_disagree", "acc_agree"):
            np.testing.assert_allclose(metrics[key], float(rows[method][key]), atol=1e-12, rtol=0)
        pred = np.sign(pair_labels(reward[..., None], np.ones(1)))
        wins[method] = (np.where(pred == 0, 0.5, pred == target) * mask).sum(axis=1)
        np.testing.assert_allclose(wins[method].sum() / mask.sum(), metrics["acc_all"])
        print(method, metrics["n_all"], metrics["acc_all"])

    # Resample whole prompts jointly across methods to retain within-prompt dependence.
    counts = mask.sum(axis=1)
    baselines = ["own", "random", "grad_sample", "grad_user", "emb_user", "emb_sample"]
    gaps = np.stack([wins["two_stage"] - wins[m] for m in baselines], axis=1)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(100):
        ids = rng.integers(len(counts), size=(100, len(counts)))
        draws.append(100 * gaps[ids].sum(axis=1) / counts[ids].sum(axis=1, keepdims=True))
    bounds = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    report = root / "analysis"
    report.mkdir(exist_ok=True)
    with (report / "user100_prompt_bootstrap.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["baseline", "two_stage_minus_baseline_pp", "lower_95_pp", "upper_95_pp"])
        for method, gap, (low, high) in zip(baselines, 100 * gaps.sum(axis=0) / counts.sum(), bounds.T):
            writer.writerow([method, f"{gap:.4f}", f"{low:.4f}", f"{high:.4f}"])


if __name__ == "__main__":
    main()
