"""Verify panel accuracies and agreements from saved policy scores and data."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--run-dir", type=Path, help="Directory of downloaded panel scores")
    args = parser.parse_args()
    work = args.run_dir or ROOT / "runs" / ("dpo_pilot" if args.pilot else "dpo_full")
    cfg = json.loads((work / "settings.json").read_text())
    data = ROOT / cfg["out_dir"] / "data"
    w = np.load(data / "user_weights.npy")
    z = np.load(data / "test_z_scores.npy")[:cfg["test_prompt_limit"]]
    train = np.load(data / "train_z_scores.npy")
    with (data / "pool.jsonl").open() as f:
        pool = [json.loads(line) for line in f]
    ref = np.load(work / "reference.npy")
    i, j = np.triu_indices(8, 1)
    # Compute pair margins by scoring responses separately, independently of the retrieval code.
    scores = z @ w[:cfg["n_pool_users"]].T
    margins = scores[:, i] - scores[:, j]
    t = cfg["tie_margin"]
    pos = (margins > t).sum(-1)
    neg = (margins < -t).sum(-1)
    keep = (pos + neg > 0) & (np.minimum(pos, neg) >= cfg["contested_min_minority"]*(pos+neg))
    files = sorted(work.glob("[0-9]*_*.json"))
    if not files:
        raise ValueError("No complete results")
    for path in files:
        row = json.loads(path.read_text())
        user = row["target_user"]
        policy = np.load(path.with_suffix(".npy"))
        reward = cfg["beta"] * (policy - ref)
        if not np.isfinite(reward).all():
            raise ValueError(path)
        truth = z @ w[user]
        labels = truth[:, i] - truth[:, j]
        mask = keep & (np.abs(labels) >= t)
        prediction = reward[:, i] - reward[:, j]
        correct = (1 + np.sign(labels) * np.sign(prediction)) / 2
        np.testing.assert_equal(int(mask.sum()), row["n_all"])
        np.testing.assert_allclose(correct[mask].mean(), row["acc_all"], atol=1e-12, rtol=0)
        if row["pool_indices"]:
            chosen = [pool[idx] for idx in row["pool_indices"]]
            agree = [(train[r["prompt_row"], r["chosen_idx"]] -
                      train[r["prompt_row"], r["rejected_idx"]]) @ w[user] > 0 for r in chosen]
            np.testing.assert_allclose(np.mean(agree), row["agreement"])
    print("Verified results:", len(files))


if __name__ == "__main__":
    main()
