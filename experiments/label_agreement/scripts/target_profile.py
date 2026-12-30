"""How 'unusual' is each reserved target user? (CPU, no training)

test_disagree : fraction of the 28 x 1000 test pairs where the target's preference is the
                opposite of the population-mean user's (mean weights of the pool users).
pool_label_agree : fraction of D_pool labels the target would agree with.
n_close_users : pool users whose weight vector has cosine > 0.8 with the target.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr.common import RM_NAMES, load_config, load_json, load_jsonl, out_dir  # noqa: E402
from plr.evaluate import pair_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    cfg = load_config(ap.parse_args().config, ap.parse_args().overrides)
    dd = out_dir(cfg, "data")
    stats = load_json(os.path.join(dd, "stats.json"))
    W = np.load(os.path.join(dd, "user_weights.npy"))
    z = np.load(os.path.join(dd, "test_z_scores.npy"))
    ztr = np.load(os.path.join(dd, "train_z_scores.npy"))
    pool = load_jsonl(os.path.join(dd, "pool.jsonl"))
    npu = stats["n_pool_users"]
    pop = pair_labels(z, W[:npu].mean(0))
    dz = np.array([ztr[r["prompt_row"], r["chosen_idx"]] - ztr[r["prompt_row"], r["rejected_idx"]] for r in pool])
    print("| index | user | test_disagree | pool_label_agree | n_close_users | main RMs |\n|---|---|---|---|---|---|")
    for k, u in enumerate(stats["target_users"]):
        w = W[u]
        dis = float((np.sign(pair_labels(z, w)) != np.sign(pop)).mean())
        cos = W[:npu] @ w / (np.linalg.norm(W[:npu], axis=1) * np.linalg.norm(w))
        top = ", ".join(f"{RM_NAMES[i]} {w[i]:.2f}" for i in np.argsort(-w)[:2])
        print(f"| {k} | {u} | {dis:.3f} | {float((dz @ w > 0).mean()):.3f} | {int((cos > 0.8).sum())} | {top} |")


if __name__ == "__main__":
    main()
