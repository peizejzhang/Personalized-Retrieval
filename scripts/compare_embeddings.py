"""Compare equal-budget retrieval rules using training labels only."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plr import retrieve
from plr.common import emb_name, load_json, load_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/contested.json")
    parser.add_argument("--variant", choices=["y", "xy"], default="y")
    args = parser.parse_args()
    cfg = load_json(args.config)
    cfg.update(emb_variant=args.variant, encoder_batch=16)
    work = ROOT / cfg["out_dir"]
    data, reps = work / "data", work / "reps"
    name = emb_name(cfg)
    pool = load_jsonl(data / "pool.jsonl")
    users = np.array([r["user"] for r in pool])
    targets = load_json(data / "stats.json")["target_users"]
    k, seed = cfg["K"], cfg["seed"]
    vectors = np.load(reps / f"{name}_pool.npy")
    if len(vectors) != len(pool) or not np.isfinite(vectors).all():
        raise ValueError("Invalid pool embeddings")
    queries = {u: load_jsonl(data / f"own_user{u}.jsonl") for u in targets}
    cache = reps / f"{name}_panel.npy"
    if not cache.exists():
        from plr.represent import embed_records
        q = embed_records(cfg, [r for rows in queries.values() for r in rows], {})
        np.save(cache, q)
    q = np.load(cache)
    sizes = [len(rows) for rows in queries.values()]
    if not min(sizes) or q.shape != (sum(sizes), vectors.shape[1]) or not np.isfinite(q).all():
        raise ValueError("Invalid query embeddings")
    random = np.random.default_rng(seed + 2).choice(len(pool), k, replace=False)
    z = np.load(data / "train_z_scores.npy")
    weights = np.load(data / "user_weights.npy")
    diffs = np.stack([z[r["prompt_row"], r["chosen_idx"]] -
                      z[r["prompt_row"], r["rejected_idx"]] for r in pool])
    rows = []
    for u, query in zip(targets, np.split(q, np.cumsum(sizes)[:-1])):
        selections = {
            "random": random,
            "emb_user": retrieve.user_level(vectors, users, query, k, np.random.default_rng(seed + 3))[0],
            "mean": retrieve.sample_level_mean(vectors, query, k)[0],
            "maxsim": retrieve.sample_level(vectors, query, k)[0],
        }
        # Synthetic target weights are used for diagnostics only after selection.
        agrees = diffs @ weights[u] > 0
        row = {"target_user": u, "pool_expected": float(agrees.mean())}
        for rule, ids in selections.items():
            if len(ids) != k or len(set(ids)) != k:
                raise ValueError(f"Unmatched retrieval budget for {rule}")
            row[rule] = float(agrees[ids].mean())
        rows.append(row)
    folder = ROOT / "analysis" if args.config.resolve() == ROOT / "configs/contested.json" else work
    with (folder / f"agreement_{args.variant}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for rule in selections:
        print(rule, np.mean([r[rule] for r in rows]))


if __name__ == "__main__":
    main()
