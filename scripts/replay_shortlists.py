"""Validate lazy candidate selection with archived full gradients and original row IDs."""
import csv
from pathlib import Path
import sys

import numpy as np

from gradient_cost import compare, plan
from plr.common import load_json, load_jsonl


def main(work, output):
    cfg = load_json(work / "configs/contested.json")
    base = work / cfg["out_dir"]
    reps, data = base / "reps", base / "data"
    stats = load_json(data / "stats.json")
    users = stats["target_users"]
    sizes = [stats["n_own_per_target"][str(u)] for u in users]
    pool = load_jsonl(data / "pool.jsonl")
    groups = plan(pool, np.load(reps / "emb_y_pool.npy"), np.load(reps / "emb_y_panel.npy"),
                  sizes, cfg["two_stage_users"])
    gradients = np.concatenate([np.load(reps / f"gradient_{i}.npy") for i in range(4)])
    queries = np.split(np.load(reps / "gradient_queries.npy"), np.cumsum(sizes)[:-1])
    rows = []
    cache = {}
    for u, q, (ids, new) in zip(users, queries, groups):
        cache.update(zip(new, gradients[new]))
        x = np.stack([cache[i] for i in ids])
        for name, ix, mat in [("two_stage", ids, x), ("grad_sample", np.arange(len(pool)), gradients)]:
            saved = load_json(work / f"runs/dpo_full/{u}_{name}.json")
            match = compare(ix, mat, q, cfg["K"], saved["pool_indices"])
            rows.append(dict(user=u, method=name, candidates=len(ix), **match))
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print([r for r in rows if not r["same_order"]])
    print("Exact ordered matches:", sum(r["same_order"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
