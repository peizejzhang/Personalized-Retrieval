"""Replay shortlist budgets with archived IDs, optionally using full gradients."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plr import retrieve
from plr.common import load_json, load_jsonl

BUDGETS = (10, 20, 40, 60, 80, 100)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(work, baseline, output):
    cfg = load_json(ROOT / "configs/contested.json")
    base = work / cfg["out_dir"]
    data, reps = base / "data", base / "reps"
    pool = load_jsonl(data / "pool.jsonl")
    owners = np.array([r["user"] for r in pool])
    users = load_json(data / "stats.json")["target_users"]
    sizes = [len(load_jsonl(data / f"own_user{u}.jsonl")) for u in users]
    k = cfg["K"]
    if len(np.unique(owners)) != 100 or k != 500 or cfg["two_stage_users"] != 20:
        raise ValueError("Expected the contested 100-user panel")
    emb = np.load(reps / "emb_y_pool.npy")
    queries = np.split(np.load(reps / "emb_y_panel.npy"), np.cumsum(sizes)[:-1])
    weights = np.load(data / "user_weights.npy")
    z = np.load(data / "train_z_scores.npy")
    diffs = np.stack([z[r["prompt_row"], r["chosen_idx"]] -
                      z[r["prompt_row"], r["rejected_idx"]] for r in pool])
    full = (reps / "gradient_queries.npy").exists()
    if full:
        grad = np.concatenate([np.load(reps / f"gradient_{i}.npy") for i in range(4)])
        gq = np.load(reps / "gradient_queries.npy")
        if (grad.shape != (len(pool), cfg["proj_dim"]) or gq.shape != (sum(sizes), cfg["proj_dim"])
                or not np.isfinite(grad).all() or not np.isfinite(gq).all()):
            raise ValueError("Invalid gradient cache")
        gqueries = np.split(gq, np.cumsum(sizes)[:-1])
    rows, summary = [], []
    for n in BUDGETS:
        seen = set()
        group = []
        for j, (u, q) in enumerate(zip(users, queries)):
            _, cand = retrieve.shortlist(emb, q, owners, n)
            seen.update(cand)
            ref = np.array(load_json(baseline / f"{u}_grad_sample.json")["pool_indices"])
            # For a fixed ranking, every surviving global top-k item stays in the local top-k.
            keep = ref[np.isin(ref, cand)]
            if len(ref) != k or len(set(ref)) != k or len(cand) < k:
                raise ValueError((u, n))
            path = work / f"runs/shortlist_{n}/{u}_two_stage.json"
            if n in (20, 100):
                method = "two_stage" if n == 20 else "grad_sample"
                path = baseline / f"{u}_{method}.json"
            saved = load_json(path) if path.exists() else None
            ids = np.array(saved["pool_indices"]) if saved else None
            if full:
                replay = retrieve.sample_level_mean(grad, gqueries[j], k, cand)[0]
                if saved and not np.array_equal(ids, replay):
                    raise ValueError(f"Training order mismatch {path}")
                ids = replay
            agreement = accuracy = None
            if ids is not None:
                if (len(ids) != k or len(set(ids)) != k or not np.isin(ids, cand).all()
                        or set(ids).intersection(ref) != set(keep)):
                    raise ValueError(f"Inconsistent selection {u}, {n}")
                agreement = float((diffs[ids] @ weights[u] > 0).mean())
                if saved:
                    if saved["target_user"] != u or not np.isclose(saved["agreement"], agreement):
                        raise ValueError(path)
                    accuracy = saved["acc_all"]
            group.append(dict(user=u, shortlist=n, candidates=len(cand), hits=len(keep),
                              recall=len(keep)/k, agreement=agreement, accuracy=accuracy))
        rows.extend(group)
        entry = dict(shortlist=n, random_expected_recall=n/100, unique_rows=len(seen),
                     cache_saving=round(1-len(seen)/len(pool), 6))
        for field in ("candidates", "recall", "agreement", "accuracy"):
            vals = [r[field] for r in group]
            entry[field] = round(float(np.mean(vals)), 8) if None not in vals else None
        summary.append(entry)
    output.mkdir(exist_ok=True, parents=True)
    write(output / "per_user.csv", rows)
    write(output / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs/gradient-374078")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/shortlist")
    args = parser.parse_args()
    run(args.work, args.baseline, args.output)
