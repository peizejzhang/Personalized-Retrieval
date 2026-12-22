"""Paired diagnostic only. Never replace the original DPO gradient cache."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plr.common import load_json, load_jsonl, set_seed
from plr.retrieve import shortlist, sample_level_mean


def cosine(a, b):
    a, b = a.astype(float), b.astype(float)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid vector in paired comparison")
    return (a * b).sum(1) / norms


def plan(pool, emb, queries, sizes, n):
    owners = np.array([r["user"] for r in pool])
    seen = np.zeros(len(pool), dtype=bool)
    if len(queries) != sum(sizes) or len(pool) != len(emb):
        raise ValueError("Embedding count mismatch")
    for q in np.split(queries, np.cumsum(sizes)[:-1]):
        _, ids = shortlist(emb, q, owners, n)
        missing = ids[~seen[ids]]
        seen[ids] = True
        yield ids, missing


def compare(ids, matrix, query, k, expected):
    selected = ids[sample_level_mean(matrix, query, k)[0]]
    if len(set(selected)) != k or len(set(expected)) != k:
        raise ValueError("Invalid selection")
    return dict(overlap=len(set(selected).intersection(expected)),
                same_order=bool(np.array_equal(selected, expected)),
                changed_positions=int((selected != expected).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["plan", "probe", "first", "all", "pool"], default="plan")
    parser.add_argument("--work", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_json(ROOT / "configs/contested.json")
    base = args.work / cfg["out_dir"]
    data, reps = base / "data", base / "reps"
    stats = load_json(data / "stats.json")
    users = stats["target_users"]
    sizes = [stats["n_own_per_target"][str(u)] for u in users]
    pool = load_jsonl(data / "pool.jsonl")
    groups = list(plan(pool, np.load(reps / "emb_y_pool.npy"), np.load(reps / "emb_y_panel.npy"),
                       sizes, cfg["two_stage_users"]))
    counts = [len(new) for _, new in groups]
    with (out / "coverage.csv").open("w") as f:
        print("target,candidates,new_rows,cumulative_rows", file=f)
        for u, (ids, new), total in zip(users, groups, np.cumsum(counts)):
            print(u, len(ids), len(new), total, sep=",", file=f)
    if args.mode == "plan":
        return
    # Cache identity includes the actual shared adapter, inputs and projection settings.
    digest = hashlib.sha256()
    for path in [ROOT / "configs/contested.json", ROOT / "plr/represent.py",
                 ROOT / "plr/model.py", data / "pool.jsonl", reps / "emb_y_panel.npy",
                 reps / "emb_y_pool.npy", reps / "warmup_adapter/adapter_config.json",
                 reps / "warmup_adapter/adapter_model.safetensors"]:
        digest.update(path.read_bytes())
    stamp = out / "identity.txt"
    if stamp.exists() and stamp.read_text() != digest.hexdigest():
        raise ValueError("Stale direction cache. Choose a new output directory.")
    stamp.write_text(digest.hexdigest())
    import torch
    from plr.model import add_lora, load_base, load_tokenizer
    from plr.represent import grad_records
    set_seed(cfg["seed"])
    full = np.concatenate([np.load(reps / f"gradient_{j}.npy") for j in range(4)])
    target = np.load(reps / "gradient_queries.npy")
    if full.shape != (len(pool), cfg["proj_dim"]) or target.shape != (sum(sizes), cfg["proj_dim"]):
        raise ValueError("Full gradient cache mismatch")
    if not np.isfinite(full).all() or not np.isfinite(target).all():
        raise ValueError("Baseline requires separate invalid-row diagnostics")
    gqs = np.split(target, np.cumsum(sizes)[:-1])
    all_ids = np.arange(len(pool))
    def saved(u, method):
        return load_json(args.work / "runs/dpo_full" / f"{u}_{method}.json")["pool_indices"]
    k = cfg["K"]
    for u, (ids, _), q in zip(users, groups, gqs):
        for name, ix in [("two_stage", ids), ("grad_sample", all_ids)]:
            if not compare(ix, full[ix], q, k, saved(u, name))["same_order"]:
                raise ValueError(f"Baseline replay mismatch for {u} {name}")
    print("All 20 original selections reproduced in order", flush=True)
    model = add_lora(cfg, load_base(cfg), str(reps / "warmup_adapter"))
    tok = load_tokenizer(cfg)
    def compute(ix, direction):
        timing = {}
        x, _ = grad_records(cfg, model, tok, [pool[i] for i in ix], timing, pool_direction=direction)
        return x, timing
    report = dict(identity=digest.hexdigest(), gpu=torch.cuda.get_device_name(), dtype=str(next(model.parameters()).dtype),
                  mode=args.mode, rows=[])
    def save():
        path = out / (args.mode + ".json")
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
    # Check both paths on identical pool IDs against the archived checkpoint.
    probe = np.random.default_rng(0).choice(groups[0][0], 32, replace=False)
    a, ta = compute(probe, False)
    b, tb = compute(probe, True)
    control, paired = cosine(full[probe], a), cosine(a, b)
    report["probe"] = dict(ids=probe.tolist(), replay=control.tolist(), paired=paired.tolist(),
                           full=ta, direction=tb)
    save()
    print("Probe minima", control.min(), paired.min(), flush=True)
    if min(control.min(), paired.min()) < 0.99:
        raise ValueError("Direction check failed. Inspect probe before scaling up.")
    if args.mode == "probe":
        return
    cache = {}
    def fill(ids, key):
        if not len(ids):
            return 0.0
        path = out / f"directions_{key}.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(ids, z["ids"])
                values, seconds = z["vectors"], float(z["seconds"])
        else:
            values, timing = compute(ids, True)
            seconds = timing["grad_s"]
            invalid = ~np.isfinite(values).all(1) | ~np.any(values != 0, axis=1)
            if invalid.any():
                # Recompute failed rows with the original DPO loss. Never drop pool IDs.
                bad_ids = ids[invalid]
                print("Full DPO fallback for pool rows", bad_ids.tolist(), flush=True)
                fallback, extra = compute(bad_ids, False)
                alignment = cosine(fallback, full[bad_ids])
                if alignment.min() < 0.99:
                    raise ValueError("Fallback failed baseline replay")
                values[invalid] = fallback
                seconds += extra["grad_s"]
                meta = dict(ids=bad_ids.tolist(), seconds=extra["grad_s"], cosine=alignment.tolist())
                (out / f"fallback_{key}.json").write_text(json.dumps(meta))
            cosine(values, full[ids])
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, ids=ids, vectors=values, seconds=seconds)
            tmp.replace(path)
        metadata = out / f"fallback_{key}.json"
        if metadata.exists():
            report.setdefault("fallback", {})[str(key)] = load_json(metadata)
        cache.update(zip(ids, values))
        return seconds
    def evaluate(u, ids, q, method, missing, seconds):
        x = np.stack([cache[i] for i in ids])
        cs = cosine(x, full[ids])
        start = time.perf_counter()
        detail = compare(ids, x, q, k, saved(u, method))
        report["rows"].append(dict(user=u, method=method, candidates=len(ids), new_rows=missing,
            seconds=seconds, selection_s=time.perf_counter()-start, min_cos=float(cs.min()),
            median_cos=float(np.median(cs)), **detail))
        save()
        print(report["rows"][-1], flush=True)
        if np.median(cs) < 0.99 or detail["overlap"] < 0.98*k:
            raise ValueError("Selection or direction discrepancy. Inspect before proceeding.")
    for u, (ids, new), q in zip(users, groups, gqs):
        evaluate(u, ids, q, "two_stage", len(new), fill(new, u))
        if args.mode == "first":
            break
    if args.mode == "pool":
        remaining = np.array([i for i in all_ids if i not in cache], dtype=int)
        seconds = fill(remaining, "remaining")
        for j, (u, q) in enumerate(zip(users, gqs)):
            evaluate(u, all_ids, q, "grad_sample", len(remaining) if j == 0 else 0, seconds if j == 0 else 0)


if __name__ == "__main__":
    main()
