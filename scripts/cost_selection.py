"""Reconstruct a validated direction-only ranking from the diagnostic cache."""

import os

import numpy as np

from scripts.gradient_cost import compare, cosine, plan
from plr.common import load_json, load_jsonl
from plr.retrieve import sample_level_mean


def validated_selection(cfg, work, user, method):
    if method not in ("two_stage", "grad_sample"):
        raise ValueError("Only per-record pool scoring supports direction-only vectors")
    data = work / cfg["out_dir"] / "data"
    reps = data.parent / "reps"
    folder = work / "cost_v1"
    mode = "first" if user == 100 and method == "two_stage" else "pool"
    report = load_json(folder / f"{mode}.json")
    if report["identity"] != (folder / "identity.txt").read_text():
        raise ValueError("Mismatched direction cache")
    if len(report["rows"]) != (1 if mode == "first" else 20):
        raise ValueError("Incomplete diagnostic run")
    if min(report["probe"]["paired"] + report["probe"]["replay"]) < 0.99:
        raise ValueError("Probe failed")
    details = next(r for r in report["rows"] if r["user"] == user and r["method"] == method)
    pool = load_jsonl(data / "pool.jsonl")
    stats = load_json(data / "stats.json")
    users = stats["target_users"]
    sizes = [stats["n_own_per_target"][str(u)] for u in users]
    q = np.split(np.load(reps / "gradient_queries.npy"), np.cumsum(sizes)[:-1])[users.index(user)]
    cache = {}
    def read(key, expected):
        if not len(expected):
            return
        with np.load(folder / f"directions_{key}.npz") as shard:
            np.testing.assert_array_equal(shard["ids"], expected)
            cache.update(zip(expected, shard["vectors"]))
    for u, (ids, new) in zip(users, plan(pool, np.load(reps / "emb_y_pool.npy"),
                                        np.load(reps / "emb_y_panel.npy"), sizes, cfg["two_stage_users"])):
        read(u, new)
        if method == "two_stage" and user == u:
            break
    if method == "grad_sample":
        ids = np.arange(len(pool))
        read("remaining", np.array([i for i in ids if i not in cache]))
    x = np.stack([cache[i] for i in ids])
    full = np.concatenate([np.load(reps / f"gradient_{i}.npy") for i in range(4)])[ids]
    expected = load_json(work / f"runs/dpo_full/{user}_{method}.json")["pool_indices"]
    k = cfg["K"]
    if not compare(ids, full, q, k, expected)["same_order"]:
        raise ValueError("Baseline mismatch")
    result = compare(ids, x, q, k, expected)
    if any(details[key] != val for key, val in result.items()):
        raise ValueError("Direction replay mismatch")
    if np.median(cosine(x, full)) < 0.99 or result["overlap"] < 0.98*k:
        raise ValueError("Investigate discrepancy before training")
    selected = ids[sample_level_mean(x, q, k)[0]]
    info = ranking_delta(ids, full, x, q, expected, selected)
    print("Score perturbations", info, flush=True)
    if info["max_abs_delta"] > 0.01:
        # Reviewed diagnostic only. A large change away from the cutoff cannot
        # explain membership swaps. Preserve the alert for all other cases.
        if os.environ.get("REVIEWED_DIAGNOSTIC") != f"{user}_{method}" or not reviewed_boundary_case(info):
            raise ValueError("Large score change requires review before a training comparison")
        print("Reviewed score outlier; diagnostic rerun only", flush=True)
    return selected


def reviewed_boundary_case(info):
    return (info["large_swaps"] == 0 and info["furthest_swap_from_cutoff"] < 0.01)


def ranking_delta(ids, full, direction, query, expected, selected):
    from plr.retrieve import _unit
    q = _unit(query.mean(0)[None])[0]
    before, after = _unit(full) @ q, _unit(direction) @ q
    delta = np.abs(before - after)
    threshold = np.sort(before)[-len(expected)]
    changed = np.isin(ids, np.setxor1d(expected, selected))
    return dict(large_swaps=int((changed & (delta > 0.01)).sum()),
                max_abs_delta=float(delta.max()), mean_abs_delta=float(delta.mean()),
                cutoff=float(threshold), replaced=int(changed.sum() // 2),
                furthest_swap_from_cutoff=float(np.abs(before[changed] - threshold).max(initial=0)))
