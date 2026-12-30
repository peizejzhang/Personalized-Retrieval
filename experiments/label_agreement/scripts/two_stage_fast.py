"""Faster two-stage retrieval: compute gradients only for the shortlisted users' records,
and without the DPO scalar (no reference-model pass). Compares against the existing
full-pool two_stage selection and gradients. Writes only new files under <out_dir>/fast/.

Per-record gradients are cached in fast/grad_nc_cache.npz (keyed by rid), so later target
users only compute records that are not cached yet.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr import retrieve as R  # noqa: E402
from plr.common import emb_name, load_config, load_json, load_jsonl, out_dir, save_json, tagged  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    import torch
    from plr.model import add_lora, load_base, load_tokenizer
    from plr.represent import grad_records

    dd, rep = out_dir(cfg, "data"), out_dir(cfg, "reps")
    fast = out_dir(cfg, "fast")
    stats = load_json(os.path.join(dd, "stats.json"))
    tgt = stats["target_users"][cfg["target_user_index"]]
    pool = load_jsonl(os.path.join(dd, "pool.jsonl"))
    own = load_jsonl(os.path.join(dd, f"own_user{tgt}.jsonl"))
    pu = np.array([r["user"] for r in pool])
    rids = np.array([r["rid"] for r in pool])
    E = emb_name(cfg)
    ep, eq = np.load(os.path.join(rep, f"{E}_pool.npy")), np.load(os.path.join(rep, f"{E}_own_user{tgt}.npy"))
    K = cfg["K"]
    res = dict(target_user=tgt, K=K, n_shortlist_users=cfg["two_stage_users"])

    # stage 1: embedding user shortlist (identical to retrieve.two_stage)
    t = time.perf_counter()
    users, means = R.user_means(ep, pu)
    sims = R._unit(means) @ R._unit(eq[R.finite_rows(eq)].mean(0)[None])[0]
    short = users[np.argsort(-sims, kind="stable")[: cfg["two_stage_users"]]]
    cand = np.flatnonzero(np.isin(pu, short))
    res["stage1_s"] = time.perf_counter() - t
    res["n_candidates"] = int(len(cand))
    log(f"shortlist {short.tolist()}, {len(cand)} candidate records")

    tok = load_tokenizer(cfg)
    model = add_lora(cfg, load_base(cfg), adapter_path=os.path.join(rep, "warmup_adapter"), trainable=True)

    # query: target's own pairs, WITH the scalar (they are averaged before the cosine)
    tq = {}
    gq, _ = grad_records(cfg, model, tok, own, tq, log=log)
    res["query_grad_s"] = tq["grad_s"]

    # candidates: without the scalar, cached per record
    cache_path = os.path.join(fast, "grad_nc_cache.npz")
    cache = {}
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        cache = dict(zip(z["rids"].tolist(), z["vecs"]))
    todo = [i for i in cand if int(rids[i]) not in cache]
    res["n_cached"], res["n_computed"] = int(len(cand) - len(todo)), int(len(todo))
    tc = {}
    if todo:
        g, _ = grad_records(cfg, model, tok, [pool[i] for i in todo], tc, log=log, drop_const=True)
        for i, v in zip(todo, g):
            cache[int(rids[i])] = v
        np.savez(cache_path, rids=np.array(list(cache.keys())), vecs=np.stack(list(cache.values())))
    res["candidate_grad_s"] = tc.get("grad_s", 0.0)
    gc = np.stack([cache[int(rids[i])] for i in cand])

    # stage 2: sample-level mean-sim on candidates only
    t = time.perf_counter()
    P = np.full((len(pool), gc.shape[1]), np.nan, dtype=np.float32)
    P[cand] = gc
    sel, info = R.sample_level_mean(P, gq, K, cand)
    res["stage2_s"] = time.perf_counter() - t
    res["online_total_s"] = res["stage1_s"] + res["query_grad_s"] + res["candidate_grad_s"] + res["stage2_s"]
    save_json(dict(rids=rids[sel].tolist(), info=dict(info, shortlist=short.tolist(), n_candidates=int(len(cand)))),
              os.path.join(fast, f"two_stage_fast_user{tgt}.json"))

    # ---- comparison with the existing full computation ----
    cost = load_json(os.path.join(rep, "offline_cost.json"))
    res["old_pool_grad_s"] = cost["grad"]["offline_build_s"]
    res["old_pool_n"] = len(pool)
    old_path = os.path.join(out_dir(cfg, tagged(cfg, "selections")), "two_stage.json")
    if os.path.exists(old_path):
        old = set(load_json(old_path)["rids"])
        new = set(rids[sel].tolist())
        res["selection_overlap"] = len(old & new)
        res["selection_only_old"] = sorted(old - new)
        res["selection_only_new"] = sorted(new - old)
    gp_path = os.path.join(rep, "grad_pool.npy")
    if os.path.exists(gp_path):
        gp = np.load(gp_path)[cand]
        ok = R.finite_rows(gp) & R.finite_rows(gc)
        cos = np.sum(R._unit(gp[ok]) * R._unit(gc[ok]), 1)
        res["cos_old_vs_new"] = dict(min=float(cos.min()), median=float(np.median(cos)), mean=float(cos.mean()),
                                     n=int(ok.sum()))
        res["nonfinite_old"] = int((~R.finite_rows(gp)).sum())
        res["nonfinite_new"] = int((~R.finite_rows(gc)).sum())
        gq_old = np.load(os.path.join(rep, f"grad_own_user{tgt}.npy"))
        qo, qn = gq_old[R.finite_rows(gq_old)].mean(0), gq[R.finite_rows(gq)].mean(0)
        res["query_mean_cos_old_vs_new"] = float((R._unit(qo[None]) @ R._unit(qn[None]).T)[0, 0])
    res["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    save_json(res, os.path.join(fast, f"two_stage_fast_report_user{tgt}.json"))
    log("REPORT", {k: v for k, v in res.items() if not k.startswith("selection_only")})


if __name__ == "__main__":
    main()
