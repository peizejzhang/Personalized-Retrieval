"""Step 2 (GPU): offline representations + online retrieval for every method.

Sub-steps (each skipped if its output already exists, so the job can be re-submitted):
  embed    : bge embedding-difference vectors for D_pool and D_u*
  warmup   : short LoRA DPO on a random lessw_fraction of D_pool -> theta_0
  grad     : projected LoRA DPO gradients at theta_0 for D_pool and D_u*
  retrieve : selections for random / emb_user / emb_sample / grad_user / grad_sample / two_stage
  ref      : reference-model log-probs of all test responses (shared by every method)
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr.common import emb_name, tagged, load_config, load_json, load_jsonl, out_dir, save_json, set_seed  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", default="embed,warmup,grad,retrieve,ref")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    steps = a.steps.split(",")
    set_seed(cfg["seed"])
    dd = out_dir(cfg, "data")
    rep = out_dir(cfg, "reps")
    stats = load_json(os.path.join(dd, "stats.json"))
    tgt = stats["target_users"][cfg["target_user_index"]]
    pool = load_jsonl(os.path.join(dd, "pool.jsonl"))
    own = load_jsonl(os.path.join(dd, f"own_user{tgt}.jsonl"))
    cost_path = os.path.join(rep, "offline_cost.json")
    cost = load_json(cost_path) if os.path.exists(cost_path) else {}

    # Query-side (target user) costs go to a per-target file so jobs for different
    # targets can run at the same time without overwriting offline_cost.json.
    qcost_path = os.path.join(rep, f"query_cost_user{tgt}.json")
    qcost = load_json(qcost_path) if os.path.exists(qcost_path) else {}

    # ---------------- embeddings ----------------
    E = emb_name(cfg)
    if "embed" in steps:
        from plr.represent import embed_records
        if E not in cost or not os.path.exists(os.path.join(rep, f"{E}_pool.npy")):
            log(f"embedding pool records ({E})")
            t = {}
            ep = embed_records(cfg, pool, t)
            np.save(os.path.join(rep, f"{E}_pool.npy"), ep)
            cost = load_json(cost_path) if os.path.exists(cost_path) else {}
            cost[E] = dict(offline_build_s=t["encode_s"], dim=int(ep.shape[1]), storage_bytes_fp32=int(ep.nbytes))
            save_json(cost, cost_path)
            log("emb pool done", cost[E])
        if E not in qcost or not os.path.exists(os.path.join(rep, f"{E}_own_user{tgt}.npy")):
            t2 = {}
            np.save(os.path.join(rep, f"{E}_own_user{tgt}.npy"), embed_records(cfg, own, t2))
            qcost[E] = t2["encode_s"]
            save_json(qcost, qcost_path)

    # ---------------- warmup theta_0 ----------------
    warm_dir = os.path.join(rep, "warmup_adapter")
    if "warmup" in steps and not os.path.exists(os.path.join(warm_dir, "adapter_config.json")):
        from plr import dpo
        from plr.model import add_lora, load_base, load_tokenizer
        rng = np.random.default_rng(cfg["seed"] + 1)
        n = max(1, int(round(cfg["lessw_fraction"] * len(pool))))
        widx = sorted(rng.choice(len(pool), size=n, replace=False).tolist())
        log(f"warmup DPO on {n} pool records")
        tok = load_tokenizer(cfg)
        model = add_lora(cfg, load_base(cfg))
        wcfg = dict(cfg, epochs=cfg["lessw_epochs"])
        t0 = time.perf_counter()
        hist = dpo.train(wcfg, model, tok, [pool[i] for i in widx], cfg["seed"], log=log)
        model.save_pretrained(warm_dir)
        save_json(dict(warmup_rids=[pool[i]["rid"] for i in widx], history=hist),
                  os.path.join(rep, "warmup_info.json"))
        cost["warmup_s"] = time.perf_counter() - t0
        save_json(cost, cost_path)
        del model

    # ---------------- gradients ----------------
    need_pool = not os.path.exists(os.path.join(rep, "grad_pool.npy"))
    need_own = not os.path.exists(os.path.join(rep, f"grad_own_user{tgt}.npy")) or "grad" not in qcost
    if "grad" in steps and (need_pool or need_own):
        import torch
        from plr.model import add_lora, load_base, load_tokenizer
        from plr.represent import grad_records
        tok = load_tokenizer(cfg)
        model = add_lora(cfg, load_base(cfg), adapter_path=warm_dir, trainable=True)
        bad = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
        if bad:
            raise RuntimeError(f"warmup adapter has non-finite weights ({bad[:3]}); delete {warm_dir} and rerun")
        if need_pool:
            log("gradient features for pool")
            t = {}
            gp, D = grad_records(cfg, model, tok, pool, t, log=log)
            np.save(os.path.join(rep, "grad_pool.npy"), gp)
            cost = load_json(cost_path) if os.path.exists(cost_path) else {}
            cost["grad"] = dict(offline_build_s=t["grad_s"], projection_s=t.get("project_s"),
                                warmup_s=cost.get("warmup_s"), lora_param_dim=int(D), dim=int(gp.shape[1]),
                                storage_bytes_fp32=int(gp.nbytes),
                                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
            save_json(cost, cost_path)
            log("grad pool done", cost["grad"])
        log(f"gradient features for target user {tgt}")
        t2 = {}
        gq, _ = grad_records(cfg, model, tok, own, t2, log=log)
        np.save(os.path.join(rep, f"grad_own_user{tgt}.npy"), gq)
        qcost["grad"] = t2["grad_s"]
        save_json(qcost, qcost_path)
        del model

    # ---------------- retrieval ----------------
    if "retrieve" in steps:
        from plr import retrieve as R
        sel_dir = out_dir(cfg, tagged(cfg, "selections"))
        rule = cfg.get("sample_rule", "max")
        sample_fn = R.sample_level_mean if rule == "mean" else R.sample_level
        log(f"retrieval: embedding={E}, sample rule={rule}, out={sel_dir}")
        pu = np.array([r["user"] for r in pool])
        rids = np.array([r["rid"] for r in pool])
        ep, eq = np.load(os.path.join(rep, f"{E}_pool.npy")), np.load(os.path.join(rep, f"{E}_own_user{tgt}.npy"))
        gp, gq = np.load(os.path.join(rep, "grad_pool.npy")), np.load(os.path.join(rep, f"grad_own_user{tgt}.npy"))
        K = cfg["K"]
        for nm, X in [("emb_pool", ep), ("emb_own", eq), ("grad_pool", gp), ("grad_own", gq)]:
            bad = int((~R.finite_rows(X)).sum())
            log(f"{nm}: {bad}/{len(X)} rows non-finite" + (" (excluded)" if bad else ""))
        W = np.load(os.path.join(dd, "user_weights.npy"))
        out = {}
        rng = np.random.default_rng(cfg["seed"] + 2)
        out["random"] = (rng.choice(len(pool), size=K, replace=False), dict(comparisons=0, latency_s=0.0))
        for name, P, Q in [("emb", ep, eq), ("grad", gp, gq)]:
            t = time.perf_counter()
            cache = R.user_means(P, pu)  # offline: one mean vector per pool user
            mean_s = time.perf_counter() - t
            sel, info = R.user_level(P, pu, Q, K, np.random.default_rng(cfg["seed"] + 3), cache)
            info["offline_user_mean_s"] = mean_s
            out[f"{name}_user"] = (sel, info)
            out[f"{name}_sample"] = sample_fn(P, Q, K)
        out["two_stage"] = R.two_stage(ep, eq, gp, gq, pu, K, cfg["two_stage_users"], rule)
        summary = {}
        wt = W[tgt]
        wpop = W[: stats["n_pool_users"]].mean(0)
        ztr = np.load(os.path.join(dd, "train_z_scores.npy"))
        for m, (sel, info) in out.items():
            sel = np.asarray(sel, dtype=int)
            users_sel = pu[sel]
            # diagnostic only (methods never see user weights): how similar are the
            # selected records' owners to the target?
            cos_w = [float(W[u] @ wt / (np.linalg.norm(W[u]) * np.linalg.norm(wt))) for u in users_sel]
            # fraction of selected records whose label the target user would agree with
            agree = [float((ztr[pool[i]["prompt_row"], pool[i]["chosen_idx"]]
                            - ztr[pool[i]["prompt_row"], pool[i]["rejected_idx"]]) @ wt > 0) for i in sel]
            # contested records: the target and the population-mean user disagree on this pair
            dz = np.array([ztr[pool[i]["prompt_row"], pool[i]["chosen_idx"]] - ztr[pool[i]["prompt_row"], pool[i]["rejected_idx"]] for i in sel])
            contested = np.sign(dz @ wt) != np.sign(dz @ wpop)
            info.update(n_selected=int(len(sel)), n_distinct_users=int(len(set(users_sel.tolist()))),
                        mean_owner_weight_cos=float(np.mean(cos_w)), target_label_agreement=float(np.mean(agree)),
                        frac_contested=float(contested.mean()),
                        contested_label_agreement=float(np.mean(np.array(agree)[contested])) if contested.any() else None)
            save_json(dict(rids=rids[sel].tolist(), info=info), os.path.join(sel_dir, f"{m}.json"))
            summary[m] = {k: v for k, v in info.items() if k not in ("user_ranking", "user_sims")}
        save_json(summary, os.path.join(sel_dir, "summary.json"))
        log("retrieval summary", summary)

    # ---------------- reference log-probs on test ----------------
    ref_path = os.path.join(rep, "test_ref_logprobs.npy")
    if "ref" in steps and not os.path.exists(ref_path):
        from plr.evaluate import score_responses
        from plr.model import load_base, load_tokenizer
        test = load_jsonl(os.path.join(dd, "test.jsonl"))
        tok = load_tokenizer(cfg)
        model = load_base(cfg)
        t0 = time.perf_counter()
        lp = score_responses(cfg, model, tok, test, use_adapter=False)
        np.save(ref_path, lp)
        cost["test_ref_scoring_s"] = time.perf_counter() - t0
        save_json(cost, cost_path)
        log("ref logprobs done")


if __name__ == "__main__":
    main()
