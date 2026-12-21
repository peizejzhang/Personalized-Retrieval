"""Step 3 (GPU, one job per method): LoRA DPO on D_u* ∪ S, then preference accuracy.

Methods: base (no training), own (D_u* only), random, emb_user, emb_sample,
grad_user, grad_sample, two_stage.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr.common import tagged, load_config, load_json, load_jsonl, out_dir, save_json, set_seed  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    m = a.method
    set_seed(cfg["seed"])
    dd, rep = out_dir(cfg, "data"), out_dir(cfg, "reps")
    # result_tag only renames the results folder (e.g. hyper-parameter sweeps), so the
    # selections and representations of the base run are reused.
    res_dir = out_dir(cfg, tagged(cfg, "results") + (f"_{cfg['result_tag']}" if cfg.get("result_tag") else ""))
    stats = load_json(os.path.join(dd, "stats.json"))
    tgt = stats["target_users"][cfg["target_user_index"]]
    pool = load_jsonl(os.path.join(dd, "pool.jsonl"))
    own = load_jsonl(os.path.join(dd, f"own_user{tgt}.jsonl"))
    test = load_jsonl(os.path.join(dd, "test.jsonl"))
    W = np.load(os.path.join(dd, "user_weights.npy"))
    z_test = np.load(os.path.join(dd, "test_z_scores.npy"))
    w_pop = W[stats_pool_users(stats)].mean(0)
    ref = np.load(os.path.join(rep, "test_ref_logprobs.npy"))
    from plr.evaluate import eval_pair_mask
    mask = eval_pair_mask(cfg, z_test, W, tgt, stats["n_pool_users"])

    from plr import dpo
    from plr.evaluate import accuracy, score_responses
    from plr.model import add_lora, load_base, load_tokenizer

    tok = load_tokenizer(cfg)
    out = dict(method=m, target_user=tgt, K=cfg["K"], model=cfg["model_name"],
               emb_variant=cfg.get("emb_variant", "xy"), sample_rule=cfg.get("sample_rule", "max"))
    if m == "base":
        # pi_theta = pi_ref, so the implicit reward is 0 for every response (chance level).
        # As an extra reference we also rank responses by the base model's own log-likelihood
        # (sum and per-token mean); this is NOT the DPO implicit reward.
        out["implicit_reward"] = accuracy(np.zeros_like(ref), z_test, W[tgt], w_pop, cfg["tie_margin"], mask)
        out["base_logprob_sum"] = accuracy(ref, z_test, W[tgt], w_pop, cfg["tie_margin"], mask)
        from plr.model import Encoder
        enc = Encoder(cfg, tok)
        ntok = np.array([[len(enc.encode(r["prompt"], y)[0]) - enc.encode(r["prompt"], y)[1] for y in r["responses"]]
                         for r in test])
        out["base_logprob_mean"] = accuracy(ref / ntok, z_test, W[tgt], w_pop, cfg["tie_margin"], mask)
        out["acc_all"] = out["implicit_reward"]["acc_all"]
    else:
        train_recs = list(own)
        if m == "oracle":
            # Upper-bound reference (not a retrieval method): K pool pairs relabelled with the
            # target user's TRUE weights. Same prompts/pairs distribution as the pool (contested
            # filter included); pairs that are near-ties for the target are skipped.
            ztr = np.load(os.path.join(dd, "train_z_scores.npy"))
            rng = np.random.default_rng(cfg["seed"] + 7)
            picked = []
            for i in rng.permutation(len(pool)):
                r = pool[i]
                d = (ztr[r["prompt_row"], r["chosen_idx"]] - ztr[r["prompt_row"], r["rejected_idx"]]) @ W[tgt]
                if abs(d) < cfg["tie_margin"]:
                    continue
                rr = dict(r)
                if d < 0:
                    rr["chosen"], rr["rejected"] = r["rejected"], r["chosen"]
                    rr["chosen_idx"], rr["rejected_idx"] = r["rejected_idx"], r["chosen_idx"]
                picked.append(rr)
                if len(picked) == cfg["K"]:
                    break
            train_recs += picked
            out["selection_info"] = dict(n_selected=len(picked), target_label_agreement=1.0,
                                         note="pool pairs relabelled with the target's true weights")
        elif m != "own":
            sel = load_json(os.path.join(out_dir(cfg, tagged(cfg, "selections")), f"{m}.json"))
            by_rid = {r["rid"]: r for r in pool}
            train_recs += [by_rid[i] for i in sel["rids"]]
            out["selection_info"] = {k: v for k, v in sel["info"].items() if k not in ("user_ranking", "user_sims")}
        out["n_train"] = len(train_recs)
        model = add_lora(cfg, load_base(cfg))
        t0 = time.perf_counter()
        hist = dpo.train(cfg, model, tok, train_recs, cfg["seed"], log=log)
        out["train_s"] = time.perf_counter() - t0
        out["train_history"] = hist
        out["epochs"], out["lr"] = cfg["epochs"], cfg["lr"]
        if cfg.get("eval_train_acc", True):
            t0 = time.perf_counter()
            out.update(dpo.pair_accuracy(cfg, model, tok, train_recs))
            out["train_eval_s"] = time.perf_counter() - t0
            log(f"train pair accuracy {out['train_pair_acc']:.3f} on {out['train_pair_n']} pairs")
        t0 = time.perf_counter()
        pol = score_responses(cfg, model, tok, test, use_adapter=True)
        out["eval_s"] = time.perf_counter() - t0
        reward = cfg["beta"] * (pol - ref)
        out["n_nonfinite_test_scores"] = int((~np.isfinite(reward)).sum())
        if out["n_nonfinite_test_scores"]:
            log(f"WARNING {out['n_nonfinite_test_scores']} non-finite test rewards")
        np.save(os.path.join(res_dir, f"{m}_test_reward.npy"), reward)
        out.update(accuracy(reward, z_test, W[tgt], w_pop, cfg["tie_margin"], mask))
        # extra reference: rank test responses by the trained policy's own log-likelihood
        from plr.model import Encoder
        enc = Encoder(cfg, tok)
        ntok = np.array([[len(enc.encode(r["prompt"], y)[0]) - enc.encode(r["prompt"], y)[1] for y in r["responses"]]
                         for r in test])
        out["policy_logprob_sum"] = accuracy(pol, z_test, W[tgt], w_pop, cfg["tie_margin"], mask)
        out["policy_logprob_mean"] = accuracy(pol / ntok, z_test, W[tgt], w_pop, cfg["tie_margin"], mask)
    save_json(out, os.path.join(res_dir, f"{m}.json"))
    log(m, {k: v for k, v in out.items() if k.startswith("acc") or k.startswith("n_")})


def stats_pool_users(stats):
    return list(range(stats["n_pool_users"]))


if __name__ == "__main__":
    main()
