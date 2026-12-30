"""Controlled label-agreement experiment (GPU, one run = one target user x one level).

The K pool pairs are fixed per user: the same random pairs as the `oracle` method, labelled
with the target user's true weights. Only the labels change: a random, nested subset is
swapped so that exactly 100/90/80/70/60/50% of the K labels match the target. The user's own
~20 pairs always keep their true labels, and every training setting equals the contested runs.
At 100% the training set is identical to `oracle`.

Usage: python scripts/agreement_train.py --config configs/contested.json --agreement 80 target_user_index=0
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr.common import load_config, load_json, load_jsonl, out_dir, save_json, set_seed  # noqa: E402
from plr.data import flip_labels, relabelled_pairs  # noqa: E402
from plr.evaluate import accuracy, eval_pair_mask, score_responses  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--agreement", type=int, required=True, help="percent of the K labels that match the target")
    ap.add_argument("--dry-run", action="store_true", help="build the training set and stop (no model)")
    ap.add_argument("--check", action="store_true",
                    help="same code path on a tiny subset (16 pairs, 1 epoch, 4 test prompts); saves nothing")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    if not 0 <= a.agreement <= 100:
        ap.error("--agreement must be between 0 and 100")
    cfg = load_config(a.config, a.overrides)
    if a.check:
        cfg.update(K=16, epochs=1)
    dd = out_dir(cfg, "data")
    res_dir = out_dir(cfg, "results_agreement")
    stats = load_json(os.path.join(dd, "stats.json"))
    tgt = stats["target_users"][cfg["target_user_index"]]
    name = f"u{tgt}_a{a.agreement:03d}"
    path = os.path.join(res_dir, f"{name}.json")
    if os.path.exists(path) and not (a.dry_run or a.check):
        log("already done, skipping:", path)
        return

    pool = load_jsonl(os.path.join(dd, "pool.jsonl"))
    own = load_jsonl(os.path.join(dd, f"own_user{tgt}.jsonl"))
    W = np.load(os.path.join(dd, "user_weights.npy"))
    ztr = np.load(os.path.join(dd, "train_z_scores.npy"))
    clean = relabelled_pairs(cfg, pool, ztr, W[tgt])
    if len(clean) != cfg["K"]:
        raise ValueError(f"only {len(clean)} of {cfg['K']} pairs available")
    picked, flipped = flip_labels(cfg, clean, a.agreement / 100)
    # measured from the weights, not assumed from the number of swaps
    gap = np.array([(ztr[r["prompt_row"], r["chosen_idx"]] - ztr[r["prompt_row"], r["rejected_idx"]]) @ W[tgt]
                    for r in picked])
    out = dict(target_user=tgt, agreement=float((gap > 0).mean()), K=len(picked), n_own=len(own),
               n_flipped=len(flipped), rids=[r["rid"] for r in picked], flipped_positions=flipped,
               model=cfg["model_name"], epochs=cfg["epochs"], lr=cfg["lr"], seed=cfg["seed"])
    log(name, f"measured agreement {out['agreement']:.3f}, {len(flipped)} labels flipped, {len(own)} own pairs")
    if a.dry_run:
        return

    from plr import dpo
    from plr.model import add_lora, load_base, load_tokenizer

    test = load_jsonl(os.path.join(dd, "test.jsonl"))
    z_test = np.load(os.path.join(dd, "test_z_scores.npy"))
    ref = np.load(os.path.join(cfg["out_dir"], "reps", "test_ref_logprobs.npy"))
    if ref.shape != (len(test), 8) or not np.isfinite(ref).all():
        raise ValueError(f"bad reference scores: shape {ref.shape}")
    if a.check:
        test, z_test, ref = test[:4], z_test[:4], ref[:4]
    train_recs = own + picked
    set_seed(cfg["seed"])
    tok = load_tokenizer(cfg)
    model = add_lora(cfg, load_base(cfg))
    t0 = time.perf_counter()
    out["train_history"] = dpo.train(cfg, model, tok, train_recs, cfg["seed"], log=log)
    out["train_s"] = time.perf_counter() - t0
    out.update(dpo.pair_accuracy(cfg, model, tok, train_recs))
    t0 = time.perf_counter()
    reward = cfg["beta"] * (score_responses(cfg, model, tok, test) - ref)
    out["eval_s"] = time.perf_counter() - t0
    if not np.isfinite(reward).all():
        raise RuntimeError(f"{(~np.isfinite(reward)).sum()} non-finite test rewards")
    if a.check:
        # the adapter-off scores must reproduce the stored reference scores
        now = score_responses(cfg, model, tok, test, use_adapter=False)
        log("CHECK OK", name, "max |reference now - stored|", round(float(np.abs(now - ref).max()), 3))
        return
    np.save(os.path.join(res_dir, f"{name}_test_reward.npy"), reward)
    n_pool = stats["n_pool_users"]
    out.update(accuracy(reward, z_test, W[tgt], W[:n_pool].mean(0), cfg["tie_margin"],
                        eval_pair_mask(cfg, z_test, W, tgt, n_pool)))
    save_json(out, path + ".tmp")
    os.replace(path + ".tmp", path)
    log(name, "test accuracy", round(out["acc_all"], 4), "train pair accuracy", round(out["train_pair_acc"], 3))


if __name__ == "__main__":
    main()
