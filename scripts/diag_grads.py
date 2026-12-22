"""Diagnose why candidate gradients without the DPO scalar differ from the archived pool
gradients. On a few dozen shortlisted records, computes the projected gradient in several
ways and reports pairwise cosine similarities. Writes only <out_dir>/fast/diag_grads.json.

  archive     : rows of reps/grad_pool.npy (computed on 2026-12-16)
  old_bf16_a/b: original path (with scalar, reference pass), bf16, computed twice
  new_bf16    : no scalar, bf16 (the fast path)
  old_fp32    : original path, model in float32 (most accurate reference)
  new_fp32    : no scalar, float32
  fresh_bf16  : original path with a freshly initialised LoRA instead of the warmup adapter
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr import retrieve as R  # noqa: E402
from plr.common import emb_name, load_config, load_json, load_jsonl, out_dir, save_json  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    import torch
    from plr.model import Encoder, add_lora, load_base, load_tokenizer, seq_logprob
    from plr.represent import grad_records

    dd, rep, fast = out_dir(cfg, "data"), out_dir(cfg, "reps"), out_dir(cfg, "fast")
    stats = load_json(os.path.join(dd, "stats.json"))
    tgt = stats["target_users"][cfg["target_user_index"]]
    pool = load_jsonl(os.path.join(dd, "pool.jsonl"))
    pu = np.array([r["user"] for r in pool])
    E = emb_name(cfg)
    ep, eq = np.load(os.path.join(rep, f"{E}_pool.npy")), np.load(os.path.join(rep, f"{E}_own_user{tgt}.npy"))
    users, means = R.user_means(ep, pu)
    sims = R._unit(means) @ R._unit(eq[R.finite_rows(eq)].mean(0)[None])[0]
    cand = np.flatnonzero(np.isin(pu, users[np.argsort(-sims, kind="stable")[: cfg["two_stage_users"]]]))
    arch_all = np.load(os.path.join(rep, "grad_pool.npy"))
    fin = R.finite_rows(arch_all[cand])
    pick = np.concatenate([cand[fin][: a.n], cand[~fin][:8]])  # a.n finite + up to 8 archived-NaN rows
    recs = [pool[i] for i in pick]
    V = {"archive": arch_all[pick]}
    warm = os.path.join(rep, "warmup_adapter")
    tok = load_tokenizer(cfg)

    def run(name, dtype, adapter, drop):
        c = dict(cfg, model_dtype=dtype)
        torch.manual_seed(cfg["seed"])
        model = add_lora(c, load_base(c), adapter_path=adapter, trainable=True) if adapter else add_lora(c, load_base(c))
        t = {}
        V[name], _ = grad_records(c, model, tok, recs, t, log=log, drop_const=drop)
        log(f"{name}: {t['grad_s']:.1f}s")
        info = None
        if name == "old_bf16_a":  # DPO scalar and log-probs per record
            enc = Encoder(c, tok)
            info = []
            with torch.no_grad():
                for r in recs:
                    ids, att, m = enc.batch([(r["prompt"], r["chosen"]), (r["prompt"], r["rejected"])])
                    lp = seq_logprob(model, ids, att, m).float().cpu().tolist()
                    with model.disable_adapter():
                        ref = seq_logprob(model, ids, att, m).float().cpu().tolist()
                    mg = cfg["beta"] * ((lp[0] - ref[0]) - (lp[1] - ref[1]))
                    info.append(dict(rid=r["rid"], logp=lp, ref=ref, margin=mg,
                                     scalar=float(cfg["beta"] / (1 + np.exp(mg)))))
        del model
        torch.cuda.empty_cache()
        return info

    per_rec = run("old_bf16_a", "bfloat16", warm, False)
    run("old_bf16_b", "bfloat16", warm, False)
    run("new_bf16", "bfloat16", warm, True)
    run("old_fp32", "float32", warm, False)
    run("new_fp32", "float32", warm, True)
    run("fresh_bf16", "bfloat16", None, False)

    names = list(V)
    nf = len(cand[fin][: a.n])
    out = dict(n_finite_archived=int(nf), n_nan_archived=int(len(pick) - nf), rids=[r["rid"] for r in recs],
               nonfinite={k: int((~R.finite_rows(v)).sum()) for k, v in V.items()},
               norm_median={k: float(np.nanmedian(np.linalg.norm(v, axis=1))) for k, v in V.items()},
               cos_median={}, cos_min={}, per_record=per_rec)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            ok = R.finite_rows(V[x][:nf]) & R.finite_rows(V[y][:nf])
            cs = np.sum(R._unit(V[x][:nf][ok]) * R._unit(V[y][:nf][ok]), 1)
            out["cos_median"][f"{x}~{y}"] = float(np.median(cs)) if len(cs) else None
            out["cos_min"][f"{x}~{y}"] = float(cs.min()) if len(cs) else None
    save_json(out, os.path.join(fast, "diag_grads.json"))
    for k, v in out["cos_median"].items():
        print(f"DIAG cos {k:28s} median {v:.4f}  min {out['cos_min'][k]:.4f}")
    print("DIAG nonfinite", out["nonfinite"])
    print("DIAG norm_median", {k: round(v, 4) for k, v in out["norm_median"].items()})


if __name__ == "__main__":
    main()
