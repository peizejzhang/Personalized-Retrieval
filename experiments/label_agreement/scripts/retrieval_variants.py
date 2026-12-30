"""Retrieval-only diagnostics (no DPO training).

Representation variants
  emb_xy     : E([x;y+]) - E([x;y-])   (main method, already computed by prepare.py)
  emb_y      : E(y+) - E(y-)           (responses only, no prompt)
  emb_x      : E(x)                    (prompt only; control, carries no preference label)
  grad       : projected LoRA DPO gradient (already computed)
Scoring rules
  user       : user-mean cosine, whole users until K
  sample_max : MaxSim over the 20 own records (main method)
  sample_mean: cosine to the mean of the 20 own vectors
Diagnostics use the hidden user weights and are never seen by the methods.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr import retrieve as R  # noqa: E402
from plr.common import tagged, load_config, load_json, load_jsonl, out_dir, save_json  # noqa: E402


def embed_texts(cfg, texts):
    import torch
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(cfg["encoder_name"], device="cuda" if torch.cuda.is_available() else "cpu")
    st.max_seq_length = cfg["encoder_max_len"]
    return st.encode(texts, batch_size=cfg["encoder_batch"], normalize_embeddings=True,
                     convert_to_numpy=True).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    dd, rep = out_dir(cfg, "data"), out_dir(cfg, "reps")
    stats = load_json(os.path.join(dd, "stats.json"))
    tgt = stats["target_users"][cfg["target_user_index"]]
    pool = load_jsonl(os.path.join(dd, "pool.jsonl"))
    own = load_jsonl(os.path.join(dd, f"own_user{tgt}.jsonl"))
    W = np.load(os.path.join(dd, "user_weights.npy"))
    ztr = np.load(os.path.join(dd, "train_z_scores.npy"))
    wt = W[tgt]
    pu = np.array([r["user"] for r in pool])

    reps = {"emb_xy": (np.load(os.path.join(rep, "emb_pool.npy")), np.load(os.path.join(rep, f"emb_own_user{tgt}.npy"))),
            "grad": (np.load(os.path.join(rep, "grad_pool.npy")), np.load(os.path.join(rep, f"grad_own_user{tgt}.npy")))}
    for name, fn in [("emb_y", lambda rs: (embed_texts(cfg, [r["chosen"] for r in rs]) - embed_texts(cfg, [r["rejected"] for r in rs]))),
                     ("emb_x", lambda rs: embed_texts(cfg, [r["prompt"] for r in rs]))]:
        p, q = os.path.join(rep, f"{name}_pool.npy"), os.path.join(rep, f"{name}_own_user{tgt}.npy")
        if not os.path.exists(p):
            np.save(p, fn(pool))
            np.save(q, fn(own))
        reps[name] = (np.load(p), np.load(q))

    def diag(sel):
        sel = np.asarray(sel, dtype=int)
        us = pu[sel]
        cos_w = W[us] @ wt / (np.linalg.norm(W[us], axis=1) * np.linalg.norm(wt))
        agree = [float((ztr[pool[i]["prompt_row"], pool[i]["chosen_idx"]] - ztr[pool[i]["prompt_row"], pool[i]["rejected_idx"]]) @ wt > 0)
                 for i in sel]
        dz = np.array([ztr[pool[i]["prompt_row"], pool[i]["chosen_idx"]] - ztr[pool[i]["prompt_row"], pool[i]["rejected_idx"]] for i in sel])
        con = np.sign(dz @ wt) != np.sign(dz @ W[: stats["n_pool_users"]].mean(0))
        return dict(n_distinct_users=int(len(set(us.tolist()))), sel_owner_cos=float(cos_w.mean()),
                    target_label_agreement=float(np.mean(agree)), frac_contested=float(con.mean()),
                    contested_label_agreement=float(np.mean(np.array(agree)[con])) if con.any() else float("nan"))

    K = cfg["K"]
    rows = []
    rng = np.random.default_rng(cfg["seed"] + 2)
    rows.append(dict(rep="-", rule="random", **diag(rng.choice(len(pool), size=K, replace=False))))
    for name, (P, Q) in reps.items():
        sel, _ = R.user_level(P, pu, Q, K, np.random.default_rng(cfg["seed"] + 3))
        rows.append(dict(rep=name, rule="user", **diag(sel)))
        rows.append(dict(rep=name, rule="sample_max", **diag(R.sample_level(P, Q, K)[0])))
        rows.append(dict(rep=name, rule="sample_mean", **diag(R.sample_level_mean(P, Q, K)[0])))
    # oracle reference (uses hidden weights): the K records of the users most similar to the target
    cos_all = W[: stats["n_pool_users"]] @ wt / (np.linalg.norm(W[: stats["n_pool_users"]], axis=1) * np.linalg.norm(wt))
    order = np.argsort(-cos_all)
    sel = [i for u in order for i in np.flatnonzero(pu == u)][:K]
    rows.append(dict(rep="oracle (true weights)", rule="user", **diag(sel)))

    keys = ["rep", "rule", "n_distinct_users", "sel_owner_cos", "target_label_agreement", "frac_contested", "contested_label_agreement"]
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        md.append("| " + " | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + " |")
    md = "\n".join(md)
    save_json(rows, os.path.join(out_dir(cfg, tagged(cfg, "results")), "retrieval_variants.json"))
    with open(os.path.join(out_dir(cfg, tagged(cfg, "results")), "retrieval_variants.md"), "w") as fh:
        fh.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
