"""Linear reward models on frozen response embeddings, a cheap baseline for DPO.

The reward is w . E(y) with the bge encoder used for retrieval, so a pair is classified by
w . (E(y+) - E(y-)). Each w is an L2-regularised logistic regression without intercept on:
  own       the target user's ~20 pairs
  pool      all pool pairs, one shared model with no personalisation
  pool_own  own pairs, regularised towards the pool model instead of towards zero
  random, emb_user, mean   own pairs + the 500 pairs that rule retrieves for DPO
  oracle    own pairs + 500 random pool pairs relabelled with the target's true weights
Labels, test pairs and K match the DPO experiment. C is not tuned: --C lists the values reported.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plr import retrieve  # noqa: E402
from plr.common import load_config, load_json, load_jsonl  # noqa: E402
from plr.evaluate import accuracy, eval_pair_mask  # noqa: E402


def embeddings(cfg, path, pool, own, test):
    """Unit response embeddings, cached: pool and own pairs as (n, 2, d), test as (n, 8, d)."""
    if not path.exists():
        from sentence_transformers import SentenceTransformer
        from plr.model import device
        st = SentenceTransformer(cfg["encoder_name"], device=device())
        st.max_seq_length = cfg["encoder_max_len"]

        def encode(groups):
            flat = st.encode([t for g in groups for t in g], batch_size=cfg["encoder_batch"],
                             normalize_embeddings=True, convert_to_numpy=True)
            return flat.reshape(len(groups), -1, flat.shape[-1])
        arrays = dict(pool=encode([(r["chosen"], r["rejected"]) for r in pool]),
                      test=encode([r["responses"] for r in test]))
        arrays.update({f"own_{u}": encode([(r["chosen"], r["rejected"]) for r in rs]) for u, rs in own.items()})
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
    return np.load(path)


def fit(X, C, prior=None):
    """argmin_w  C * sum log(1 + exp(-X w)) + |w - prior|^2 / 2, where rows of X are y+ minus y-."""
    X = np.asarray(X, dtype=float)
    prior = np.zeros(X.shape[1]) if prior is None else prior

    def objective(w):
        m = X @ w
        return (C * np.logaddexp(0, -m).sum() + 0.5 * ((w - prior) ** 2).sum(),
                -C * X.T @ expit(-m) + (w - prior))
    res = minimize(objective, prior, jac=True, method="L-BFGS-B", options=dict(maxiter=2000))
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/contested.json"))
    ap.add_argument("--C", type=float, nargs="+", default=[0.1, 1, 10])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = ROOT / cfg["out_dir"]
    data = base / "data"
    stats = load_json(data / "stats.json")
    pool, test = load_jsonl(data / "pool.jsonl"), load_jsonl(data / "test.jsonl")
    own = {u: load_jsonl(data / f"own_user{u}.jsonl") for u in stats["target_users"]}
    W, z = np.load(data / "user_weights.npy"), np.load(data / "test_z_scores.npy")
    z_train = np.load(data / "train_z_scores.npy")
    emb = embeddings(cfg, base / "reps/response_embeddings.npz", pool, own, test)
    owners = np.array([r["user"] for r in pool])
    rm_diff = np.stack([z_train[r["prompt_row"], r["chosen_idx"]] - z_train[r["prompt_row"], r["rejected_idx"]]
                        for r in pool])
    P, T = emb["pool"][:, 0] - emb["pool"][:, 1], emb["test"]
    n_pool, k, seed = stats["n_pool_users"], cfg["K"], cfg["seed"]
    shared = {C: fit(P, C) for C in args.C}

    rows = []
    for user in own:
        Q = emb[f"own_{user}"][:, 0] - emb[f"own_{user}"][:, 1]
        margin = rm_diff @ W[user]
        # Same draws as scripts/train_eval.py (oracle) and scripts/dpo_panel.py (retrieval).
        order = np.random.default_rng(seed + 7).permutation(len(pool))
        true = order[np.abs(margin[order]) >= cfg["tie_margin"]][:k]
        picks = dict(random=np.random.default_rng(seed + 2).choice(len(pool), k, replace=False),
                     emb_user=retrieve.user_level(P, owners, Q, k, np.random.default_rng(seed + 3))[0],
                     mean=retrieve.sample_level_mean(P, Q, k)[0])
        train = dict(own=Q, **{m: np.vstack([Q, P[ids]]) for m, ids in picks.items()},
                     oracle=np.vstack([Q, P[true] * np.sign(margin[true])[:, None]]))
        mask = eval_pair_mask(cfg, z, W, user, n_pool)
        for C in args.C:
            weights = dict(pool=shared[C], pool_own=fit(Q, C, shared[C]),
                           **{m: fit(X, C) for m, X in train.items()})
            for method, w in weights.items():
                acc = accuracy(T @ w, z, W[user], W[:n_pool].mean(0), cfg["tie_margin"], mask)["acc_all"]
                rows.append(dict(user=user, method=method, C=C, accuracy=acc))
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.pivot_table(index="method", columns="C", values="accuracy", sort=False).round(4))


if __name__ == "__main__":
    main()
