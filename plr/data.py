"""Synthetic users and preference splits, following PersonalLLM (Zollo et al., 2025).

Each synthetic user u has weights w_u ~ Dirichlet(alpha * 1_10) over the 10 reward
models whose scores PersonalLLM ships with the data. Each RM's scores are
z-normalized (mean/std over all train responses); a user's reward for a response is
w_u . z(response).
"""
import os

import numpy as np
import pandas as pd

from .common import N_RESP, RM_NAMES

HF_BASE = "https://huggingface.co/datasets/namkoong-lab/PersonalLLM/resolve/main/data"


def load_split(data_dir, split):
    path = os.path.join(data_dir, f"{split}.parquet")
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(data_dir, exist_ok=True)
        urllib.request.urlretrieve(f"{HF_BASE}/{split}-00000-of-00001.parquet", path)
    return pd.read_parquet(path)


def rm_scores(df):
    """Return array (n_prompts, 8 responses, 10 RMs) of raw scores."""
    return np.stack(
        [df[[f"response_{i}_{m}" for m in RM_NAMES]].to_numpy(float) for i in range(1, N_RESP + 1)],
        axis=1,
    )


def responses(df):
    return df[[f"response_{i}" for i in range(1, N_RESP + 1)]].to_numpy()


def sample_pair(rng, s, margin, max_resample):
    """Sample a random response pair; resample near-ties (|s_i - s_j| < margin)."""
    best = None
    for _ in range(max_resample):
        i, j = rng.choice(N_RESP, size=2, replace=False)
        gap = abs(s[i] - s[j])
        if best is None or gap > best[2]:
            best = (i, j, gap)
        if gap >= margin:
            break
    i, j, gap = best
    if s[i] < s[j]:
        i, j = j, i
    return int(i), int(j), float(gap)


def build(cfg):
    rng = np.random.default_rng(cfg["seed"])
    train, test = load_split(cfg["data_dir"], "train"), load_split(cfg["data_dir"], "test")
    raw_tr, raw_te = rm_scores(train), rm_scores(test)
    mu = raw_tr.reshape(-1, len(RM_NAMES)).mean(0)
    sd = raw_tr.reshape(-1, len(RM_NAMES)).std(0)
    z_tr, z_te = (raw_tr - mu) / sd, (raw_te - mu) / sd

    n_pool, n_tgt = cfg["n_pool_users"], cfg["n_target_users_reserved"]
    W = rng.dirichlet([cfg["dirichlet_alpha"]] * len(RM_NAMES), size=n_pool + n_tgt)
    pool_users = list(range(n_pool))
    target_users = list(range(n_pool, n_pool + n_tgt))

    # Prompt partition: reserve n_own prompts per target user (never used by the pool),
    # split the remaining train prompts evenly across pool users.
    perm = rng.permutation(len(train))
    n_own = cfg["n_own_pairs"]
    reserved = perm[: n_tgt * n_own]
    rest = perm[n_tgt * n_own:]
    if cfg.get("pool_prompt_limit"):
        rest = rest[: cfg["pool_prompt_limit"]]
    owner = {int(p): pool_users[k % n_pool] for k, p in enumerate(rest)}
    for t, u in enumerate(target_users):
        for p in reserved[t * n_own:(t + 1) * n_own]:
            owner[int(p)] = u

    resp_tr = responses(train)
    records = []
    for p in sorted(owner, key=lambda p: (owner[p], p)):
        u = owner[p]
        s = z_tr[p] @ W[u]
        i, j, gap = sample_pair(rng, s, cfg["tie_margin"], cfg["max_resample"])
        records.append(dict(
            rid=len(records), user=u, prompt_row=p, prompt_id=int(train.prompt_id.iloc[p]),
            prompt=train.prompt.iloc[p], chosen=resp_tr[p, i], rejected=resp_tr[p, j],
            chosen_idx=i, rejected_idx=j, margin=gap,
        ))
    pool = [r for r in records if r["user"] < n_pool]
    own = {u: [r for r in records if r["user"] == u] for u in target_users}

    # Test: all 8 responses for each official test prompt; labels per target user come
    # from the stored scores, so all 28 pairs per prompt can be evaluated.
    lim = cfg.get("test_prompt_limit") or len(test)
    resp_te = responses(test)
    test_rows = [dict(prompt_id=int(test.prompt_id.iloc[k]), prompt=test.prompt.iloc[k],
                      responses=list(resp_te[k])) for k in range(lim)]
    return dict(
        W=W, pool_users=pool_users, target_users=target_users, pool=pool, own=own,
        test=test_rows, z_test=z_te[:lim], z_train=z_tr, rm_mu=mu, rm_sd=sd,
    )
