"""Exact (brute-force) cosine retrieval over the pool. Returns selected pool record ids
plus online cost counters (similarity comparisons, latency)."""
import time

import numpy as np


def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def finite_rows(X):
    """Rows without NaN/inf. A single NaN row would otherwise turn every max/mean into NaN
    and silently make argsort fall back to index order."""
    return np.isfinite(X).all(axis=1)


def user_means(pool_vecs, pool_users):
    users = np.unique(pool_users)
    ok = finite_rows(pool_vecs)
    return users, np.stack([pool_vecs[(pool_users == u) & ok].mean(0) for u in users])


def user_level(pool_vecs, pool_users, q_vecs, K, rng, user_mean_cache=None):
    """Rank pool users by cos(mean_u, mean_u*); take their records in that order until K.
    The last user is subsampled at random so |S| = K exactly (matched budget)."""
    t = time.perf_counter()
    users, means = user_mean_cache if user_mean_cache is not None else user_means(pool_vecs, pool_users)
    q = q_vecs[finite_rows(q_vecs)].mean(0)
    sims = _unit(means) @ _unit(q[None])[0]
    assert np.isfinite(sims).all(), "non-finite user similarity"
    order = users[np.argsort(-sims, kind="stable")]
    sel = []
    for u in order:
        ids = np.flatnonzero(pool_users == u)
        need = K - len(sel)
        if need <= 0:
            break
        if len(ids) > need:
            ids = rng.choice(ids, size=need, replace=False)
        sel.extend(ids.tolist())
    lat = time.perf_counter() - t
    used_users = len(set(pool_users[np.array(sel, dtype=int)].tolist()))
    return np.array(sel), dict(comparisons=int(len(users)), latency_s=lat, users_used=used_users,
                               user_ranking=order.tolist(), user_sims=dict(zip(users.tolist(), sims.tolist())))


def sample_level(pool_vecs, q_vecs, K, candidate_ids=None):
    """Score each candidate by max_{z' in D_u*} cos(e_z, e_z'); take global top-K (MaxSim)."""
    t = time.perf_counter()
    cand = np.arange(len(pool_vecs)) if candidate_ids is None else np.asarray(candidate_ids)
    q = q_vecs[finite_rows(q_vecs)]
    S = _unit(np.nan_to_num(pool_vecs[cand])) @ _unit(q).T
    score = np.where(finite_rows(pool_vecs[cand]), S.max(1), -np.inf)
    assert np.isfinite(score).any(), "no finite scores"
    top = cand[np.argsort(-score, kind="stable")[:K]]
    lat = time.perf_counter() - t
    return top, dict(comparisons=int(len(cand) * len(q_vecs)), latency_s=lat)


def two_stage(emb_pool, emb_q, grad_pool, grad_q, pool_users, K, n_users, rule="max"):
    """Stage 1: shortlist n_users by embedding user-level similarity.
    Stage 2: gradient sample-level top-K among the shortlisted users' records."""
    t = time.perf_counter()
    short, cand = shortlist(emb_pool, emb_q, pool_users, n_users)
    f = sample_level_mean if rule == "mean" else sample_level
    sel, info = f(grad_pool, grad_q, K, cand)
    lat = time.perf_counter() - t
    return sel, dict(comparisons=int(len(np.unique(pool_users)) + info["comparisons"]), latency_s=lat,
                     shortlist=short.tolist(), n_candidates=int(len(cand)))


def sample_level_mean(pool_vecs, q_vecs, K, candidate_ids=None):
    """Mean-sim variant: score each candidate by cos(e_z, mean of D_u* vectors); global top-K."""
    t = time.perf_counter()
    cand = np.arange(len(pool_vecs)) if candidate_ids is None else np.asarray(candidate_ids)
    q = q_vecs[finite_rows(q_vecs)].mean(0)
    s = _unit(np.nan_to_num(pool_vecs[cand])) @ _unit(q[None])[0]
    score = np.where(finite_rows(pool_vecs[cand]), s, -np.inf)
    top = cand[np.argsort(-score, kind="stable")[:K]]
    return top, dict(comparisons=int(len(cand)), latency_s=time.perf_counter() - t)


def shortlist(emb_pool, emb_q, pool_users, n_users):
    """Return shortlisted users and global pool positions before computing gradients."""
    users, means = user_means(emb_pool, pool_users)
    sims = _unit(means) @ _unit(emb_q[finite_rows(emb_q)].mean(0)[None])[0]
    short = users[np.argsort(-sims, kind="stable")[:n_users]]
    cand = np.flatnonzero(np.isin(pool_users, short))
    return short, cand
