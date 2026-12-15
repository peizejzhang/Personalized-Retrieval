"""Exact (brute-force) cosine retrieval over the pool. Returns selected pool record ids
plus online cost counters (similarity comparisons, latency)."""
import time

import numpy as np


def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def user_means(pool_vecs, pool_users):
    users = np.unique(pool_users)
    return users, np.stack([pool_vecs[pool_users == u].mean(0) for u in users])


def user_level(pool_vecs, pool_users, q_vecs, K, rng, user_mean_cache=None):
    """Rank pool users by cos(mean_u, mean_u*); take their records in that order until K.
    The last user is subsampled at random so |S| = K exactly (matched budget)."""
    t = time.perf_counter()
    users, means = user_mean_cache if user_mean_cache is not None else user_means(pool_vecs, pool_users)
    q = q_vecs.mean(0)
    sims = _unit(means) @ _unit(q[None])[0]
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
    S = _unit(pool_vecs[cand]) @ _unit(q_vecs).T
    score = S.max(1)
    top = cand[np.argsort(-score, kind="stable")[:K]]
    lat = time.perf_counter() - t
    return top, dict(comparisons=int(len(cand) * len(q_vecs)), latency_s=lat)


def two_stage(emb_pool, emb_q, grad_pool, grad_q, pool_users, K, n_users):
    """Stage 1: shortlist n_users by embedding user-level similarity.
    Stage 2: gradient sample-level top-K among the shortlisted users' records."""
    t = time.perf_counter()
    users, means = user_means(emb_pool, pool_users)
    sims = _unit(means) @ _unit(emb_q.mean(0)[None])[0]
    short = users[np.argsort(-sims, kind="stable")[:n_users]]
    cand = np.flatnonzero(np.isin(pool_users, short))
    sel, info = sample_level(grad_pool, grad_q, K, cand)
    lat = time.perf_counter() - t
    return sel, dict(comparisons=int(len(users) + len(cand) * len(grad_q)), latency_s=lat,
                     shortlist=short.tolist(), n_candidates=int(len(cand)))
