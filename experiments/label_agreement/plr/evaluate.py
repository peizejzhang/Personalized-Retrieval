"""Preference accuracy on held-out prompts via the DPO implicit reward
r(x, y) = beta * (log pi_theta(y|x) - log pi_ref(y|x)). Each of the 8 responses per test
prompt is scored once; all 28 pairs are then compared against the target user's labels."""
import itertools

import numpy as np
import torch

from .model import Encoder, seq_logprob

PAIRS = list(itertools.combinations(range(8), 2))


@torch.no_grad()
def score_responses(cfg, model, tok, test_rows, use_adapter=True):
    """Return (n_prompts, 8) array of summed response log-probs."""
    enc = Encoder(cfg, tok)
    flat = [(r["prompt"], y) for r in test_rows for y in r["responses"]]
    # sort by length so padding is small, then restore order
    order = sorted(range(len(flat)), key=lambda k: len(flat[k][1]))
    out = np.zeros(len(flat))
    model.eval()
    bs = cfg["eval_batch"]
    ctx = model.disable_adapter() if (not use_adapter and hasattr(model, "disable_adapter")) else torch.no_grad()
    with ctx:
        for s in range(0, len(order), bs):
            ks = order[s: s + bs]
            ids, att, m = enc.batch([flat[k] for k in ks])
            out[ks] = seq_logprob(model, ids, att, m).float().cpu().numpy()
    return out.reshape(len(test_rows), 8)


def pair_labels(z_test, w):
    """+1 if response i preferred over j by a user with weights w, for each of 28 pairs."""
    s = z_test @ w
    diff = np.stack([s[:, i] - s[:, j] for i, j in PAIRS], 1)
    return diff


def eval_pair_mask(cfg, z_test, W, target, n_pool):
    """Which of the 28 pairs per test prompt are evaluated. Default: all. With the contested
    filter: pairs the pool users disagree on (>= min minority share), minus the target's near-ties."""
    if not cfg.get("contested_min_minority"):
        return np.ones((len(z_test), len(PAIRS)), dtype=bool)
    from .data import contested_mask
    keep, _ = contested_mask(z_test, W[:n_pool], cfg["tie_margin"], cfg["contested_min_minority"])
    return keep & (np.abs(pair_labels(z_test, W[target])) >= cfg["tie_margin"])


def accuracy(reward, z_test, w_target, w_population, tie_margin, mask=None):
    """reward: (n, 8) scores. Returns accuracy on all (or masked) pairs and on informative subsets."""
    pred = np.stack([reward[:, i] - reward[:, j] for i, j in PAIRS], 1)
    tgt = pair_labels(z_test, w_target)
    pop = pair_labels(z_test, w_population)
    if mask is not None:
        pred, tgt, pop = pred[mask], tgt[mask], pop[mask]
    tie_pred = pred == 0
    # a tied prediction counts as half correct (chance), e.g. the untrained base model
    correct = np.where(tie_pred, 0.5, (np.sign(pred) == np.sign(tgt)).astype(float))
    res = dict(
        acc_all=float(correct.mean()),
        n_all=int(correct.size),
        frac_pred_ties=float(tie_pred.mean()),
    )
    nt = np.abs(tgt) >= tie_margin
    res["acc_non_tie"] = float(correct[nt].mean())
    res["n_non_tie"] = int(nt.sum())
    dis = np.sign(tgt) != np.sign(pop)
    res["acc_disagree"] = float(correct[dis].mean()) if dis.any() else None
    res["n_disagree"] = int(dis.sum())
    agr = ~dis
    res["acc_agree"] = float(correct[agr].mean())
    return res
