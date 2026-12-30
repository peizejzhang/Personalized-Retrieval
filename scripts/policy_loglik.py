"""Second preference metric: rank responses by the trained policy's own log-likelihood.

The saved scores already contain everything needed, so no GPU, adapter or retraining is used.
Three accuracies are reported on the same test pairs:
  implicit  beta * (log pi_theta - log pi_ref), the original metric
  ll_sum    log pi_theta(y|x)
  ll_mean   log pi_theta(y|x) / number of scored response tokens
Rows "base" (the untrained model) and "shorter" (prefer the response with fewer tokens)
need no training and are references for the other rows.

Archived single-user run (files <method>_test_reward.npy hold the implicit reward):
  python scripts/policy_loglik.py --reference test_ref_logprobs.npy --rewards results --user 100 --out out.csv
Ten-user panel (files <user>_<method>.npy hold log pi_theta, with reference.npy beside them):
  python scripts/policy_loglik.py --panel DIR [DIR ...] --out out.csv
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plr.common import load_config, load_json, load_jsonl  # noqa: E402
from plr.evaluate import accuracy, eval_pair_mask  # noqa: E402


def token_counts(cfg, rows):
    """Scored tokens per response, using the same truncation and end token as scoring."""
    from plr.model import Encoder, load_tokenizer
    enc = Encoder(cfg, load_tokenizer(cfg))
    out = []
    for r in rows:
        coded = [enc.encode(r["prompt"], y) for y in r["responses"]]
        out.append([len(ids) - start for ids, start in coded])
    return np.array(out)


def load_scores(args, beta):
    """Return {(user, method): log pi_theta} and {user: log pi_ref}."""
    policy, reference = {}, {}
    if args.rewards:
        ref = np.load(args.reference)
        reference[args.user] = ref
        for path in sorted(args.rewards.glob("*_test_reward.npy")):
            policy[args.user, path.name.removesuffix("_test_reward.npy")] = np.load(path) / beta + ref
    for folder in args.panel or []:
        ref = np.load(folder / "reference.npy")
        for path in sorted(folder.glob("*.npy")):
            match = re.fullmatch(r"(\d+)_(\w+)", path.stem)
            if not match:
                continue
            user = int(match[1])
            if user in reference and not np.array_equal(reference[user], ref):
                raise ValueError(f"{folder} uses a different reference for user {user}")
            reference[user] = ref
            policy[user, match[2]] = np.load(path)
    if not policy:
        raise ValueError("No saved scores found")
    return policy, reference


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/contested.json"))
    ap.add_argument("--rewards", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--user", type=int, default=100)
    ap.add_argument("--panel", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if bool(args.rewards) != bool(args.reference) or not (args.rewards or args.panel):
        ap.error("Give --rewards with --reference, or --panel")
    cfg = load_config(args.config)
    data = ROOT / cfg["out_dir"] / "data"
    stats = load_json(data / "stats.json")
    W = np.load(data / "user_weights.npy")
    z = np.load(data / "test_z_scores.npy")
    n_pool = stats["n_pool_users"]
    population = W[:n_pool].mean(0)
    policy, reference = load_scores(args, cfg["beta"])
    n_tokens = token_counts(cfg, load_jsonl(data / "test.jsonl"))
    # pi_ref does not depend on the user, so base and shorter are reported for every target user.
    shared = next(iter(reference.values()))
    for user in stats["target_users"]:
        reference.setdefault(user, shared)
    masks = {u: eval_pair_mask(cfg, z, W, u, n_pool) for u in reference}

    def score(user, s):
        s = np.asarray(s, dtype=float)
        if s.shape != z.shape[:2] or not np.isfinite(s).all():
            raise ValueError(f"Bad scores for user {user}")
        return accuracy(s, z, W[user], population, cfg["tie_margin"], masks[user])["acc_all"]

    rows = []
    for user, ref in sorted(reference.items()):
        rows.append(dict(user=user, method="shorter", ll_sum=score(user, -n_tokens)))
        rows.append(dict(user=user, method="base", implicit=score(user, np.zeros_like(ref)),
                         ll_sum=score(user, ref), ll_mean=score(user, ref / n_tokens)))
    for (user, method), pol in policy.items():
        rows.append(dict(user=user, method=method,
                         implicit=score(user, cfg["beta"] * (pol - reference[user])),
                         ll_sum=score(user, pol), ll_mean=score(user, pol / n_tokens)))
    table = pd.DataFrame(rows, columns=["user", "method", "implicit", "ll_sum", "ll_mean"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    summary = table.groupby("method", sort=False)[["implicit", "ll_sum", "ll_mean"]].mean().round(4)
    summary.insert(0, "users", table.groupby("method").size())
    print(summary)


if __name__ == "__main__":
    main()
