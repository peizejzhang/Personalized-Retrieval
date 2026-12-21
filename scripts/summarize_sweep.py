"""Table of the epochs x learning-rate sweep (results_<tag>_e<E>_lr<LR>/ folders)."""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr.common import load_config, load_json, out_dir, tagged  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    base = out_dir(cfg, tagged(cfg, "results"))
    rows = []
    for f in sorted(glob.glob(base + "_e*_lr*/*.json")):
        r = load_json(f)
        if "epochs" not in r:
            continue
        last = [h for h in r["train_history"] if "acc" in h]
        n_last = max(1, len(last) // r["epochs"])
        rows.append(dict(
            method=r["method"], epochs=r["epochs"], lr=r["lr"],
            train_pair_acc=r.get("train_pair_acc"),
            last_epoch_batch_acc=sum(h["acc"] for h in last[-n_last:]) / n_last if last else None,
            last_epoch_loss=sum(h["loss"] for h in last[-n_last:]) / n_last if last else None,
            acc_all=r["acc_all"], acc_disagree=r["acc_disagree"], acc_agree=r["acc_agree"],
            loglik_sum=r.get("policy_logprob_sum", {}).get("acc_all"),
            loglik_mean=r.get("policy_logprob_mean", {}).get("acc_all"),
            train_min=r["train_s"] / 60))
    rows.sort(key=lambda x: (x["method"], x["epochs"], x["lr"]))
    keys = ["method", "epochs", "lr", "train_pair_acc", "last_epoch_batch_acc", "last_epoch_loss", "acc_all",
            "acc_disagree", "acc_agree", "loglik_sum", "loglik_mean", "train_min"]
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        lines.append("| " + " | ".join(
            ("" if r[k] is None else f"{r[k]:.3g}" if k == "lr" else f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]))
            for k in keys) + " |")
    md = "\n".join(lines)
    with open(base + "_sweep_summary.md", "w") as fh:
        fh.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
