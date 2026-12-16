"""Cross-target table: one row per (target, method) with accuracy and retrieval diagnostics."""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr.common import load_config, load_json, out_dir, tagged  # noqa: E402
from plr.evaluate import pair_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--targets", default="0-9")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    lo, hi = map(int, a.targets.split("-"))
    dd = out_dir(cfg, "data")
    stats = load_json(os.path.join(dd, "stats.json"))
    W = np.load(os.path.join(dd, "user_weights.npy"))
    z = np.load(os.path.join(dd, "test_z_scores.npy"))
    pop = pair_labels(z, W[: stats["n_pool_users"]].mean(0))
    rows = []
    for k in range(lo, hi + 1):
        c = dict(cfg, target_user_index=k)
        u = stats["target_users"][k]
        dis = float((np.sign(pair_labels(z, W[u])) != np.sign(pop)).mean())
        for m in cfg["methods"]:
            p = os.path.join(out_dir(c, tagged(c, "results")), f"{m}.json")
            if not os.path.exists(p) and k == 0 and m in cfg.get("reuse_from_v1", []):
                p = os.path.join(out_dir(c, "results"), f"{m}.json")
            if not os.path.exists(p):
                continue
            r = load_json(p)
            acc = r["implicit_reward"] if m == "base" else r
            si = r.get("selection_info", {})
            rows.append(dict(index=k, user=u, test_disagree=dis, method=m, acc_all=acc["acc_all"],
                             acc_disagree=acc["acc_disagree"], acc_agree=acc["acc_agree"],
                             sel_label_agree=si.get("target_label_agreement"),
                             sel_contested=si.get("frac_contested"),
                             sel_contested_agree=si.get("contested_label_agreement"),
                             sel_owner_cos=si.get("mean_owner_weight_cos")))
    keys = list(rows[0].keys()) if rows else []
    res = out_dir(cfg, "results_targets")
    with open(os.path.join(res, "all_targets.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # compact pivot: acc_disagree per target x method
    meths = [m for m in cfg["methods"] if any(r["method"] == m for r in rows)]
    lines = ["acc_all / acc_disagree", "", "| target (test_disagree) | " + " | ".join(meths) + " |",
             "|" + "---|" * (len(meths) + 1)]
    for k in sorted({r["index"] for r in rows}):
        rr = {r["method"]: r for r in rows if r["index"] == k}
        d = next(iter(rr.values()))["test_disagree"]
        cells = [f"{rr[m]['acc_all']:.3f} / {rr[m]['acc_disagree']:.3f}" if m in rr else "" for m in meths]
        lines.append(f"| {k} ({d:.2f}) | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    with open(os.path.join(res, "all_targets.md"), "w") as fh:
        fh.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
