"""Step 4 (CPU): collect results + costs into results table (markdown + csv)."""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr.common import emb_name, tagged, load_config, load_json, out_dir  # noqa: E402


def f(x, nd=3):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    res, rep = out_dir(cfg, tagged(cfg, "results")), out_dir(cfg, "reps")
    base_res = out_dir(cfg, "results")  # methods not rerun for this tag are taken from here
    E = emb_name(cfg)
    stats = load_json(os.path.join(out_dir(cfg, "data"), "stats.json"))
    tgt = stats["target_users"][cfg.get("target_user_index", 0)]
    qp = os.path.join(rep, f"query_cost_user{tgt}.json")
    qcost = load_json(qp) if os.path.exists(qp) else {}

    def qb(key):
        return qcost.get(key, cost.get(key, {}).get("query_build_s"))
    cost = load_json(os.path.join(rep, "offline_cost.json"))
    rows = []
    for m in cfg["methods"]:
        p = os.path.join(res, f"{m}.json")
        src = cfg.get("tag") or "v1"
        if not os.path.exists(p) and m in cfg.get("reuse_from_v1", []) and not cfg.get("target_user_index", 0):
            p, src = os.path.join(base_res, f"{m}.json"), "v1"
        if not os.path.exists(p):
            rows.append(dict(method=m, status="missing"))
            continue
        r = load_json(p)
        acc = r["implicit_reward"] if m == "base" else r
        si = r.get("selection_info", {})
        rep_kind = E if m.startswith("emb") else "grad" if m.startswith("grad") or m == "two_stage" else None
        c = dict(cost.get(rep_kind, {}), query_build_s=qb(rep_kind)) if rep_kind else {}
        if m == "two_stage":
            c = dict(offline_build_s=cost[E]["offline_build_s"] + cost["grad"]["offline_build_s"],
                     storage_bytes_fp32=cost[E]["storage_bytes_fp32"] + cost["grad"]["storage_bytes_fp32"],
                     query_build_s=(qb(E) or 0) + (qb("grad") or 0))
        rows.append(dict(
            method=m, status="ok", src=src,
            acc_all=acc["acc_all"], acc_non_tie=acc["acc_non_tie"], acc_disagree=acc["acc_disagree"],
            acc_agree=acc["acc_agree"],
            sel_label_agree=si.get("target_label_agreement"), sel_contested=si.get("frac_contested"),
            sel_contested_agree=si.get("contested_label_agreement"), sel_owner_cos=si.get("mean_owner_weight_cos"),
            sel_users=si.get("n_distinct_users"),
            offline_build_s=c.get("offline_build_s"), storage_MB=(c.get("storage_bytes_fp32") or 0) / 1e6 if c else None,
            query_build_s=c.get("query_build_s"),
            comparisons=si.get("comparisons"), retrieval_ms=(si["latency_s"] * 1e3) if "latency_s" in si else None,
            train_s=r.get("train_s"),
        ))
        if m == "base":
            rows[-1]["note"] = (f"implicit reward = 0 (chance). base log-lik ranking: sum {r['base_logprob_sum']['acc_all']:.3f}, "
                                f"mean {r['base_logprob_mean']['acc_all']:.3f}")
    keys = ["method", "src", "acc_all", "acc_non_tie", "acc_disagree", "acc_agree", "sel_label_agree", "sel_contested", "sel_contested_agree", "sel_owner_cos",
            "sel_users", "offline_build_s", "storage_MB", "query_build_s", "comparisons", "retrieval_ms", "train_s", "note"]
    with open(os.path.join(res, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys + ["status"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        lines.append("| " + " | ".join(f(r.get(k)) for k in keys) + " |")
    md = "\n".join(lines)
    md = f"Target user {tgt} (index {cfg.get('target_user_index', 0)}), tag {cfg.get('tag') or 'v1'}\n\n" + md
    md += f"\n\nOffline cost detail: {cost}\nQuery cost: {qcost}\n"
    with open(os.path.join(res, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
