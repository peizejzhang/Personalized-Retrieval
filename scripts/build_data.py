"""Step 1: build synthetic users, D_pool, D_u* and the test set."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plr import data  # noqa: E402
from plr.common import load_config, out_dir, save_json, save_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    if a.skip_existing and os.path.exists(os.path.join(cfg["out_dir"], "data", "stats.json")):
        print("data already built:", cfg["out_dir"])
        return
    d = data.build(cfg)
    o = out_dir(cfg, "data")
    np.save(os.path.join(o, "user_weights.npy"), d["W"])
    np.save(os.path.join(o, "test_z_scores.npy"), d["z_test"])
    np.save(os.path.join(o, "train_z_scores.npy"), d["z_train"].astype(np.float32))
    save_jsonl(d["pool"], os.path.join(o, "pool.jsonl"))
    for u, recs in d["own"].items():
        save_jsonl(recs, os.path.join(o, f"own_user{u}.jsonl"))
    save_jsonl(d["test"], os.path.join(o, "test.jsonl"))
    tgt = d["target_users"][cfg["target_user_index"]]
    per_user = np.bincount([r["user"] for r in d["pool"]])
    stats = dict(
        n_pool_records=len(d["pool"]), n_pool_users=len(d["pool_users"]),
        records_per_pool_user=[int(per_user.min()), int(per_user.max())],
        target_users=d["target_users"], target_user=tgt,
        n_own=len(d["own"][tgt]), n_test_prompts=len(d["test"]),
        pool_frac_near_tie=float(np.mean([r["margin"] < cfg["tie_margin"] for r in d["pool"]])),
        target_weights=d["W"][tgt].round(3).tolist(),
        n_own_per_target={str(u): len(r) for u, r in d["own"].items()},
        contested_filter=d["filter_stats"],
    )
    if d["filter_stats"]:
        from plr.evaluate import eval_pair_mask
        cnt = {}
        for u in d["target_users"]:
            cnt[str(u)] = int(eval_pair_mask(cfg, d["z_test"], d["W"], u, stats["n_pool_users"]).sum())
        stats["test_pairs_per_target"] = cnt
    save_json(stats, os.path.join(o, "stats.json"))
    print(stats)


if __name__ == "__main__":
    main()
