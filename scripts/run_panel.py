"""Run matched training seeds for a fixed pool and reserved target users."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plr.common import tagged


def run(script, config, *args):
    subprocess.run([sys.executable, f"scripts/{script}.py", "--config", config, *args],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--targets", nargs="+", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    config = args.config.resolve()
    cfg = json.loads(config.read_text())
    methods = args.methods or cfg["methods"]
    for values, valid in [(args.targets, range(cfg["n_target_users_reserved"])),
                          (args.seeds, range(2**32)), (methods, cfg["methods"])]:
        if len(set(values)) != len(values) or any(v not in valid for v in values):
            parser.error(f"Invalid or duplicate entries: {values}")
    if "own" not in methods:
        parser.error("Include own for paired comparisons")
    folder = ROOT / cfg["out_dir"]
    manifest = folder / "panel_config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        parser.error("Configuration changed. Use a fresh out_dir for this experiment.")
    if not args.report_only:
        folder.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            manifest.write_text(json.dumps(cfg, indent=2) + "\n")
        run("build_data", config, "--skip-existing")
    users = json.loads((folder / "data/stats.json").read_text())["target_users"]
    records = []
    for i in args.targets:
        target = f"target_user_index={i}"
        if not args.report_only:
            run("prepare", config, target)
        for seed in args.seeds:
            settings = dict(cfg, target_user_index=i, train_seed=seed)
            results = folder / tagged(settings, "results")
            row = dict(target_user=users[i], train_seed=seed)
            for method in methods:
                path = results / f"{method}.json"
                if not path.exists() and not args.report_only:
                    run("train_eval", config, "--method", method, target, f"train_seed={seed}")
                r = json.loads(path.read_text())
                if (r["target_user"] != users[i] or r["method"] != method
                        or r.get("train_seed", cfg["seed"]) != seed
                        or r.get("data_seed", cfg["seed"]) != cfg["seed"]
                        or r["emb_variant"] != cfg.get("emb_variant", "xy")
                        or r["sample_rule"] != cfg.get("sample_rule", "max")
                        or r["model"] != cfg["model_name"] or r["K"] != cfg["K"]
                        or r.get("n_nonfinite_test_scores") or not 0 <= r["acc_all"] <= 1):
                    raise ValueError(f"Incompatible or invalid result: {path}")
                row[method] = r["acc_all"]
            records.append(row)
    report = folder / "panel.csv"
    with report.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for m in methods:
        scores = [statistics.mean(r[m] for r in records if r["target_user"] == users[i])
                  for i in args.targets]
        delta = statistics.mean(r[m] - r["own"] for r in records)
        sd = statistics.stdev(scores) if len(scores) > 1 else math.nan
        print(f"{m}: mean={statistics.mean(scores):.4f} user_sd={sd:.4f} vs_own={100*delta:+.2f} pp")


if __name__ == "__main__":
    main()
