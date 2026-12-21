"""Compute target gradients or one pool shard with the same shared projection."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plr.common import load_json, load_jsonl, save_json, set_seed
from plr.model import add_lora, load_base, load_tokenizer
from plr.represent import grad_records


def main(part):
    cfg = load_json(ROOT / "configs/contested.json")
    set_seed(cfg["seed"])
    base = ROOT / cfg["out_dir"]
    data, reps = base / "data", base / "reps"
    if part == "queries":
        users = load_json(data / "stats.json")["target_users"]
        records = [r for u in users for r in load_jsonl(data / f"own_user{u}.jsonl")]
    else:
        pool = load_jsonl(data / "pool.jsonl")
        records = [pool[i] for i in np.array_split(np.arange(len(pool)), 4)[int(part)]]
    dest = reps / f"gradient_{part}.npy"
    if dest.exists():
        if np.load(dest).shape != (len(records), cfg["proj_dim"]):
            raise ValueError(dest)
        return
    model = add_lora(cfg, load_base(cfg), str(reps / "warmup_adapter"))
    if any(not torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
        raise ValueError("Invalid warmup weights")
    timing = {}
    vecs, dim = grad_records(cfg, model, load_tokenizer(cfg), records, timing)
    timing.update(rows=len(records), parameters=dim, bad_rows=int((~np.isfinite(vecs).all(1)).sum()))
    save_json(timing, dest.with_suffix(".json"))
    tmp = dest.with_suffix(".tmp.npy")
    np.save(tmp, vecs)
    tmp.replace(dest)
    print("FEATURES COMPLETE", part, timing)


if __name__ == "__main__":
    main(sys.argv[1])
