"""Measure a short 1.5B DPO run on actual training pairs without touching test data."""
import argparse
import sys
import time
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from plr import dpo
from plr.common import load_json, load_jsonl, set_seed, save_json
from plr.model import Encoder, add_lora, load_base, load_tokenizer, device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-own", action="store_true", help="Train the full own-only adapter for three epochs")
    args = parser.parse_args()
    if device() != "mps":
        raise RuntimeError("Apple GPU unavailable")
    cfg = load_json(root / "configs/contested.json")
    cfg.update(mps_bf16=True, micro_pairs=1)
    if not args.full_own:
        cfg["epochs"] = 1
    path = root / "runs" / ("mps_own_user100" if args.full_own else "mps_benchmark")
    if args.full_own and path.exists():
        raise FileExistsError(path)
    set_seed(cfg["seed"])
    data = root / cfg["out_dir"] / "data"
    user = load_json(data / "stats.json")["target_users"][0]
    records = load_jsonl(data / f"own_user{user}.jsonl")
    tok = load_tokenizer(cfg)
    enc = Encoder(cfg, tok)

    def length(r):
        return max(len(enc.encode(r["prompt"], r[key])[0]) for key in ("chosen", "rejected"))

    ordered = sorted(records, key=length)
    batch = records if args.full_own else [ordered[len(records)//2], ordered[-1]]
    print("Token lengths:", list(map(length, batch)), flush=True)
    model = add_lora(cfg, load_base(cfg))
    torch.mps.synchronize()
    samples = [torch.mps.driver_allocated_memory()]
    def sample(*args):
        samples.append(torch.mps.driver_allocated_memory())
    handle = model.register_forward_hook(sample)
    start = time.monotonic()
    hist = dpo.train(cfg, model, tok, batch, cfg["seed"])
    torch.mps.synchronize()
    elapsed = time.monotonic() - start
    handle.remove()
    sample()
    if hist[-1]["skipped"]:
        raise RuntimeError("Incomplete optimization step")
    result = dict(model=cfg["model_name"], device=device(), user=user, precision="bf16",
                  lengths=list(map(length, batch)), seconds=elapsed,
                  max_sampled_driver_gib=max(samples)/2**30, history=hist)
    print(result)
    if args.full_own:
        model.save_pretrained(path)
        save_json(cfg, path / "training_config.json")
    save_json(result, path.with_suffix(".json"))


if __name__ == "__main__":
    main()
