"""Matched DPO evaluation of response-only retrieval on the contested split."""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plr import dpo, retrieve
from plr.common import load_json, load_jsonl, save_json, set_seed
from plr.evaluate import accuracy, eval_pair_mask, score_responses
from plr.model import add_lora, load_base, load_tokenizer, device


GRADIENT_METHODS = ("grad_user", "grad_sample", "two_stage")


def gradient_selections(cfg, owners, vectors, q, gradients, gq):
    """Use a common gradient space and the original mean scoring rule."""
    k = cfg["K"]
    if not retrieve.finite_rows(gq).any():
        raise ValueError("No finite target gradients")
    selections = {
        "grad_user": retrieve.user_level(gradients, owners, gq, k,
                                         np.random.default_rng(cfg["seed"] + 3))[0],
        "grad_sample": retrieve.sample_level_mean(gradients, gq, k)[0],
        "two_stage": retrieve.two_stage(vectors, q, gradients, gq, owners, k,
                                        cfg["two_stage_users"], rule="mean")[0],
    }
    for name, ids in selections.items():
        if len(set(ids)) != k:
            raise ValueError(f"Insufficient candidates for {name}")
        # User-level retrieval scores whole users, then takes their original records.
        if name != "grad_user" and not retrieve.finite_rows(gradients[ids]).all():
            raise ValueError(f"Nonfinite sample selected for {name}")
    return selections


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def score(cfg, model, tok, rows, path, adapter):
    output = np.full((len(rows), 8), np.nan)
    if path.exists():
        output = np.load(path)
    for start in range(0, len(rows), 16):
        block = rows[start:start+16]
        part = output[start:start+len(block)]
        if np.isfinite(part).all():
            continue
        part[:] = score_responses(cfg, model, tok, block, use_adapter=adapter)
        if not np.isfinite(part).all():
            raise ValueError(f"Nonfinite scores in {path}")
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, output)
        tmp.replace(path)
        log(path.name, start + len(block), "/", len(rows))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--users", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--methods", nargs="+", default=["own", "random", "mean", "maxsim", "emb_user"],
                        choices=["own", "random", "mean", "maxsim", "emb_user", *GRADIENT_METHODS])
    parser.add_argument("--cost-work", type=Path, help="Original gradient panel for a diagnostic rerun")
    parser.add_argument("--shortlist", type=int, choices=(10, 40, 60, 80))
    args = parser.parse_args()
    if args.shortlist and (args.pilot or args.cost_work or args.methods != ["two_stage"]):
        parser.error("--shortlist requires full-size --methods two_stage")
    if args.cost_work and (args.pilot or len(args.users) != 1 or len(args.methods) != 1
                           or args.methods[0] not in ("grad_sample", "two_stage")):
        parser.error("Select one full-size user and one sample-scoring method")
    cfg = load_json(ROOT / "configs/contested.json")
    base = (args.cost_work or ROOT) / cfg["out_dir"]
    data, reps = base / "data", base / "reps"
    cfg.update(micro_pairs=1, mps_bf16=True, eval_batch=2)
    if args.pilot:
        small = load_json(ROOT / "configs/smoke.json")
        for key in ["model_name", "max_prompt_len", "max_resp_len", "eval_batch",
                    "micro_pairs", "epochs", "grad_checkpointing"]:
            cfg[key] = small[key]
        cfg.update(K=32, test_prompt_limit=32, mps_bf16=False)
    out = ROOT / "runs" / ("dpo_pilot" if args.pilot else "dpo_full")
    if args.cost_work:
        out = args.cost_work / "runs/dpo_direction"
    if args.shortlist:
        out = ROOT / "runs" / f"shortlist_{args.shortlist}"
    out.mkdir(exist_ok=True)
    manifest = out / "settings.json"
    settings = dict(cfg, device=device())
    if args.cost_work or args.shortlist:
        previous = (args.cost_work or ROOT) / "runs/dpo_full"
        if settings != load_json(previous / "settings.json"):
            raise ValueError("DPO settings differ from baseline")
        reference = previous / "reference.npy"
        if not np.isfinite(np.load(reference)).all():
            raise ValueError("Invalid baseline reference")
        try:
            (out / "reference.npy").symlink_to(reference.resolve())
        except FileExistsError:
            if (out / "reference.npy").resolve() != reference.resolve():
                raise ValueError("Unexpected diagnostic reference")
    if args.shortlist:
        cfg["two_stage_users"] = settings["two_stage_users"] = args.shortlist
    if manifest.exists() and load_json(manifest) != settings:
        raise ValueError("Incompatible run settings")
    if not manifest.exists():
        import os
        temp_manifest = out / f".settings-{os.getpid()}-{time.time_ns()}.tmp"
        save_json(settings, temp_manifest)
        temp_manifest.replace(manifest)
    k, seed = cfg["K"], cfg["seed"]
    targets = load_json(data / "stats.json")["target_users"]
    if not set(args.users) <= set(targets):
        parser.error("Unknown target user")
    pool = load_jsonl(data / "pool.jsonl")
    owners = np.array([r["user"] for r in pool])
    own = {u: load_jsonl(data / f"own_user{u}.jsonl") for u in targets}
    vectors = np.load(reps / "emb_y_pool.npy")
    queries = np.load(reps / "emb_y_panel.npy")
    sizes = [len(own[u]) for u in targets]
    if len(queries) != sum(sizes) or len(vectors) != len(pool):
        raise ValueError("Invalid embeddings")
    queries = dict(zip(targets, np.split(queries, np.cumsum(sizes)[:-1])))
    use_grad = not args.cost_work and bool(set(args.methods).intersection(GRADIENT_METHODS))
    if use_grad:
        if args.pilot:
            parser.error("Gradient shards belong to the full model")
        gradients = np.concatenate([np.load(reps / f"gradient_{i}.npy") for i in range(4)])
        gq = np.load(reps / "gradient_queries.npy")
        if gradients.shape != (len(pool), cfg["proj_dim"]) or gq.shape != (sum(sizes), cfg["proj_dim"]):
            raise ValueError("Gradient feature shape mismatch")
        grad_queries = dict(zip(targets, np.split(gq, np.cumsum(sizes)[:-1])))
    weights = np.load(data / "user_weights.npy")
    z = np.load(data / "train_z_scores.npy")
    diffs = np.stack([z[r["prompt_row"], r["chosen_idx"]] -
                      z[r["prompt_row"], r["rejected_idx"]] for r in pool])
    test = load_jsonl(data / "test.jsonl")[:cfg["test_prompt_limit"]]
    ztest = np.load(data / "test_z_scores.npy")[:len(test)]
    tok = load_tokenizer(cfg)
    log(out.name, device(), cfg["model_name"], len(test), "test prompts")
    for user in args.users:
        q = queries[user]
        selections = dict(own=[], random=np.random.default_rng(seed+2).choice(len(pool), k, replace=False),
                          emb_user=retrieve.user_level(vectors, owners, q, k, np.random.default_rng(seed+3))[0],
                          mean=retrieve.sample_level_mean(vectors, q, k)[0],
                          maxsim=retrieve.sample_level(vectors, q, k)[0])
        if use_grad:
            selections.update(gradient_selections(cfg, owners, vectors, q, gradients, grad_queries[user]))
        if args.cost_work:
            from cost_selection import validated_selection
            method = args.methods[0]
            ids = validated_selection(cfg, args.cost_work, user, method)
            baseline = load_json(previous / f"{user}_{method}.json")
            if np.array_equal(ids, baseline["pool_indices"]):
                log("Identical training order. Reuse baseline accuracy", baseline["acc_all"])
                continue
            selections[method] = ids
        mask = eval_pair_mask(cfg, ztest, weights, user, cfg["n_pool_users"])
        for method in args.methods:
            name = f"{user}_{method}"
            record = out / f"{name}.json"
            if record.exists():
                continue
            ids = selections[method]
            if method != "own" and (len(ids) != k or len(set(ids)) != k):
                raise ValueError("Incomplete selection")
            log(name, "starting")
            set_seed(seed)
            saved = out / f"{name}_adapter"
            if not args.pilot and user == 100 and method == "own" and device() == "mps":
                prior = ROOT / "runs/mps_own_user100"
                if prior.exists():
                    old = load_json(prior / "training_config.json")
                    if any(old[key] != cfg[key] for key in old if key != "eval_batch"):
                        raise ValueError("Adapter training settings differ")
                    saved = prior
            if (saved / "training_config.json").exists():
                model = add_lora(cfg, load_base(cfg), str(saved), trainable=False)
            else:
                model = add_lora(cfg, load_base(cfg))
                hist = dpo.train(cfg, model, tok, own[user] + [pool[i] for i in ids], seed, log=log)
                if hist[-1]["skipped"]:
                    raise RuntimeError("Training skipped updates")
                model.save_pretrained(saved)
                save_json(hist, saved / "history.json")
                save_json(cfg, saved / "training_config.json")
            ref = score(cfg, model, tok, test, out / "reference.npy", False)
            policy = score(cfg, model, tok, test, out / f"{name}.npy", True)
            metrics = accuracy(cfg["beta"]*(policy-ref), ztest, weights[user],
                               weights[:cfg["n_pool_users"]].mean(0), cfg["tie_margin"], mask)
            metrics.update(target_user=user, method=method,
                           agreement=float((diffs[ids] @ weights[user] > 0).mean()) if len(ids) else None,
                           pool_indices=list(map(int, ids)))
            tmp = record.with_suffix(".tmp")
            save_json(metrics, tmp)
            tmp.replace(record)
            log(name, "accuracy", metrics["acc_all"])
            del model
            gc.collect()
            if device() == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
