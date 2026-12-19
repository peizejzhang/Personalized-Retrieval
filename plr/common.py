import json
import os
import random
import time
from contextlib import contextmanager

import numpy as np

RM_NAMES = [
    "gemma_2b", "gemma_7b", "mistral_raft", "mistral_ray", "mistral_weqweasdas",
    "llama3_sfairx", "oasst_deberta_v3", "beaver_7b", "oasst_pythia_7b", "oasst_pythia_1b",
]
N_RESP = 8


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = json.load(f)
    for kv in overrides or []:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        cfg[k] = v
    return cfg


def out_dir(cfg, *parts):
    p = os.path.join(cfg["out_dir"], *parts)
    os.makedirs(p, exist_ok=True)
    return p


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def save_jsonl(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@contextmanager
def timer(store, key):
    """Wall-clock timer; synchronizes CUDA or MPS so GPU work is counted."""
    def sync():
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elif torch.backends.mps.is_available():
                torch.mps.synchronize()
        except ImportError:
            pass
    sync()
    t = time.perf_counter()
    yield
    sync()
    store[key] = store.get(key, 0.0) + time.perf_counter() - t


def emb_name(cfg):
    """'emb' = E([x;y]) differences (prompt+response); 'emb_y' = E(y) differences (responses only, used here)."""
    return "emb" if cfg.get("emb_variant", "xy") == "xy" else "emb_y"


def tagged(cfg, name):
    """Directory name for selections/results of a retrieval-rule version, e.g. results_v2."""
    out = f"{name}_{cfg['tag']}" if cfg.get("tag") else name
    # first target (index 0) keeps the original directory names
    if name == "results" and cfg.get("train_seed", cfg["seed"]) != cfg["seed"]:
        out += f"_seed{cfg['train_seed']}"
    return out + (f"_t{cfg['target_user_index']}" if cfg.get("target_user_index", 0) else "")
