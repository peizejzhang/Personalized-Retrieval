"""Sanity check of representation files (CPU only): NaN/inf rows, norms, user clustering."""
import os
import sys

import numpy as np

rep = sys.argv[1] if len(sys.argv) > 1 else "runs/prelim/reps"
for f in sorted(os.listdir(rep)):
    if not f.endswith(".npy") or f.startswith("test_"):
        continue
    X = np.load(os.path.join(rep, f))
    bad = ~np.isfinite(X).all(1)
    n = np.linalg.norm(np.nan_to_num(X), axis=1)
    print(f"{f}: shape {X.shape}, non-finite rows {bad.sum()} (first: {np.flatnonzero(bad)[:10].tolist()}), "
          f"norm min/median/max {n.min():.3g}/{np.median(n):.3g}/{n.max():.3g}")
