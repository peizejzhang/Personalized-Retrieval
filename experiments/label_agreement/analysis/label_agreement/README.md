# Label agreement and test accuracy, controlled

Slurm job 382571, 2026-12-23: 10 target users (100-109) x 6 agreement levels, one training run each, seed 0.
For each user the 500 borrowed pairs are fixed (random pool pairs, the same as the `oracle` method). They are
labelled with the target's true preference, then a nested random subset is flipped. The user's own 19-20 pairs
keep their true labels. All other settings follow `configs/contested.json`.

| Label agreement | 50% | 60% | 70% | 80% | 90% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean test accuracy (%) | 53.18 | 57.28 | 60.33 | 62.54 | 63.59 | 64.02 |
| 95% interval, low | 51.14 | 54.88 | 58.03 | 59.81 | 60.97 | 61.41 |
| 95% interval, high | 55.51 | 60.10 | 62.77 | 65.33 | 66.22 | 66.56 |

Paired change: 80% to 90% +1.05 (0.62 to 1.46); 90% to 100% +0.42 (-0.03 to 1.01).
Intervals are percentile bootstraps over users (10,000 resamples, seed 0).

## Retrieval methods against the curve

Test accuracy of each method (branch experiment/gradient-retrieval, analysis/gradient_100_109_seed0/scores.csv)
minus the user's own curve at that method's label agreement, averaged over the ten users.

| Method | Agreement | Accuracy | Difference from curve (points) | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Random | 51.6 | 52.71 | -1.27 | -5.00 to 1.68 |
| Emb-User | 59.5 | 58.86 | +1.62 | -0.53 to 3.93 |
| Emb-MaxSim | 61.6 | 58.80 | +1.37 | -0.18 to 2.79 |
| Emb-Sample | 63.1 | 57.96 | -0.49 | -2.03 to 0.94 |
| Grad-Sample | 66.9 | 58.78 | -0.57 | -2.95 to 1.44 |
| Two-Stage | 68.1 | 59.50 | -0.26 | -2.42 to 1.98 |
| Grad-User | 69.3 | 59.83 | +0.14 | -1.33 to 1.95 |

The curve is interpolated linearly between levels. In 12 of the 70 user-method cases agreement is below 50%,
where the 50-60% segment is extended.

## Notes

- Comparability: both experiments have identical data statistics (pool, targets, own-pair counts) and the same
  number of test pairs for every user, from the same data code and seed. They differ in micro-batch size
  (1 there, 2 here) and evaluation batch size (2 there, 8 here), which adds small numerical noise.
- Flips here are random. Labels borrowed from real pool users are wrong in systematic ways.
- All 60 accuracies were recomputed from the saved test rewards and match the stored values. No training step was
  skipped and all scores are finite.

## Reproduction

Complete [setup and preparation](../../README.md) first. Stay in `experiments/label_agreement` and activate the environment with `source venv/bin/activate`. Install matplotlib for plotting.

```
bash slurm/run_agreement.sh        # check job, then 60 runs (about 16 minutes each on an RTX A4500)
python scripts/agreement_summary.py --config configs/contested.json
python scripts/agreement_plot.py runs/contested/results_agreement/curve.csv fig_curve.pdf --methods ../../analysis/gradient_100_109_seed0/scores.csv
```

- `scripts/agreement_train.py`: one run (one user, one agreement level). `plr/data.py`: `relabelled_pairs` and `flip_labels`.
- `raw/`: per-run files, `u<user>_a<agreement>.json` (metrics, selected pairs, flipped positions, training
  history) and `..._test_reward.npy` (implicit reward of the 8 responses to each of the 1,000 test prompts).
- `curve.csv`: accuracy, training-pair accuracy and run time per user and level. `fig_curve.pdf` / `.png`: the figure.
