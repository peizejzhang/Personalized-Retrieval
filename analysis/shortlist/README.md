# How many source users should pass the embedding filter?

We rank 100 source users by embedding similarity, restrict the 9,040 training
pairs to the first N users and rerank by cosine similarity to the mean target
gradient. Each target receives 500 pairs. Results average users 100–109 equally
at seed 0. [Summary](summary.csv) and [individual results](per_user.csv)
store fractions. Blank cells indicate missing evaluations. Summary accuracy
requires all ten targets.

| N | Mean candidates | Recall@500 | Uniform expected recall | Label agreement | Distinct rows across ten targets | DPO accuracy |
|---:|---:|---:|---:|---:|---:| ---: |
| 10 | 901.4 | 12.44% | 10% | 64.26% | 4,961 | 59.51% |
| 20 | 1,806.3 | 24.42% | 20% | 68.14% | 7,322 | 59.50% |
| 40 | 3,615.9 | 47.06% | 40% | 68.90% | 8,950 | 59.15% |
| 60 | 5,423.7 | 67.14% | 60% | 68.82% | 9,040 | 58.98% |
| 80 | 7,232.7 | 84.80% | 80% | 67.18% | 9,040 | 58.83% |
| 100 | 9,040 | 100% | 100% | 66.86% | 9,040 | 58.78% |

Recall measures overlap with the full Gradient Sample top 500. With fixed
scores and stable ties, every global top-500 pair surviving the filter remains
in the restricted top 500. The replay checks this identity and reproduces the
ordered selections at N=20 and N=100. Under uniform sampling without replacement,
each reference pair's owner survives with probability N/100, giving the
expected recall in the table even with unequal owner sizes.

At N=20, mean agreement is 0.76 percentage points below the highest observed
mean (N=40) for about half the per-target comparisons. Agreement peaks at
N=40 even as recall continues to rise. Only five targets have higher agreement
at N=40 than at N=100. The [original panel](../gradient_100_109_seed0/README.md)
reports 59.50% test accuracy at N=20 and 58.78% at N=100. This comparison
alone cannot isolate a causal effect of recall or establish the optimal N.

Candidate counts measure second-stage comparisons. With an initially empty,
unbounded shared cache, the union counts distinct pool gradients needed across
ten queries. At N=20 the reduction is 19.00% across ten targets and 80.02%
per target without reuse. Neither measure estimates GPU time. The separate
[cost experiment](../gradient_cost/README.md) also changes gradient computation.

All 40 new evaluations passed independent score checks. The six mean
accuracies decrease as the shortlist grows, but only one of ten users
shows a nonincreasing trajectory. N=10 beats N=20 for six users with a
mean difference of +0.009 percentage points (exploratory paired user
bootstrap 95% interval −0.62 to +0.70, 10,000 resamples, NumPy default_rng
seed 0). The interval excludes training-seed variation and does not adjust
for comparing multiple budgets. Treat the two smallest budgets as close
in observed accuracy. N=10 requires 4,961 distinct gradients, compared
with 7,322 at N=20, assuming an initially empty shared cache.

## Reproduction

Run `python scripts/shortlist_ablation.py` from the repository with the original
contested embeddings and downloaded panel. Without gradient arrays this only
recovers recall, counts and metrics for already evaluated selections. To
rebuild all agreements, supply the original gradient shards and queries in
`runs/contested/reps` and pass `--baseline runs/dpo_full` on the training host.
The full replay checks each available DPO selection against the gradient order.

On the same CUDA setup, run the following for each N in 10, 40, 60 and 80
with the original reference and settings in runs/dpo_full.

```bash
python scripts/dpo_panel.py --users {100..109} --methods two_stage --shortlist "$N"
python scripts/check_dpo_scores.py --run-dir "runs/shortlist_$N"
python scripts/shortlist_ablation.py --baseline runs/dpo_full
```

The Slurm variant uses a staged shortlist directory with the configs, plr,
scripts and slurm directories. Run the replay job first, then the train array
(0–39 with concurrency 2), followed by replay and shortlist_verify.sbatch.
