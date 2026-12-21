# Held-out DPO accuracy for users 100–102

Embedding User improved on Own for all three users. MaxSim had the highest
accuracy for user 101. Random retrieval reduced accuracy for user 100 and
slightly improved it for users 101 and 102.

| Method | User 100 | User 101 | User 102 | User mean | Change vs Own (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Own | 59.34% | 54.92% | 54.01% | 56.09% | Baseline |
| Random | 54.90% | 55.34% | 54.07% | 54.77% | -1.32 |
| Mean | 58.22% | 60.26% | 57.97% | 58.82% | +2.73 |
| MaxSim | 57.64% | 61.40% | 55.27% | 58.10% | +2.01 |
| Embedding User | 60.92% | 58.54% | 59.71% | 59.72% | +3.63 |

Each user receives equal weight. Changes use unrounded scores. The 1,000
test prompts yielded 3,222, 3,251 and 3,405 eligible pairs respectively.
Accuracy measures whether the DPO implicit reward ranks the preferred
response higher. Tied predictions receive half credit.

## Does selection quality predict accuracy?

We ranked the four retrieval methods within each user by label agreement
and by held-out accuracy. Own has no retrieved pairs and is excluded.
Spearman correlations were 1.00, 0.60 and 1.00 for users 100, 101 and 102.
The rankings agreed in 16 of 18 pairwise comparisons. Both reversals were
for user 101.

- Mean had higher agreement than MaxSim (66.8% vs 64.2%) and lower accuracy
  (60.26% vs 61.40%).
- Random had higher agreement than Embedding User (54.0% vs 50.4%) and
  lower accuracy (55.34% vs 58.54%).

The comparisons share methods and prompts. Three synthetic users and one
training seed provide limited evidence about other users. These reversals
alone cannot establish whether similarity or diversity caused the differences.

## Experiment record

The run used Qwen2.5-1.5B-Instruct on CUDA, LoRA-DPO for three epochs and
seed 0. Own used 19, 20 and 19 pairs respectively. Each retrieval method
added 500 of 9,040 pool pairs. BGE-small-en-v1.5 encoded responses only.
Mean ranks pairs against the mean query vector. MaxSim uses the closest
query pair. Embedding User ranks source users by their mean vectors.

- [Per-user metrics and diversity diagnostics](scores.csv)
- [Within-user correlations and pairwise counts](within_user.csv)
- [Saved runtime settings](settings.json) include inherited defaults for the
  broader experiment. The five rows per user in scores.csv identify the
  methods executed by [the panel runner](../../scripts/dpo_panel.py).
- [Verification script](../../scripts/check_dpo_scores.py) recomputed all 15
  results from saved scores and labels. Raw arrays remain outside Git.

This run has its own Own baseline. The original single-user run and the
0.5B pilot used separate training runs. Gradient and two-stage retrieval
have yet to be evaluated under this three-user configuration.
