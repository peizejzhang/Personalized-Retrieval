# Held-out DPO results for all ten reserved users

Each synthetic user contributes equally to the averages. The first three users
are included once. Training used Qwen2.5-1.5B-Instruct, LoRA-DPO, seed 0 and
three epochs. Own used 19 or 20 preference pairs. Each other method added 500
pairs from the same pool of 9,040. Evaluation used 1,000 held-out prompts with
the contested-pair filter and user-specific near-tie exclusion.

| Method | Retrieval agreement | Test accuracy | Change vs Own (pp) | Users above Own |
| --- | ---: | ---: | ---: | ---: |
| Own | N/A | 55.33% | Baseline | N/A |
| Random | 51.56% | 52.71% | -2.62 | 4/10 |
| Mean | 63.10% | 57.96% | +2.64 | 6/10 |
| MaxSim | 61.60% | 58.80% | +3.47 | 8/10 |
| Embedding User | 59.48% | 58.86% | +3.53 | 8/10 |

Differences use unrounded scores. Embedding User beat MaxSim for seven users,
but the mean gap was only 0.057 percentage points. For user 107, Embedding User
selected records from six users and achieved 43.22% test accuracy. MaxSim
selected from 99 and achieved 54.38%. Own reached 53.65%. This example warrants
a controlled diversity experiment before drawing causal conclusions.

## Does agreement track accuracy?

Within users, agreement and test accuracy ranked retrieval methods in the same
order for 48 of 60 comparisons. The mean within-user Spearman correlation was
0.68. Own was excluded because it has no retrieved labels. The six comparisons
per user share methods and test prompts. Across users, Mean had the highest
average retrieval agreement but lower average accuracy than either MaxSim or
Embedding User.

## Uncertainty and verification

The exploratory 95% paired bootstrap interval for Embedding User minus MaxSim
was -3.21 to +2.74 percentage points. We resampled ten users with replacement
10,000 times (seed 0), keeping methods paired. The intervals condition on one
training seed and one pool, with no adjustment for multiple comparisons.

- [Scores and diversity](scores.csv)
- [Within-user comparisons](within_user.csv)
- [Paired bootstrap estimates](paired.csv)
- [Runtime settings](settings.json) include inherited method defaults. The score
  table identifies the five executed methods.

Both the cluster and local checks verified 50 results. To verify a downloaded
export, run `python scripts/check_dpo_scores.py --run-dir runs/cluster-374078-ten`
with the regenerated contested split and saved score arrays. Rebuild the
intervals from the published CSV with `python scripts/summarize_ten_users.py`.
