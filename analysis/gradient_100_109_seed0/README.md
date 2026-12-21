# Gradient retrieval across ten users

The panel adds 30 evaluations to the [50 embedding and baseline results](../dpo_100_109_seed0/README.md).
All methods used Qwen2.5-1.5B-Instruct, LoRA-DPO for three epochs, seed 0
and the same test split and reference scores. Each user has equal weight.

| Method | Label agreement | Test accuracy | Change vs Own (pp) | Users above Own |
| --- | ---: | ---: | ---: | ---: |
| Own | N/A | 55.33% | Baseline | N/A |
| Random | 51.56% | 52.71% | -2.62 | 4 |
| Embedding User | 59.48% | 58.86% | +3.53 | 8 |
| Mean | 63.10% | 57.96% | +2.64 | 6 |
| MaxSim | 61.60% | 58.80% | +3.47 | 8 |
| Gradient User | 69.34% | 59.83% | +4.50 | 7 |
| Gradient Sample | 66.86% | 58.78% | +3.45 | 9 |
| Two-stage | 68.14% | 59.50% | +4.17 | 9 |

## Paired comparisons

Gradient User had the highest mean accuracy. Its advantage over Embedding
User was 0.97 percentage points (95% interval -2.61 to 4.53) with wins for
five users. At sample level, Gradient Sample exceeded Mean by 0.81 points
and trailed MaxSim by 0.02 points. These results leave the relative advantage
of gradients over embeddings uncertain.

Two-stage improved on Own for nine users. Its mean accuracy was 0.33 points
below Gradient User. The interval for Gradient User minus Two-stage spans
-1.75 to 2.28 points. Differences use unrounded scores. The exploratory
percentile intervals use 10,000 paired user bootstrap samples (seed 0).
They condition on one training seed and pool, without multiplicity adjustment.

Among the seven retrieval methods, agreement and test accuracy rankings
matched in 172 of 210 within-user comparisons, reversed in 37 and tied in
one. These comparisons share prompts and methods. The mean within-user
Spearman correlation was 0.76.

## Reproduction

A shared warmup used 452 pool pairs. We projected LoRA gradients to 2,048
dimensions. All 9,040 pool and 198 query vectors were finite. Gradient User
ranks users, Gradient Sample ranks individual pairs by similarity to the mean
query vector, and Two-stage reranks pairs from 20 embedding-selected users.
All retrieval methods select 500 pairs by exact search or random sampling.

- [Per-user results](scores.csv), [rank comparisons](within_user.csv) and [paired intervals](paired.csv)
- [Runtime configuration](settings.json). The inherited method list includes legacy defaults. The score table records the eight evaluated methods.
- Rebuild intervals with `python scripts/summarize_ten_users.py --gradients`.
- Verify the combined local export with `python scripts/check_dpo_scores.py --run-dir runs/gradient-374078` after copying the original 50 result JSON and policy arrays into the new export alongside the matching reference and new results.
