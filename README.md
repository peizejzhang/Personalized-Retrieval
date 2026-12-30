# Preference-aware retrieval for personalized DPO

When a user has only 19–20 preference pairs, which examples should we borrow from other users? We compare eight ways to train Qwen2.5-1.5B-Instruct with LoRA and direct preference optimization (DPO) on [PersonalLLM](https://huggingface.co/datasets/namkoong-lab/PersonalLLM).

**Gradient User reached 59.83% mean held-out accuracy**, 4.50 percentage points above training on the user's own pairs. Random borrowing lowered the mean by 2.62 points. The lead over Embedding User was less clear. Gradient User won for five of ten users, with a paired 95% interval of −2.61 to +4.53 points for the mean difference.

## How the comparison works

1. Generate 100 source users and ten held-out target users by weighting ten reward models. Keep contested pairs where at least 30% of source users take the minority side.
2. For each target, use their own pairs to rank source users or individual examples from a pool of 9,040 pairs. Each borrowing method adds 500 pairs with the original source labels.
3. Train for three epochs and score held-out pairs from 1,000 test prompts using the model's implicit reward. Average accuracy equally across users 100–109.

Agreement measures how often the target would choose the same response as the source on borrowed pairs. Accuracy measures the trained model's choices on the test set. All results below use seed 0. The intervals across synthetic users do not capture variation across training seeds.

| Training data or retrieval rule | Agreement | Test accuracy |
|---|---:|---:|
| Own pairs only | — | 55.33% |
| Random | 51.56% | 52.71% |
| Embedding User | 59.48% | 58.86% |
| Mean | 63.10% | 57.96% |
| MaxSim | 61.60% | 58.80% |
| Gradient User | 69.34% | 59.83% |
| Gradient Sample | 66.86% | 58.78% |
| Two-stage | 68.14% | 59.50% |

[Per-user scores](analysis/gradient_100_109_seed0/scores.csv) · [Paired comparisons](analysis/gradient_100_109_seed0/README.md) · [All studies](analysis/README.md)

## What drives the results?

- **Label quality.** Holding the 500 borrowed pairs fixed and randomly flipping target labels raised mean accuracy from 53.18% at 50% agreement to 64.02% at 100% agreement as flips were removed. Real users can disagree systematically, so the curve is a controlled comparison. [Protocol and 60 runs](experiments/label_agreement/analysis/label_agreement/README.md)
- **Candidate count.** Filtering to 20 source users left about 1,806 pairs to rerank by gradient similarity. This recovered 24.42% of the global top 500 and yielded 59.50% accuracy. [Six shortlist sizes](analysis/shortlist/README.md)
- **Compute cost.** Across ten targets, optimized Gradient Sample and cached Two-stage reduced pool gradient GPU time by 25.55% and 39.70%, respectively. Mean accuracy changed by +0.13 and −0.21 points. [Timing and matched reruns](analysis/gradient_cost/README.md)
- **Additional baselines.** Compare [linear reward models](analysis/linear_baseline/README.md) and [policy log-likelihood scoring for user 100](analysis/policy_loglik_user100/README.md).

![Mean held-out accuracy by controlled label agreement with retrieval methods overlaid](experiments/label_agreement/analysis/label_agreement/fig_curve.png)

## Reproduce the experiments

From the repository root, in a fresh Python environment, run the offline tests first.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

For a small end-to-end run with model and dataset downloads, run `bash run_local.sh configs/smoke.json`. Smoke scores only check the pipeline.

- [Reproduction guide](REPRODUCTION.md#local-verification-and-repeated-training) covers the archived user 100 results, local checks and the ten-user Slurm workflow. Its earlier sections document the original single-user study.
- [Controlled label experiment](experiments/label_agreement/README.md) uses its own training scripts and working directory.
- [Analysis index](analysis/README.md) links the pilot, intermediate panels, ablations and downloadable tables. The 80 evaluations above include the earlier five-method panel.
