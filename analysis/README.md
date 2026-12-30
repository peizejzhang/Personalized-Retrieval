# Experiment results

- [Shortlist sizes](shortlist/README.md) compare retrieval recall, agreement and accuracy.
- [Gradient cost](gradient_cost/README.md) reports timing and accuracy for matched reruns.
- [Controlled agreement](../experiments/label_agreement/README.md) includes 60 runs with fixed borrowed pairs.

- [Eight-method comparison](gradient_100_109_seed0/README.md) covers all 80 verified evaluations, including the 50 below.

- [Ten-user DPO evaluation](dpo_100_109_seed0/README.md) includes all 50 verified results.
- [Three-user DPO evaluation](dpo_100_102_seed0/README.md) covers the 1.5B model and five methods.
- [Pilot evaluation](dpo_pilot/README.md) covers the smaller 0.5B pipeline check.
- [Linear and training-free baselines](linear_baseline/README.md) for the same ten users.
- [Policy log-likelihood metric](policy_loglik_user100/README.md) for user 100.
- The sections below cover the archived user 100 run and ten-user retrieval diagnostics.

## Archived run for user 100

The regenerated split matches the archived statistics. The target has 19 training
pairs and 3,222 eligible test comparisons. The nine archived methods match the
recomputed overall, non-tie, disagreement and agreement accuracies.

[Paired differences](user100_prompt_bootstrap.csv) use the same resampled test
prompts for every method. Each of 10,000 draws samples 1,000 prompts with replacement
(seed 0), retains all eligible pairs per sampled prompt and divides the difference
in correct counts by the total sampled pair count. A predicted tie earns half a point.
The bounds are the 2.5th and 97.5th percentiles in percentage points.

Two-stage exceeds own by 3.35 points (95% interval 1.19 to 5.58). Its advantage
over gradient user retrieval is less clear (1.12 points, interval -0.24 to 2.48).
These exploratory intervals are conditional on this user, training run and test
distribution. They do not account for multiple comparisons, model selection,
training variability or differences between users.

## Retrieval agreement across ten reserved users

[User-level results](agreement_y.csv) use 19 or 20 query pairs per user,
9,040 pool pairs and 500 selections. We encoded responses with BAAI/bge-small-en-v1.5
on Apple MPS (batch 16, 512 tokens). The original user 100 agreement rates were
recovered for random (51.2%), user-level (63.4%) and mean (62.2%) retrieval.

| Rule | Mean agreement | Users above expected random agreement |
| --- | ---: | ---: |
| Uniform draw, exact expectation | 51.49% | N/A |
| Uniform draw, seed 2 | 51.56% | N/A |
| User-level cosine | 59.48% | 7/10 |
| Mean query vector | 63.10% | 8/10 |
| MaxSim | 61.60% | 10/10 |

The exact expectation is the fraction of all pool preferences consistent with
the target, since every record has the same inclusion probability under uniform
sampling without replacement. MaxSim improves on this expectation for every user.
User 107 illustrates the risk of relying on aggregate results. User-level retrieval
reaches 30.8% and mean retrieval reaches 46.4%, below the pool expectation of
47.51%. MaxSim reaches 51.8%.

Run `python scripts/summarize_agreement.py` after generating the agreement file.
[Paired intervals](agreement_y_paired.csv) resample ten users with replacement
10,000 times (seed 0). The 1.50 percentage point difference between mean and
MaxSim has an exploratory 95% percentile interval of -2.04 to 4.88. Keep both
rules for downstream comparisons. These results describe selection quality given
this pool and split. They do not measure fine-tuned model accuracy.
