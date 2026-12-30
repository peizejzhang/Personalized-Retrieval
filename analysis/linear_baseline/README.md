# Training-free and linear baselines

No GPU is used. Test pairs, labels and retrieved pairs are the same as in the
[ten-user panel](../gradient_100_109_seed0/README.md). The regenerated Random, Mean and
Embedding User selections give the same label agreement as that panel for all ten users.

## Linear reward model on response embeddings

`scripts/linear_baseline.py` fits a logistic regression on E(y+) − E(y−) with the frozen
bge-small encoder. Values are mean accuracies over ten users at C = 1. Across C = 0.1, 1
and 10 every mean moves by at most 1.2 points, except the adapted pool model (2.9). C was not tuned.

| Training pairs | Linear | DPO (seed 0) | DPO − linear (95% interval) |
| --- | ---: | ---: | ---: |
| Own | 54.60% | 55.33% | 0.72 (-1.73 to 3.33) |
| Own + random | 51.38% | 52.71% | 1.33 (-1.13 to 3.54) |
| Own + Embedding User | 56.55% | 58.86% | 2.31 (1.37 to 3.16) |
| Own + Mean | 55.58% | 57.96% | 2.38 (1.27 to 3.64) |
| Own + oracle labels | 60.08% | not run | |
| Pool, shared by all users | 49.36% | not run | |
| Pool, then adapted to own | 49.83% | not run | |

Random pairs hurt and retrieved pairs help for the linear model too, so that pattern
does not depend on DPO. The intervals use 10,000 bootstrap samples of the ten users
and one DPO training seed. bge-small is a small general encoder. A reward-model
encoder may give a stronger linear baseline and has not been tested.

## No training

Mean over the ten users, from [scores.csv](../policy_loglik_user100/scores.csv).

| Rule | Accuracy | Range over users |
| --- | ---: | ---: |
| Base model log-likelihood | 52.22% | 33.87% to 68.47% |
| Base model log-likelihood per token | 51.48% | 43.26% to 61.99% |
| Fewer tokens | 51.48% | 34.59% to 72.43% |

These rules ignore the user, so their accuracy depends on whether a user happens to
share the model's bias. Because of that spread, the 7.6 point advantage of Gradient User
over base log-likelihood is not resolved with ten users (interval -0.5 to 16.8).
