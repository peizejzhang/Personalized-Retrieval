# Policy log-likelihood as a second metric, user 100

`scripts/policy_loglik.py` ranks responses by log π_θ(y|x) instead of the DPO implicit
reward β(log π_θ − log π_ref). It recovers log π_θ from the archived scores in `results/`
and the reference scores of that run. The implicit column reproduces the archive.
[scores.csv](scores.csv) also has the base model and response length for all ten users.

| Method | Implicit reward | Log-likelihood | Per token |
| --- | ---: | ---: | ---: |
| Base | 50.00% | 62.79% | 61.14% |
| Own | 58.13% | 62.73% | 61.36% |
| Random | 53.10% | 62.66% | 61.27% |
| Embedding User | 59.78% | 62.69% | 61.27% |
| Embedding Sample | 57.73% | 62.94% | 61.64% |
| Gradient User | 60.37% | 62.94% | 61.20% |
| Gradient Sample | 60.43% | 63.16% | 61.27% |
| Two-stage | 61.48% | 63.50% | 61.48% |
| Oracle | 66.20% | 63.28% | 61.58% |

The log-likelihood metric barely separates the methods. The median gap between two
responses under the base model is 167 nats. Training changes that gap by a median of
0.9 (Own), 5.8 (Oracle) and 22.5 (Two-stage), which reorders 0.2%, 0.9% and 3.3% of
all 28,000 test pairs. The implicit reward removes the base model's contribution and
measures only what training added. It does not show that generated responses improved.
