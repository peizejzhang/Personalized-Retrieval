# Personalized Retrieval

**A Comparative Study of Cross-User Data Retrieval for Personalized LLM Fine-Tuning**

*CSC2508 · [Main results](#main-results) · [Experiment archive](analysis/README.md) · [Reproduction guide](REPRODUCTION.md#local-verification-and-repeated-training)*

A new user has labeled only 19–20 response pairs. Which 500 examples should we borrow from other users? We study two choices on [PersonalLLM](https://huggingface.co/datasets/namkoong-lab/PersonalLLM) — how to represent a preference (text embeddings or training gradients) and what to retrieve (whole user histories or individual records).

**User-Grad achieved the highest mean accuracy at 59.83%**, up 4.50 percentage points over training on the target history alone. Random borrowing lowered accuracy by 2.62 points. User-Grad beat User-Emb for only five of ten targets. The paired 95% interval for their mean difference spanned −2.61 to +4.53 points.

## From user history to personalized model

```mermaid
flowchart LR
    T["Target history<br/>19–20 pairs"] --> R["Rank users or pairs"]
    P["100 source users<br/>9,040 pairs"] --> R
    R --> B["500 selected pairs<br/>original labels"]
    B --> D["LoRA + DPO"]
    T --> D
    D --> E["Test on held-out<br/>contested pairs"]
```

The diagram shows the six similarity-based methods. **Own-Only** (`own`) skips borrowing. **Random** (`random`) samples 500 records uniformly from the pool. Both use the same training procedure as the retrieval methods.

| Representation | Rank source users | Rank individual records |
|---|---|---|
| Response embeddings | User-Emb (`emb_user`) | Sample-Emb (Mean) (`mean`), Sample-Emb (MaxSim) (`maxsim`) |
| DPO gradients | User-Grad (`grad_user`) | Sample-Grad (`grad_sample`) |

- **Embeddings.** Subtract the rejected response's embedding from the chosen response's embedding using frozen BGE-small-en-v1.5. Each record becomes a 384-dimensional vector.
- **Gradients.** Train a shared adapter for one epoch on 452 randomly selected pool records. Compute each record's DPO loss gradient with respect to the LoRA parameters and project it to 2,048 dimensions with a fixed Rademacher projection.
- **Ranking.** User methods compare each source user's mean vector to the target mean by cosine similarity and take records in user rank order until the budget is full. Sample methods compare each record to the target mean. Sample-Emb (MaxSim) instead uses the highest similarity to any single target record.
- **Two-Stage** (`two_stage`) combines the two representations. User-Emb shortlists 20 users, then Sample-Grad reranks their records to select 500.

## Main results

Each row averages ten models, one per target user. **Agreement** measures how often the target would choose the source user's preferred response on borrowed pairs. **Accuracy** measures how often the trained model assigns higher implicit reward to the target's preferred response on held-out pairs. Ties earn half credit. Changes use unrounded accuracies, and wins count targets that improved over Own-Only.

| Method | Agreement | Accuracy | Change vs Own-Only (pp) | Wins |
|---|---:|---:|---:|---:|
| Own-Only | — | 55.33% | — | — |
| Random | 51.56% | 52.71% | −2.62 | 4/10 |
| Sample-Emb (Mean) | 63.10% | 57.96% | +2.64 | 6/10 |
| Sample-Emb (MaxSim) | 61.60% | 58.80% | +3.47 | 8/10 |
| User-Emb | 59.48% | 58.86% | +3.53 | 8/10 |
| User-Grad | **69.34%** | **59.83%** | **+4.50** | 7/10 |
| Sample-Grad | 66.86% | 58.78% | +3.45 | **9/10** |
| Two-Stage | 68.14% | 59.50% | +4.17 | **9/10** |

The averages hide individual differences. User-Emb and Sample-Emb (MaxSim) finished just 0.06 points apart overall. For user 107, User-Emb reached 43.22%, compared with 53.65% for Own-Only and 54.38% for Sample-Emb (MaxSim).

[Per-user scores](analysis/gradient_100_109_seed0/scores.csv) · [Paired comparisons](analysis/gradient_100_109_seed0/README.md) · [All studies](analysis/README.md)

## What drives the results?

- **Label quality.** We fixed 500 borrowed pairs per target and varied how many target labels we randomly flipped. Mean accuracy rose from 53.18% at 50% agreement to 64.02% at 100% agreement. Real users can disagree systematically, so the curve is a controlled comparison. [Protocol and 60 runs](experiments/label_agreement/analysis/label_agreement/README.md)
- **Candidate count.** Filtering to 20 source users left about 1,806 pairs to rerank by gradient similarity. This recovered 24.42% of the global top 500 and yielded 59.50% accuracy. [Six shortlist sizes](analysis/shortlist/README.md)
- **Compute cost.** Across ten targets, optimized Sample-Grad and cached Two-Stage reduced pool gradient GPU time by 25.55% and 39.70%, respectively. Mean accuracy changed by +0.13 and −0.21 points. [Timing and matched reruns](analysis/gradient_cost/README.md)
- **Additional baselines.** Compare [linear reward models](analysis/linear_baseline/README.md) and [policy log-likelihood scoring for user 100](analysis/policy_loglik_user100/README.md).

![Mean held-out accuracy by controlled label agreement with retrieval methods overlaid](experiments/label_agreement/analysis/label_agreement/fig_curve.png)

## Experimental setup and scope

PersonalLLM provides eight responses per prompt and ten reward model scores per response. We standardize each reward model's scores using training statistics and simulate users with weights drawn from a symmetric Dirichlet distribution (α = 0.05). Retrieval sees only labeled records. The simulated weights stay hidden.

**Contested pairs.** Source users abstain when their utility gap is below 0.1. We keep pairs where at least 30% of votes cast favor the minority response. Reserving 20 prompts per target yields 198 usable target records. Of 1,000 test prompts, 985 contain contested pairs. Excluding near-ties for each target leaves 2,929–3,961 test pairs per user.

| Main experiment | Setting |
|---|---|
| Model | Qwen2.5-1.5B-Instruct with a frozen backbone and adapters disabled for reference scores |
| LoRA | Rank 16, alpha 32, dropout 0.05 on query, key, value and output projections |
| Direct preference optimization (DPO) | β = 0.1, learning rate 5e−5, 10% warm-up |
| Training | 3 epochs, effective batch of 16 pairs, prompt/response limits of 256/768 tokens |
| Slurm resources | One RTX A4500 per training job |

For a runtime reference, the [60 controlled runs](experiments/label_agreement/analysis/label_agreement/curve.csv) took a median of 8.9 minutes for training and 5.3 minutes for evaluation per run. The gradient savings above cover only source-pool feature computation.

**Limits.** The results describe contested preferences for ten synthetic targets, one source pool and one training seed (0). We weight users equally. Paired 95% intervals use 10,000 bootstrap resamples of users and do not measure variation across training seeds. The comparisons are exploratory, with no correction for multiple testing.

## Repository guide

| Path | Contents |
|---|---|
| [plr/](plr/) | Data simulation, representations, retrieval, DPO and scoring |
| [configs/](configs/) | Smoke and full experiment configurations |
| [scripts/](scripts/) and [slurm/](slurm/) | Local entry points, cluster jobs and analysis scripts |
| [analysis/](analysis/README.md) | Ten-user scores, confidence intervals, ablations and baselines |
| [results/](results/) | Original single-user reference outputs |
| [experiments/label_agreement/](experiments/label_agreement/README.md) | Separate training pipeline, raw runs and plotting instructions |
| [tests/](tests/) | Offline checks for metrics, panels and gradient cost |

## Reproduce the experiments

From the repository root, in a fresh Python environment, run the offline tests first.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

For a small end-to-end run with model and dataset downloads, run `bash run_local.sh configs/smoke.json`. Smoke scores only check the pipeline.

For the **80-run comparison**, follow the [initial DPO runs](REPRODUCTION.md#short-slurm-jobs-for-the-three-user-dpo-experiment), [ten-user extension](REPRODUCTION.md#extend-a-verified-panel-to-all-ten-users) and [gradient runs](REPRODUCTION.md#gradient-and-two-stage-extension) in order. The [recorded settings](analysis/gradient_100_109_seed0/settings.json) use `micro_pairs=1` and `eval_batch=2`. The [default config](configs/contested.json) uses 2 and 8. Use the method IDs in the [score table](analysis/gradient_100_109_seed0/scores.csv) to identify the eight reported methods.

- [Reproduction guide](REPRODUCTION.md#local-verification-and-repeated-training) covers the archived user 100 results, local checks and the ten-user Slurm workflow. Its earlier sections document the original single-user study.
- [Controlled label experiment](experiments/label_agreement/README.md) uses its own training scripts and working directory.
- [Analysis index](analysis/README.md) links the pilot, intermediate panels, ablations and downloadable tables. The 80 evaluations above include the earlier five-method panel.
