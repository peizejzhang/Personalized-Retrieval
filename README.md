# Preference-Aware Data Retrieval for Personalized LLM Fine-Tuning

CSC2508 course project (Peize Zhang, Siyi Zhu).

Given a target user with only a few preference pairs, retrieve K supplementary pairs
from other users' histories, then LoRA-DPO fine-tune on the union. We compare

| | user-level (mean vector, take whole users) | sample-level (MaxSim over own pairs, global top-K) |
|---|---|---|
| embedding diff `E([x;y+]) - E([x;y-])` (bge-small) | `emb_user` | `emb_sample` |
| projected LoRA DPO gradient at warmup θ0 (LESS) | `grad_user` | `grad_sample` |

plus `two_stage` (embedding user shortlist, then gradient sample top-K) and baselines
`base` (no training), `own` (own pairs only), `random` (K random pool pairs).
Retrieval is exact brute-force cosine.

## Data (PersonalLLM)
* `namkoong-lab/PersonalLLM`: 9,402 train / 1,000 test prompts, 8 responses each, scores from 10 reward models.
* Synthetic users as in PersonalLLM: z-normalize each RM's scores, user weights ~ Dirichlet(0.05).
* D_pool: 100 users, one random response pair per prompt (near-ties resampled), 92-93 pairs per user (9,202 total).
* D_u*: 20 pairs on train prompts reserved for target users (never in the pool; 10 targets reserved so the pool stays fixed when we add targets).
* D_test: target user's labels on all 28 pairs of each of the 1,000 test prompts.

## Metrics
* Preference accuracy with the DPO implicit reward `β (log πθ(y|x) − log πref(y|x))` (LoRA on vs off).
  Reported on all pairs, on non-tie pairs, and on pairs where the target disagrees with the population-mean user.
  Ties count as 0.5, so the untrained base model is exactly 0.5; its log-likelihood ranking is reported as an extra reference.
* Diagnostics for retrieved sets (never used by methods): fraction of retrieved labels the target agrees with, mean cosine between owners' and target's weights.
* Cost: offline build time and storage of representations, query build time, number of similarity comparisons, retrieval latency.

## Layout
```
configs/prelim.json   main preliminary run (Qwen2.5-1.5B-Instruct, K=500, 1 target user)
configs/smoke.json    tiny pipeline test (Qwen2.5-0.5B)
plr/                  data, model, dpo, represent, retrieve, evaluate
scripts/build_data.py → prepare.py → train_eval.py --method M → summarize.py
slurm/                setup_env.sh, smoke.sbatch, prep.sbatch, train_eval.sbatch, submit_all.sh
```
Any config key can be overridden: `python scripts/prepare.py --config configs/prelim.json K=300`.

## Running on the UofT CS Slurm cluster
See [RUN_ON_SLURM_zh.md](RUN_ON_SLURM_zh.md).

## Retrieval versions
* **v1** (first preliminary run): embedding `E([x;y+]) − E([x;y−])`, sample-level MaxSim. Results in `runs/prelim/results/`.
  Re-summarize with `python scripts/summarize.py --config configs/prelim.json tag='""' emb_variant=xy sample_rule=max`.
* **v2** (current default, agreed 2026-12-16): responses-only embedding `E(y+) − E(y−)`, sample-level mean-sim
  (cosine to the mean of the target's own vectors), for both representations and for stage 2 of `two_stage`.
  Results in `runs/prelim/results_v2/`; unchanged methods (base, own, random, grad_user) are reused from v1 in the summary.
  Run with `bash slurm/run_v2.sh`.
* `scripts/retrieval_variants.py` (`slurm/variants.sbatch`): retrieval-only diagnostics over representation × scoring rule.

## Notes / simplifications
* Gradient features use plain SGD gradients for both pool and query records (LESS uses Adam-preconditioned pool gradients) and a single warmup checkpoint.
* Warmup uses a random 5% of D_pool (1 epoch); those records stay in the pool.
* User-level retrieval subsamples the last user so every method trains on exactly K pool pairs.
* Responses are truncated to 768 tokens and prompts to the last 256 tokens.
