# Preference-Aware Data Retrieval for Personalized DPO: Contested-Pair Experiment

CSC2508 course project (Peize Zhang, Siyi Zhu).

## Latest results

The [shortlist ablation](analysis/shortlist/README.md) varies the embedding
filter from 10 to 100 source users. At 20 users, the reranker considers
1,806 pairs on average and recovers 24.42% of the global gradient top 500.
Mean label agreement peaks at 68.90% with 40 users.

The [gradient cost study](analysis/gradient_cost/README.md) compares 20 reruns
with matched baselines. Pool gradient GPU time fell by 25.55% for Gradient
Sample and 39.70% for cached Two-stage across ten targets. Mean test accuracy
changed by +0.13 and -0.21 percentage points respectively.

The [eight-method panel](analysis/gradient_100_109_seed0/README.md) covers 80
evaluations across ten synthetic users. Gradient User reached **59.83%**
mean preference accuracy and Two-stage reached **59.50%**, compared with
55.33% for Own. Gradient User beat Embedding User for five of ten users.
All runs used one training seed.

The [five-method panel](analysis/dpo_100_109_seed0/README.md) is included in
the expanded comparison. Sections 2–3 describe the original single-user run.

## 1. Research question

A target user has only about 20 preference pairs of their own. Other users' preference histories
form a large pool. **Which K = 500 pool pairs should we retrieve so that LoRA-DPO fine-tuning on
"own pairs + retrieved pairs" best matches the target user's preferences, and at what cost?**

We compare two representation types (sentence embeddings vs. DPO gradients) crossed with two
retrieval granularities (whole users vs. individual pairs), plus a two-stage combination.

## 2. Setup

**Data.** [PersonalLLM](https://huggingface.co/datasets/namkoong-lab/PersonalLLM): 9,402 train and
1,000 test prompts, 8 responses per prompt, each scored by 10 reward models (RMs).

**Synthetic users** (as in the PersonalLLM paper). Each RM's scores are z-normalized. A user is a
weight vector w ~ Dirichlet(0.05 · 1₁₀), and their reward for a response is w · z(response).
We sample 100 pool users and 10 reserved target users (seed 0). This experiment uses target
index 0 (user id 100).

**Contested-pair filter.** The 10 RMs are highly correlated, so most response pairs are ones nearly
every user agrees on. On those pairs, "learning the population's taste" already gives the right
answer, and personalization cannot be measured. We therefore keep a response pair only if **at
least 30% of the 100 pool users take the minority side**. Each pool user votes for the response
with the higher weighted score; a user whose score difference is below 0.1 abstains. The filter
uses pool users only, never the target user's labels. It is applied to all three data sets:

| Set | How it is built | Size (target 100) |
|---|---|---|
| D_pool | train prompts split evenly over the 100 pool users; per prompt, one random contested pair, labelled by its owner | 9,040 pairs (87–92 per user) |
| D_u* | target's own pairs, on 20 train prompts reserved for this target (never in the pool) | 19 pairs (one reserved prompt has no contested pair) |
| D_test | contested pairs of the 1,000 official test prompts, minus pairs that are near-ties for the target | 3,222 pairs |

After filtering, 41,483 train pairs remain (on 9,238 prompts) and 4,288 test pairs (on 985 prompts).

**Methods.** Each method selects K = 500 pool pairs, which are added to D_u* for training.

| Method | Selection |
|---|---|
| `base` | no training (implicit reward is 0, so accuracy is 0.5 by definition) |
| `own` | D_u* only, no retrieved pairs |
| `random` | 500 random pool pairs |
| `emb_user` | users ranked by cosine between mean embedding vectors; take whole users until 500 |
| `emb_sample` | pairs ranked by cosine to the mean of the target's own embedding vectors; top 500 |
| `grad_user` | as `emb_user`, with gradient vectors |
| `grad_sample` | as `emb_sample`, with gradient vectors |
| `two_stage` | shortlist the 20 most similar users by embedding (user level), then the top 500 of their ~1,800 pairs by gradient (sample level) |
| `oracle` | upper-bound reference, not a retrieval method: 500 random pool pairs **relabelled with the target's true weights** |

**Representations.**
* Embedding: `E(y+) − E(y−)` with frozen `BAAI/bge-small-en-v1.5` (384-d), responses only.
* Gradient (following LESS): a shared checkpoint θ₀ is obtained by a short LoRA-DPO warmup on a random
  5% of D_pool (1 epoch). For each pair we take the DPO-loss gradient with respect to the LoRA
  parameters only (4.36M values) and project it to 2,048 dims with a fixed Rademacher random
  projection (Johnson–Lindenstrauss). Pairs whose gradient is non-finite are excluded and logged
  (161 of 9,040 pool pairs and 2 of the 19 own pairs in our run).
* All retrieval is exact (brute-force) cosine similarity.

**Training.** `Qwen/Qwen2.5-1.5B-Instruct` + LoRA (r = 16, α = 32, q/k/v/o projections), DPO with
β = 0.1, 3 epochs, lr 5e-5, 16 pairs per step. The reference model is the same network with the
adapter turned off. Settings are identical for every method.

**Metrics.**
* **Preference accuracy** on D_test, using the DPO implicit reward
  `r(x, y) = β [log π_θ(y|x) − log π_ref(y|x)]`. A pair is correct when the preferred response
  gets the higher reward. Ties count as 0.5. Reported overall (`acc_all`), on pairs where the
  target disagrees with the population-mean user (`acc_disagree`), and on the rest (`acc_agree`).
* **Retrieval diagnostics** (they use the hidden weights, so the methods never see them):
  fraction of retrieved labels the target agrees with (`sel_label_agree`), the same restricted to
  contested pairs (`sel_contested_agree`), mean cosine between the owners' weights and the
  target's weights (`sel_owner_cos`), and the number of distinct users retrieved.
* **Cost:** offline build time and storage of the representations, query build time, number of
  similarity comparisons, retrieval latency, and training time.

## 3. Results (target user 100, one seed)

| Method | acc_all |
|---|---|
| base | 0.500 |
| own | 0.581 |
| random | 0.531 |
| emb_user | 0.598 |
| emb_sample | 0.577 |
| grad_user | 0.604 |
| grad_sample | 0.604 |
| **two_stage** | **0.615** |
| oracle (true labels) | 0.662 |

The full table with every metric and cost is in `results/summary.md` (and `summary.csv`).
`results/` also holds one JSON file per method, including the training curve and retrieval info.

**Main findings.**
1. **Every retrieval method beats random**, and random is worse than using only the 19 own pairs:
   on contested pairs, other users' labels pull the model towards the majority.
2. **two_stage is best.** It recovers about 64% of the gap between random and the oracle,
   (0.615 − 0.531) / (0.662 − 0.531).
3. **Retrieval quality explains accuracy.** Methods whose retrieved labels agree more often with
   the target reach higher accuracy. On contested data, the overall, agree and disagree accuracies
   now move together, with no trade-off between them.
4. **The absolute accuracy is limited by the model and training, not only by retrieval.** Even
   500 pairs with the target's true labels reach only 0.662.

## 4. Progress so far

* An end-to-end pipeline runs on the UofT CS Slurm cluster: synthetic users, the contested filter,
  embedding and gradient representations, user-level, sample-level and two-stage retrieval,
  LoRA-DPO training, and evaluation with cost logging.
* In the original user 100 run, two-stage retrieval led the practical methods.
* The oracle upper bound shows how much room is left for retrieval (about 0.13 above random).

## 5. Current difficulties

* **Low absolute accuracy.** The oracle reaches only 0.662, so the 1.5B model with a short LoRA-DPO
  run is a ceiling on every method.
* **Limited replication.** The eight-method panel covers ten synthetic users at one seed.
* **The filter is a design choice that needs justification.** On unfiltered data, most pairs are
  ones nearly everyone agrees on, and other users' data pulls the model towards the majority, so the
  comparison between retrieval methods is weak there.
* **Gradients are expensive and fragile.** They need a warmup checkpoint. Computing 9,040 pool
  gradients takes about 50 minutes on one RTX A4500, compared with a few minutes for embeddings,
  and a small fraction of pairs gives non-finite gradients in bf16.

## 6. Future directions

1. More target users (the 10 reserved users span a wide range of how unusual they are) and several
   seeds per user.
2. Raise the ceiling: more epochs, a tuned learning rate, larger K, and Qwen2.5-3B.
3. Approximate nearest-neighbour search with FAISS (HNSW, IVF-PQ): the speed and accuracy trade-off
   against exact search.
4. Ablations of the projection dimension (JL) and of the two-stage shortlist size.

## 7. Differences from the proposal

1. **Model:** `Qwen2.5-1.5B-Instruct` instead of `Qwen2.5-3B-Instruct`.
2. **Embedding:** encodes the responses only, `E(y+) − E(y−)`.
3. **Sample-level scoring:** mean similarity (cosine to the mean of the target's own vectors)
   instead of MaxSim.

## 8. Code map

```
configs/contested.json  every setting of the main experiment (one place to change parameters)
configs/smoke.json      tiny version with Qwen2.5-0.5B, to check the pipeline in minutes
plr/common.py           config loading (key=value overrides), paths, timers, JSON helpers
plr/data.py             PersonalLLM download, synthetic users, contested filter, D_pool / D_u* / D_test
plr/model.py            model + LoRA loading, chat-template encoding, sequence log-probs, DPO loss
plr/dpo.py              LoRA-DPO training loop (skips and logs non-finite steps)
plr/represent.py        embedding differences; LoRA DPO gradients + Rademacher projection
plr/retrieve.py         exact cosine retrieval: user level, sample level (mean / MaxSim), two stage
plr/evaluate.py         implicit-reward scoring of test responses; accuracy and its subsets
scripts/build_data.py   step 1: build the data sets            -> runs/contested/data/
scripts/prepare.py      step 2: embeddings, warmup, gradients, retrieval, reference log-probs
                                                               -> runs/contested/reps/, selections/
scripts/train_eval.py   step 3: train + evaluate one method    -> runs/contested/results/<method>.json
scripts/summarize.py    step 4: results table                  -> runs/contested/results/summary.md
run_local.sh            runs steps 1-4 in order on one machine
slurm/                  cluster versions of the same steps (see 9a)
```

**Changing things.** Any config key can be overridden on the command line as `key=value`, for
every script and for `run_local.sh` / `slurm/submit_all.sh`:
* Another target user: `target_user_index=3` (0–9; index k is user id 100+k). Steps 1 and the pool
  side of step 2 are reused; only the target's own vectors, retrieval and training are new.
  Results then go to `runs/contested/results_t3/` and `selections_t3/`.
* Other parameters, for example `K=300`, `epochs=5`, `lr=1e-4`, `contested_min_minority=0.2`,
  `model_name=Qwen/Qwen2.5-3B-Instruct`. Use a new `out_dir=runs/<name>` whenever the data,
  model or representations change, because finished steps are skipped when their files exist.

## 9. Reproduction

Requirements: Python ≥ 3.10, one CUDA GPU with ≥ 20 GB (we used an RTX A4500, 20 GB), about 20 GB of
disk for the environment, models and outputs, and internet access to huggingface.co.
Package versions are pinned in `requirements.txt`. The data and models download automatically.

Approximate runtimes on one RTX A4500: step 2 (prep) about 1–1.5 h, most of it the pool gradients;
each method's training and evaluation about 20–40 min (`train_s` in the summary records the exact
training time). The 0.5B smoke test takes about 10–15 min.

### 9a. UofT CS Slurm cluster

1. Log in: `ssh <user>@comps0.cs.toronto.edu` (password + Duo).
2. Home directories have a small quota, so work in a scratch directory. Find one with
   `ls -d /scratch/scratch-space/expires-*` and unzip the package there. Scratch directories
   are deleted on the date in their name, so copy results out before then.
3. Set up once, on the login node (installs a venv in `./venv` and downloads data and models;
   10–20 min). The last line should be `SETUP OK`:
   ```
   bash slurm/setup_env.sh
   ```
   `slurm/env.sh` (sourced by every job) points HOME and all caches into the package directory,
   so nothing is written to your home quota.
4. Optional pipeline check (0.5B):
   ```
   mkdir -p logs
   sbatch slurm/smoke.sbatch
   ```
   The log `logs/plr-smoke-<jobid>.out` should end with `SMOKE OK`.
5. Full experiment:
   ```
   bash slurm/submit_all.sh
   ```
   This submits `plr-prep` and a 9-task array `plr-train` (one task per method) that starts when
   prep succeeds. Watch with `squeue -u $USER`; logs are in `logs/`. A failed prep can be
   resubmitted with `sbatch slurm/prep.sbatch`; finished sub-steps are skipped. A single method
   can be rerun with `sbatch --array=<i> slurm/train_eval.sbatch`, where `<i>` is its position in
   `base own random emb_user emb_sample grad_user grad_sample two_stage oracle` (from 0).
6. Results:
   ```
   source slurm/env.sh
   python scripts/summarize.py --config configs/contested.json
   ```
Notes: plain `--gres=gpu:1` can land on a 12 GB GPU, so the scripts request `gpu:rtx_a4500:1`.
`rtx_4090` (24 GB) also works. Jobs request `-c 4 --mem=24G`; larger requests were rejected on
these nodes.

### 9b. Any machine with a GPU

```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
bash run_local.sh configs/smoke.json      # optional 0.5B check, ~10-15 min
bash run_local.sh                         # full experiment, ~5 h sequentially
```
`run_local.sh` runs build_data → prepare → the 9 methods → summarize. The table is written to
`runs/contested/results/summary.md`. Individual steps can also be run by hand:
```
python scripts/build_data.py --config configs/contested.json --skip-existing
python scripts/prepare.py    --config configs/contested.json
python scripts/train_eval.py --config configs/contested.json --method two_stage
python scripts/summarize.py  --config configs/contested.json
```

## 10. Implementation notes

* Pool users and target users never share prompts: 20 train prompts per target are reserved and
  removed from the pool, so a target's own pairs can never be retrieved.
* User-level retrieval subsamples the last user so that every method trains on exactly 500 pool pairs.
* The warmup pairs (5% of D_pool) stay in the pool. Gradients are plain gradients (LESS uses
  Adam-preconditioned ones), from a single checkpoint.
* Prompts are truncated to their last 256 tokens and responses to 768 tokens.
* The results in `results/` were produced with an earlier copy of this code in which result folders
  carried a `_v2` suffix (`results_v2/`). The method, settings and outputs are the same.

## Local verification and repeated training

Run commands from the repository root in an environment with the pinned dependencies.
On Apple silicon use native arm64 Python. The model and sentence encoder select CUDA,
then MPS, then CPU. The MPS path uses float32 for the language model. CUDA uses
bfloat16. Do not mix cached representations or reference scores across devices.

### Check the archived experiment without training

```bash
python scripts/build_data.py --config configs/contested.json --skip-existing
python scripts/check_reference.py
```

The check compares regenerated data statistics and four accuracy metrics per method
against the archive in results/. It uses saved rewards, so it does not reproduce model
training. See [paired prompt analysis](analysis/README.md).

### Run a small end-to-end test

```bash
export HF_HOME="$PWD/hf_cache"
bash run_local.sh configs/smoke.json
python scripts/run_panel.py --config configs/smoke.json --targets 0 1 --seeds 0 1 --methods own two_stage
```

Smoke scores only test the pipeline. For the full experiment use a GPU with sufficient
memory and keep each experimental configuration in a separate, fresh out_dir.
Use a new directory if the encoder, model, data seed, training settings or scoring rule
change. Existing intermediate files are reused by path.

```bash
python scripts/run_panel.py --config configs/contested.json --targets 0 1 2 3 4 5 6 7 8 9 --seeds 0 1 2
```

Targets are zero-based indices. The data seed fixes users, the pool, warmup and
selections. Training seeds vary adapter initialization, dropout and data order.
The default seed retains the original results directory. Other seeds use separate
directories. Run sequentially with one writer per output directory. The runner
skips completed method JSON files and writes panel.csv for the latest selection
of users, seeds and methods. Add --report-only to rebuild the report without training.
The reported standard deviation is across user means after averaging each user's seeds.

For a fresh Slurm run, use `bash slurm/submit_panel.sh` after cluster setup.
This submits ten preparation jobs followed by 30 user-seed tasks, with up to two
training tasks running concurrently. Each task trains all methods for one user
and seed and replaces any previous results for that combination. Use a dedicated
working copy with a fresh runs/contested directory. After completion, use the
full panel command above with --report-only. Do not run the sequential runner
while cluster jobs are writing results.

### Benchmark the 1.5B model on Apple silicon

After building the contested data, run the following from the repository root.

```bash
export HF_HOME="$PWD/hf_cache"
python scripts/benchmark_mps.py
```

This uses the middle and longest user 100 training pairs by padded token length.
It runs one optimizer step with gradient checkpointing, a microbatch of one
pair and bfloat16 base weights. The result in runs/mps_benchmark.json reports
training time including reference scoring but excluding model loading. Driver
memory is sampled after forward passes and after training. The maximum observed
sample can miss transient peaks. The benchmark does not change the precision
of other runs.

### Compare retrieval rules without training a language model

```bash
python scripts/prepare.py --config configs/contested.json --steps embed encoder_batch=16
python scripts/compare_embeddings.py
```

The output in analysis/agreement_y.csv gives the proportion of selected training
pairs whose chosen response scores higher than the rejected response under the
target user's synthetic reward weights. All methods select 500 distinct pool
records. Random uses the same draw across users. The user rule ranks whole users.
Mean and MaxSim rank individual pairs by cosine similarity to the mean target
vector or the closest target example, respectively. The target reward weights
are used only for evaluation. To include the prompt, add emb_variant=xy to the
preparation command and --variant xy to the comparison command.

For a full three-epoch own-only adapter on MPS, run
`python scripts/benchmark_mps.py --full-own`. The script uses user 100 and
saves adapter weights under runs/mps_own_user100 alongside a training report
in runs/mps_own_user100.json. It does not evaluate held-out prompts.

### Does retrieval agreement predict held-out accuracy?

Run this comparison after the response-only embedding analysis has produced
`emb_y_pool.npy` and `emb_y_panel.npy`. It uses the same contested data split and
BGE vectors for all methods. For each user the runner trains Own, Random, Mean,
MaxSim and user-level retrieval separately, then compares their DPO rewards
against the same held-out labels. The default users are 100, 101 and 102.

```bash
python scripts/dpo_panel.py --pilot
python scripts/analyze_dpo_panel.py --pilot
```

The pilot uses Qwen2.5-0.5B-Instruct, the full pool, 32 retrieved pairs, one
epoch, 64 prompt and 64 response tokens and the first 32 test prompts.
It checks the pipeline only. Keep its scores separate from the main experiment.

For the main configuration omit --pilot in both commands. The full run uses
Qwen2.5-1.5B-Instruct, K=500, three epochs and 1,000 test prompts. On MPS it
uses BF16 weights, one pair per microbatch and two responses per evaluation
batch. The existing full user 100 Own adapter is reused if compatible.
Use --users with user IDs on both commands to change the panel. Training and
retrieval use seed 0. Reference scores are shared across users within one run.
The two modes write to separate directories under runs/. Rerunning the same
command resumes evaluation at the last completed block of 16 prompts. An
interrupted training job restarts from scratch unless its adapter was saved.
Use fresh output directories after changing inputs or hardware.

The analysis writes scores.csv and within_user.csv under analysis/dpo_pilot
or analysis/dpo_full. It compares all six pairs among the four retrieval rules
for each user, leaving Own out of the rank correlation because it has no
retrieval agreement. Effective source count is the inverse sum of squared
source-user shares. Mean pairwise cosine measures similarity among selected
response-difference vectors. These diagnostic associations are descriptive.
They do not identify a causal effect of diversity or similarity.

### Monitor the default full panel

From the repository root, run `python3 scripts/progress.py --watch` for a
read-only view refreshed every 15 seconds. Ctrl+C closes the monitor only.
Omit --watch for a single update. This display expects users 100 through 102,
five methods per user and the log at runs/dpo-full.log. Reference scoring is
shared preprocessing. Its prompt count is separate from the 15 evaluations.
COMPLETE requires all result files plus both summary tables. If interrupted,
check the log and process status before resuming. Avoid concurrent writers.

### Short Slurm jobs for the three-user DPO experiment

Start from a staged scratch directory that already contains the contested split,
both response-only embedding arrays, the Python environment and cached model.
The staging job ID identifies the work directory via work-ID on the login host.
Use the same submission directory for every command and a separate stage for
other experiments. The task wrapper disables optional Hub kernels to support
offline GPU nodes.

```bash
first=$(sbatch --parsable --array=0 slurm/dpo_task.sbatch "$stage")
sbatch --array=1-14%2 --dependency="afterok:${first%%;*}" --kill-on-invalid-dep=yes slurm/dpo_task.sbatch "$stage"
bash slurm/panel_status.sh "$stage"
```

Task 0 trains Own for user 100 and builds the shared reference. The remaining
tasks use index 5 times the user offset plus the zero-based method index in
Own, Random, Mean, MaxSim, Embedding User order. Each has a 45-minute limit.
After confirming a failed index is no longer active and the reference is ready,
retry only that index with `sbatch --array="$index" slurm/dpo_task.sbatch "$stage"`.
A failed training step before adapter export requires retraining that pair of
user and method. Evaluation resumes in blocks. Completed scores and metadata
are copied to results-ID on the login host. The final task checks predictions
and exports both reports before marking the panel verified.

### Extend a verified panel to all ten users

Keep the existing scratch directory and stage ID. The ten-user export uses a
separate directory on the login node. Run the following once after the
three-user panel has been verified.

```bash
(
  set -eu
  umask 077
  src="results-$stage"
  test -f "$src/verified"
  mkdir "$src-ten"
  cp "$src"/*.{json,npy,done} "$src-ten/"
  sbatch --array=15-49%2 slurm/dpo_task.sbatch "$stage" ten
)
bash slurm/panel_status.sh "$stage" ten
```

Indices 15–49 cover users 103–109. Keep the trailing ten argument when
retrying a single failed index. The shared reference is compared with the
original export before each job. The final job verifies all 50 results and
writes scores.csv and within_user.csv to the ten-user export directory.

### Gradient and two-stage extension

Start with the same staged data, environment and verified ten-user results.
Run the following in the login directory. Keep the previous scratch directory
available until the new panel finishes.

```bash
sbatch --array=0 slurm/gradient_features.sbatch "$stage" queries
# After the query job reports FEATURES COMPLETE and exits successfully:
bash slurm/submit_gradients.sh "$stage"
bash slurm/gradient_status.sh "$stage"
```

The query job trains a shared one-epoch warmup on a seeded 5% pool sample
and encodes all target pairs using the projected DPO loss gradients. Four
contiguous pool shards share this checkpoint and projection seed. Concatenation
in index order restores the original pool order. Each shard is saved separately.
The first training job waits for all shards. Its success releases the remaining
29 jobs with at most two running concurrently. Index 3 times the user offset
plus 0, 1 or 2 selects gradient user, gradient sample or two-stage retrieval.
All use the previous seed, reference scores and K=500. The two-stage method
shortlists 20 users by response embeddings before gradient sample ranking.
The warmup adapter is only used for retrieval. Each DPO run starts from a
new adapter on the base model.

The gradient export contains the 30 new results, feature timing metadata
and a copy of the shared reference. The final job verifies the combined 80
evaluations and writes the eight-method tables. The original ten-user
export remains separate. If a job fails, inspect the log before resubmitting.
Slurm cancels dependent jobs on failed prerequisites. Completed feature
shards, adapters and score blocks can be reused with unchanged settings.
