# Gradient cost diagnostics

## Ten-user results

All 20 reruns passed a local check against saved test scores and the shared
reference. Each user contributes equally to mean preference accuracy.

| Method | Baseline | Optimized | Change in pp (95% CI) | Mean top-500 overlap | Pool GPU seconds | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Sample, direction only | 58.78% | 58.91% | +0.13 [-0.07, +0.30] | 99.46% | 2,281.50 | 25.55% |
| Two-stage, direction only with shortlist cache | 59.50% | 59.29% | -0.21 [-0.37, -0.03] | 99.64% | 1,847.75 | 39.70% |

The baseline for each method used 3,064.31 GPU-seconds. The two optimized
totals represent separate deployment scenarios. The [timing log](timing.csv)
records incremental cache fills. Sum Two-stage rows for the shortlist scenario
and all rows for the full pool. These savings apply only to pool gradients.

Gradient Sample improved for seven users. The interval includes zero.
Two-stage declined for seven users, improved for two and tied for one.
The full-gradient shortlist replay preserved all ordered IDs, so the observed
drop cannot be attributed to filtering alone. Direction-only scoring changed
training order, and a single seed cannot separate that effect from training noise.

Intervals above resample ten paired synthetic users 10,000 times with seed 0.
They are exploratory and omit between-seed variability. The [individual
scores](scores.csv) instead report within-user prompt bootstrap intervals.
Users 105 and 107 required manual review for Gradient Sample. Maximum score
changes were 0.010676 and 0.013700. Neither outlier affected membership.
Each selection retained 498 IDs, with all swaps within 0.00042 of the cutoff.

Reproduce the score checks and timing totals with the downloaded artifacts.

```bash
python scripts/check_cost_accuracy.py runs/cost-results-374078 --csv analysis/gradient_cost/scores.csv
python scripts/cost_summary.py runs/cost-results-374078
```

This is a diagnostic of the ten-user seed-0 checkpoint. The original single-user
handoff used a different run. Its reported invalid gradients and selection mismatch
remain unresolved. The ten-user archive has zero invalid rows across its four
pool shards and query file. Do not combine the two runs for paired comparisons.

## Candidate filtering with full gradients

The [coverage table](coverage.csv) uses only embeddings to select 20 users and
preserves global pool row order. The [CPU replay](replay.csv) fills a cache
with the corresponding original projected gradients. All ten Two-stage rankings
and all ten full-pool Gradient Sample controls reproduced the exact 500 ordered
training IDs. This isolates the shortlist and indexing logic. The replay used
stored gradients and did not rerun model inference or fine-tuning.

| Scenario | Pool gradients required | Reduction vs 9,040 | FP32 vector payload |
| --- | ---: | ---: | ---: |
| Original full pool | 9,040 | 0% | 70.63 MiB |
| First target (100) | 1,806 | 80.02% | 14.11 MiB |
| All ten, cumulative cache | 7,322 | 19.00% | 57.20 MiB |
| All ten, no reuse | 18,063 | -99.81% | Per-query storage |

The cached approach avoids 59.46% of the work of independently computing all
ten shortlists. It moves cold misses to query time. User 104 has no misses in
this order, while user 106 requires 1,808 new gradients. Each vector contains
2,048 float32 values. The payload excludes row IDs, embeddings, the warmup
adapter, file overhead and query vectors. The four archived pool shards consumed
3,064.31 GPU-seconds in total. Parallel execution makes that sum different
from elapsed wall time. Row reductions are not measured time reductions.
Gradient User and Gradient Sample still require the full pool.

## Direction-only diagnostic

Only sample scoring uses the gradient of rejected log probability minus chosen
log probability. The negative sign preserves the DPO direction. The target
vectors and Gradient User always retain the full loss gradient. A positive
per-row scalar cancels under cosine similarity and linear projection in exact
arithmetic for nonzero vectors. BF16 rounding and near ties can affect rankings.

The GPU diagnostic first replays the original selections, then compares 32
paired full and direction-only gradients to the stored checkpoint. A minimum
probe cosine below 0.99 stops the run. Subsequent checks stop on median cosine
below 0.99 or fewer than 490 matching IDs. These are diagnostic stop conditions,
not assertions that the methods have identical accuracy. Report both overlap
and order. If order or membership changes, investigate and rerun affected
training jobs before making claims about unchanged test results.

For the isolated cluster copy with the same stage ID, use:

```bash
python scripts/gradient_cost.py --out analysis/gradient_cost
sbatch --time=00:20:00 cost-$stage/slurm/gradient_cost.sbatch "$stage" first
# After the first diagnostic passes:
sbatch cost-$stage/slurm/gradient_cost.sbatch "$stage" pool
```

The local plan command needs the original data and response embeddings.
The cluster jobs require the original gradient_panel scratch directory and
a cost-$stage copy of plr, scripts, configs and slurm. The first job checks
user 100. The pool job reuses its candidate vectors, processes the remaining
targets, then fills missing pool rows for the Gradient Sample comparison.
The timing column records original computation time per cache entry even on
resume. Diagnostic probes are accounted separately. No training is submitted.

## Conditional accuracy check

Run `bash cost-$stage/slurm/cost_status.sh "$stage"` on the login host.
For a successful diagnostic, inspect the JSON in cost-results-$stage. If
selection order changes and the direction checks pass, submit only the
affected indices using cost-$stage/slurm/cost_accuracy.sbatch. Indices 0
through 9 map to Two-stage users 100 through 109. Indices 10 through 19 map
to Gradient Sample in the same order. For example, for user 100 Two-stage:

```bash
sbatch --array=0 cost-$stage/slurm/cost_accuracy.sbatch "$stage"
```

The diagnostic runner reconstructs global IDs, checks the original ranking,
rejects large score changes and uses a separate adapter directory. An absolute
score perturbation above 0.01 triggers review. This heuristic does not imply
statistical equivalence. Identical ordered IDs skip training. A rerun measures
the observed effect under one seed, including any residual GPU nondeterminism.

Once the diagnostic files are downloaded, use
`python scripts/cost_summary.py runs/cost-results-374078`. The per-method
costs are alternatives. The full sample-level figure includes every unique
cache fill, including those performed during Two-stage. Do not sum these
figures. The time comparison excludes shared warmup, query features,
embeddings, loading, and diagnostic probes.

## User 100 diagnostic on the ten-user checkpoint

The original four pool shards took 3,064.31 GPU-seconds for 9,040 full
gradients. The new cold Two-stage query computed 1,806 direction vectors
in 457.18 GPU-seconds (7.62 minutes) on an RTX A4500. This saves 85.08%
of pool gradient compute for the first query. Per-record times were 0.339
and 0.253 seconds. The observed 25.32% difference per row also reflects
different subsets and hardware instances. Compare the full direction pool
against all four original shards to estimate the coefficient-only effect.

Among these candidates, the projected cosine between the two paths had
median 0.999887 and minimum 0.999510. The new ranking retained 498 of
500 IDs but changed 387 list positions. The original score cutoff was
0.036120. Maximum absolute score change was 0.001444, and all swapped
rows lay within 0.000403 of the original cutoff. This is consistent with
small numerical perturbations near the selection boundary. It does not
explain the separate single-user archive's much larger discrepancy.

The new timing moves computation from offline indexing into cold retrieval.
Subsequent queries can reuse cached directions. A user waiting for an answer
sees cache-miss time in addition to target encoding and ranking. Total GPU
work and online response latency should be reported separately.

The independent user 100 rerun scored 61.92% versus 61.58% for the
matched baseline on 3,222 eligible test pairs. The difference was +0.34
percentage points (exploratory paired prompt bootstrap 95% interval
-0.03 to +0.72). Both metrics were recomputed locally from the same reference
scores. This single user and seed cannot establish improvement or equivalence.
Use `python scripts/check_cost_accuracy.py runs/cost-results-374078` with
the downloaded score arrays to repeat the check. Resampling uses 10,000
draws with seed 0 and preserves all eligible comparisons per prompt.
