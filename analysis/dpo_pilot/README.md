# Does agreement predict test accuracy? Pilot only

The three-user pilot used Qwen2.5-0.5B-Instruct with 32 retrieved pairs, one
epoch, short 64-token prompt and response limits, seed 0 and the first 32
test prompts. Each user contributed 101 or 109 eligible comparisons. See
[scores](scores.csv) and [within-user comparisons](within_user.csv).

| User | Spearman correlation | Concordant | Discordant | Tied |
| --- | ---: | ---: | ---: | ---: |
| 100 | -0.316 | 2 | 3 | 1 |
| 101 | -0.105 | 2 | 3 | 1 |
| 102 | 0.400 | 4 | 2 | 0 |

Each row compares four retrieval methods within one user. Own supplies the
accuracy baseline and has no retrieval score. For user 101, Mean achieved
78.13% agreement versus 68.75% with Random, but got 60 of 101 test comparisons
right versus 66 for Random. The reversal is descriptive. Methods share test
prompts, and the six contrasts within a user are dependent.

The pilot uses a much smaller budget than the original experiment. All 32
user-level records come from one source user, whereas 500 records require
several sources. This changes the diversity of the selection. Do not combine
these scores with the 500-pair agreement table or attribute differences to
similarity alone. The main run uses a separate directory and configuration.

Recompute the metrics with `python scripts/check_dpo_scores.py --pilot` and
the tables with `python scripts/analyze_dpo_panel.py --pilot` after training.
