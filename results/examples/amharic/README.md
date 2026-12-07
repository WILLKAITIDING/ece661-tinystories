# Amharic results (Phase 3)

Outputs of the Amharic experiments, produced by the scripts in `scripts/amharic/`.

The models are GPT-Neo models trained on 48,452 synthetic Amharic stories with a 4,000-token
SentencePiece vocabulary. Each size is trained twice: from scratch, and initialised from the
English `roneneldan/TinyStories-<size>` checkpoint ("transfer"). The labels 1M, 3M and 8M are
the names of those checkpoints. With the Amharic vocabulary the models have 0.79M, 2.36M and
7.86M parameters.

## Files

| File | Contents | Written by |
|---|---|---|
| `results.csv` | Loss, perplexity and bits per byte for all 26 runs | `summarize_runs.py` |
| `quality.csv`, `quality_8M_seeds.csv` | Name drift, share of real words and length of the continuations | `eval_quality.py` |
| `copy_check.csv` | Overlap between the continuations and the training stories | `copy_check.py` |
| `judge_summary.csv` | Mean Gemini judge scores, 1 to 10 | `judge_gemini.py` |
| `stats.txt` | Confidence intervals, scratch-versus-transfer tests, human ratings | `analyze.py` |
| `fig_size.png`, `fig_data.png`, `fig_drift.png`, `fig_judge.png` | Figures | `analyze.py` |
| `human_ratings/` | The rated sheet, its key and one file per rater | see below |
| `human_checks.txt` | Checks on the human-rating table in `stats.txt` | `human_checks.py` |

## Main numbers

Scratch → transfer. Perplexity is on held-out synthetic stories. Name drift is the share of
continuations that introduce a character name that was not in the opening.

| Size | Seeds | Perplexity | Name drift | Judge consistency (1–10) |
|---|---|---|---|---|
| 1M | 1 | 33.82 → 29.27 (−13.5%) | 97.8% → 97.6% | 1.06 → 1.04 |
| 3M | 3 | 15.61 → 13.94 (−10.7%) | 71.7% → 49.7% | 1.62 → 2.06 |
| 8M | 3 | 9.71 → 9.31 (−4.1%) | 30.2% → 15.1% | 2.77 → 3.13 |

- At 3M and 8M every transfer seed has a lower perplexity than every scratch seed.
- The judge sees no difference in grammar between scratch and transfer at any size.
- The Gemini-written reference continuations score above 9 from the judge on grammar,
  consistency and naturalness; the best model scores below 5 on each.
- On the human-written test stories (all translations) the perplexity is between about 540 and 650 for every
  model trained on the full corpus, and transfer is no better there.
- Judge scores are for the seed-0 models only.

## Human ratings

- The sheet has 50 continuations: 10 openings, each continued by 5 systems (the reference and
  the 3M and 8M models, from scratch and transfer). Raters did not know which system wrote
  which continuation. They scored grammar, consistency and naturalness from 1 to 5.
- Five native Amharic speakers took part. Each was asked to rate the first 25 continuations.
  B1 rated all 50, R5 the first 30 and R4 the first 26, so continuations 31 to 50 have one
  rater.
- Ratings under two further codes are not used. One gave the top score to 47 consecutive
  continuations in 2 to 6 seconds each. The other covered only five continuations.
- R5 rated continuations 21 to 30 in a second session under another code. Those ratings were
  merged into R5's file.
- `rating_key.csv` covers the 100 items of the full sheet. The 50 that were rated are in
  `rating_sheet_50.csv`.

The per-system table in `stats.txt` averages every rating available for an item. Among the 25
continuations with five raters, only 1 is from the 8M scratch model and 3 are from the 3M
scratch model. Of the 20 scratch items, 11 were rated by B1 alone, against 6 of the 20
transfer items. B1 scores consistency lower and naturalness higher than the other raters.
That table therefore mixes the difference between systems with the difference between
raters. `human_checks.txt` gives the comparison for B1 alone on all 50 items, where every
system is rated on all 10 openings:

| System | Grammar | Consistency | Naturalness |
|---|---|---|---|
| 3M scratch | 3.6 | 1.3 | 3.2 |
| 3M transfer | 3.8 | 1.7 | 4.0 |
| 8M scratch | 3.7 | 1.6 | 3.6 |
| 8M transfer | 3.8 | 2.0 | 4.1 |
| Reference | 4.9 | 4.9 | 5.0 |

With one rater and 10 items per system, the scratch-versus-transfer difference is indicative
only. In every version of the table the reference is rated far above the models, and
consistency is the models' weakest criterion.

The rank correlation between the human ratings and the Gemini judge is about 0.7 over all 50
items. It is about 0.4 to 0.5 over the 40 model-written items, because the reference items
get top marks from both.

## Not included

- The continuations and the judge's raw output (`completions.jsonl`, `judge.jsonl`, about 19 MB).
  `analyze.py` needs them to rebuild `stats.txt` and the figures.
- Model weights, training logs and the corpus.
- Results of the English baseline (`run_english.sh`).
