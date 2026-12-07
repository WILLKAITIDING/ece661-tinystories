# Amharic results (Phase 3)

Outputs of the Amharic experiments, produced by the scripts in `scripts/amharic/`.

The models are GPT-Neo models trained on 48,452 synthetic Amharic stories with a 4,000-token
SentencePiece vocabulary. Each size is trained twice: from scratch, and initialised from the
English `roneneldan/TinyStories-<size>` checkpoint ("transfer"). The labels 1M, 3M and 8M are
the names of those checkpoints. With the Amharic vocabulary the models have 0.79M, 2.36M and
7.86M parameters.

The English baseline of matched size is in `../english/`.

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
| `human_checks.txt` | Human evaluation: coverage, agreement between raters, scores per system | `human_checks.py` |

`analyze.py` also reads the continuations and the judge's raw output (`completions.jsonl` and
`judge.jsonl`, about 19 MB), which are not in this repository.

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

## Human evaluation

Five native Amharic speakers rated story continuations without knowing which system wrote
them.

| | |
|---|---|
| Items | 50 continuations: 10 story openings, each continued by 5 systems (the reference and the 3M and 8M models, from scratch and with transfer) |
| Criteria | **Grammar:** are the words and sentences correct Amharic? **Consistency:** does it follow from the opening, with the same characters and events, and does it make sense? **Naturalness:** does it sound like something an Amharic speaker would write for a child? |
| Scale | 1 (very bad) to 5 (very good) for each criterion |
| Presentation | Shuffled order, system names hidden, instructions in Amharic and English |
| Coverage | 25 items have five ratings each; the other 25 have one to three |
| Agreement between raters | Spearman 0.59 to 0.81 between one rater's total score and the mean of the other four, on the 25 items with five ratings |

Mean scores per system from the rater who scored all 50 items, so that every system is rated
on all 10 openings:

| System | Grammar | Consistency | Naturalness |
|---|---|---|---|
| 3M scratch | 3.6 | 1.3 | 3.2 |
| 3M transfer | 3.8 | 1.7 | 4.0 |
| 8M scratch | 3.7 | 1.6 | 3.6 |
| 8M transfer | 3.8 | 2.0 | 4.1 |
| Reference | 4.9 | 4.9 | 5.0 |

- The reference is rated above every model on all three criteria.
- Consistency is the weakest criterion for every model.
- Transfer scores higher than scratch on all three criteria at both sizes. With 10 items per
  system this is indicative only.
- The ratings agree with the Gemini judge: the rank correlation is about 0.7 over all 50 items
  and 0.4 to 0.5 over the 40 model-written items.

The means over all ratings are in `stats.txt`. They are less suited to comparing systems,
because the 25 items with five ratings contain 14 transfer items and 4 scratch items.
`human_checks.txt` gives the coverage, the agreement and the scores in full.

`human_ratings/` contains the rated sheet (`rating_sheet_50.csv`), one file per rater, and
`rating_key.csv`, which maps item numbers to systems for the 100 items of the full sheet.
