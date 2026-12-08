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

Four native Amharic speakers rated story continuations without knowing which system wrote
them.

| | |
|---|---|
| Items | 25 continuations of 10 story openings, the same 25 for every rater: 18 written by the 3M and 8M models and 7 by Gemini (the reference). The rated sheet has 50 items; each rater was asked for the first 25, and only those are analysed |
| Raters | Six people took part. Two are left out because they gave their scores too quickly to have read the text: their median time per item was 3 and 18 seconds, for about 110 words. The four raters used took a median of 32 to 80 seconds |
| Criteria | **Grammar:** are the words and sentences correct Amharic? **Consistency:** does it follow from the opening, with the same characters and events, and does it make sense? **Naturalness:** does it sound like something an Amharic speaker would write for a child? |
| Scale | 1 (very bad) to 5 (very good) for each criterion |
| Presentation | Shuffled order, system names hidden, instructions in Amharic and English |
| Agreement between raters | Spearman 0.68 to 0.79 between one rater's total score and the mean of the other three over the 25 items; 0.20 to 0.49 over the 18 model-written items |

Mean scores over the four raters:

| Written by | Items | Grammar | Consistency | Naturalness |
|---|---|---|---|---|
| Models (3M and 8M) | 18 | 3.2 | 2.5 | 3.1 |
| Gemini (reference) | 7 | 4.8 | 4.8 | 4.8 |

- Every rater scores the reference above the model-written continuations, by 1.5 to 2.6
  points on average.
- Consistency is the lowest of the three criteria for the models. Most of the gap comes from
  one rater; the other three score the three criteria within 0.4 of each other.
- The ratings do not compare scratch with transfer: the 25 items contain 4 continuations from
  scratch models and 14 from transfer models.
- Agreement with the Gemini judge: the rank correlation is 0.6 to 0.8 over the 25 items. Over
  the 18 model-written items it is about 0.5 for consistency and naturalness and zero for
  grammar.

`stats.txt` and `human_checks.txt` give the scores per system and per rater in full.

`human_ratings/` contains the rated sheet (`rating_sheet_50.csv`), one file per rater with the
25 analysed items, and
`rating_key.csv`, which maps item numbers to systems for the 100 items of the full sheet.
