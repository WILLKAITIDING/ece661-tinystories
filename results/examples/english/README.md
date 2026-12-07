# English baseline (Phase 3)

Outputs of `scripts/amharic/run_english.sh`. The same three GPT-Neo sizes are trained from
scratch on English TinyStories under the conditions of the Amharic runs. The baseline shows
which weaknesses of the Amharic models also appear in English at this model size and amount of
data.

What is matched to the Amharic runs: 48,452 training and 983 validation stories, a 4,000-token
SentencePiece vocabulary, the parameter counts (0.79M, 2.36M and 7.86M) and 7,110 training
steps. The stories are a random sample of the original TinyStories, restricted to stories of
100 to 220 words. There is no transfer arm: every English model is trained from scratch.

## Files

| File | Contents | Written by |
|---|---|---|
| `report.txt` | How the sample was drawn | `prepare_english.py` |
| `en_names.csv` | The 100 most common character names in the sample | `prepare_english.py` |
| `results.csv` | Loss, perplexity and bits per byte for the 7 runs | `summarize_runs.py` |
| `quality.csv` | Name drift, share of real words and length of the continuations | `eval_quality.py` |
| `copy_check.csv` | Overlap between the continuations and the training stories | `copy_check.py` |
| `judge_summary.csv` | Mean Gemini judge scores, 1 to 10 | `judge_gemini.py --language English` |
| `drift_control.txt` | Name drift after two corrections to the English name list | `drift_control.py` |

`run_english.sh` runs everything except the judge and the drift control.

## Name drift

Name drift is the share of continuations that introduce a character name that was not in the
opening. All models below are trained from scratch unless the column says transfer. Values are
means over the seeds.

| Size | Seeds | English | English, uncommon-name openings | Amharic | Amharic, transfer |
|---|---|---|---|---|---|
| 1M | 1 | 55.2% | 77.1% | 97.8% | 97.6% |
| 3M | 3 | 28.9% | 36.8% | 71.7% | 49.7% |
| 8M | 3 | 13.3% | 16.8% | 30.2% | 15.1% |

- Drift falls by about half with each size step in both languages.
- At every size the Amharic model trained from scratch drifts more often than the English
  one, about twice as often at 3M and 8M.
- The Amharic transfer model at 8M is close to the English model of the same size.

The two name lists are not built the same way. The Amharic stories were generated from a fixed
name list that is used evenly. The English list is taken from the sample, where a few names
are very common (Lily is in 17.7% of the stories), so a model that writes a common name is
often right by chance. `drift_control.txt` therefore also gives drift for the 21 of 50 openings
that contain none of the six most common names. That column is the closer match to the
Amharic numbers. The same file removes three list entries that are not names (End, Baby,
Bear), which changes drift by less than one percentage point.

## Gemini judge

Scores from 1 to 10 for the seed-0 models, English next to Amharic from scratch.

| Model | Grammar (English) | Grammar (Amharic) | Consistency (English) | Consistency (Amharic) |
|---|---|---|---|---|
| 1M | 2.57 | 2.59 | 1.24 | 1.06 |
| 3M | 4.14 | 3.60 | 1.91 | 1.62 |
| 8M | 5.84 | 4.76 | 2.60 | 2.77 |
| Reference | 9.88 | 9.60 | 9.42 | 9.68 |

- Consistency is low in both languages and within 0.3 points at every size.
- Grammar is higher in English at 3M and 8M.
- The raw scores are not on the same footing in the two languages. The English reference
  continuations come from TinyStories and score 5.12 on creativity and 8.20 on naturalness.
  The Amharic reference continuations were written by Gemini 3.8 Flash, a model of the same
  family as the judge (Gemini 3.1 Pro), and score 7.82 and 9.36.

## Other measures

- Perplexity is 15.24, 8.74 and 6.32 for 1M, 3M and 8M (Amharic from scratch: 33.82, 15.61 and
  9.71). The two languages cannot be compared on perplexity, because it is counted per token
  and the tokens differ: one Amharic token covers 7.8 bytes of text on average and one English
  token 4.1. Bits per byte cannot be compared either, because an Amharic letter takes three
  bytes.
- 99.5% to 99.8% of the generated English words occur in the training stories (Amharic: 94% to
  98%).
- English continuations share more 5-word sequences with the training stories (18% to 27%)
  than Amharic ones (3% to 6%). The held-out reference continuations do too (27.6% against
  6.1%), and in both languages every model is below its reference. Of the 3,498 English
  continuations, one takes more than half of its 5-word sequences from a single training
  story.
