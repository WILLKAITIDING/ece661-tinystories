# Tiny Language Models: Architecture Exploration and Cross-Lingual Transfer to Amharic

Will Ding · Rachel Odonkor · Luel Hagos  
Duke University, ECE 661 (Fall 2026), final project, Team 32

TinyStories ([Eldan and Li, 2023](https://arxiv.org/abs/2305.07759)) showed that language
models with only a few million parameters can write coherent children's stories when the
training text is restricted to the vocabulary of a small child. This repository tests that
claim in three directions:

1. **Replication.** Do the released TinyStories models answer new factual, reasoning and
   context prompts, and do they copy their training data?
2. **Architectures.** At a fixed parameter budget, how do a modernised Transformer, deeper or
   wider GPT-Neo variants, and a recurrent model without attention compare?
3. **Amharic.** Does the recipe work for a low-resource language with rich morphology, and
   does an English TinyStories model give an Amharic one a head start?

Phase 1 was carried out by Will Ding, Phase 2 by Rachel Odonkor and Phase 3 by Luel Hagos.

## Key results

| Phase | Question | Result |
|---|---|---|
| 1. Replication | Do released models handle new prompts? | 20% of completions correct at 1M parameters, 73% at 33M. No model is always right, and there is no sign of copying. |
| 2. Architectures | Which design is best at 5M and 10M? | The modernised Transformer has the lowest perplexity (6.23 against 6.49 for GPT-Neo at 10M). Depth against width matters little. The recurrent minGRU is worst in quality; at 10M it is the fastest at generation. |
| 3. Amharic | Does transfer from English help? | Starting from the English checkpoint halves character-name errors at 8M (30% to 15%, three seeds). It improves consistency and not grammar. |

Across Phases 2 and 3, every model scores higher on grammar than on consistency, the pattern
the paper reports.

## Phase 1: Replicating TinyStories

Four released checkpoints complete 44 prompts with greedy decoding: 24 from Figures 9 to 11 of
the paper and 20 of our own. Each completion is labelled correct, partly correct or wrong.

| Checkpoint | Layers | Hidden | Non-embedding parameters | Factual | Reasoning | Context | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyStories-1M | 8 | 64 | 398K | 38% | 6% | 17% | 20% |
| TinyStories-8M | 8 | 256 | 6.3M | 62% | 56% | 42% | 55% |
| TinyStories-33M | 4 | 768 | 28.3M | 88% | 62% | 67% | 73% |
| TinyStories-1Layer-21M | 1 | 1024 | 12.6M | 56% | 31% | 25% | 39% |

<p align="center">
  <img src="results/examples/task2/fig9-11_our_results_by_category.png" width="95%" alt="Share of correct, partly correct and wrong completions by prompt category and model">
</p>

- Accuracy rises with model size. The one-layer model is close to the 8M model on facts and
  well behind it on context, the direction the paper's width-and-depth argument predicts.
- **Copying check** (Section 4.4 of the paper): 100 story openings per split, completed
  greedily. ROUGE-2 precision against the real ending is 0.13 to 0.17, and the closest training
  story scores 0.37 to 0.52. Results on training and validation openings are about equal.
- The labels were drafted by an AI assistant and reviewed by a team member, who changed 9 of
  176. Details are in `data/annotations/README.md`.

Tables and figures: `results/examples/task2/` and `results/examples/task3/`.

## Phase 2: Comparing architectures

Five architectures, each at about 5M and 10M non-embedding parameters, trained under the same
conditions: 100,000 TinyStories stories, 3 epochs, one seed.

| Architecture (10M) | Layers × width | Validation perplexity | Grammar | Creativity | Consistency | Generation (ms per token) |
|---|---|---:|---:|---:|---:|---:|
| Modern Transformer (RMSNorm, GEGLU, rotary positions, grouped-query attention) | 12 × 256 | **6.23** | 6.8 | 2.7 | 4.3 | 15 |
| GPT-Neo (baseline) | 12 × 256 | 6.49 | 6.7 | 2.5 | 4.1 | 15 |
| Shallow and wide | 8 × 320 | 6.53 | 6.7 | 2.5 | 4.1 | 12 |
| Deep and narrow | 22 × 192 | 6.65 | 6.4 | 2.6 | 4.2 | 24 |
| minGRU (recurrent, no attention) | 18 × 512 | 8.22 | 5.6 | 2.2 | 2.8 | **9** |

- Judge scores are from Gemini 3.6 Flash on 100 validation stories per model, on a scale of
  1 to 10.
- The 5M models rank the same way, with perplexities from 6.50 to 8.47.
- Validation perplexity was still falling after 3 epochs for every model, and the modern
  Transformer's lead over GPT-Neo narrowed each epoch.

Per-run configurations, training curves and generated stories: `results/phase2/`.

### Trained Model Checkpoints

The final trained checkpoints for all ten English language models are available on Google Drive (https://drive.google.com/drive/folders/15aYOKo4B97SdGZZM8KScDRmYqWGfBn6S?usp=drive_link).

The collection includes five architectures at approximately 5M and 10M non-embedding parameters:

- GPT-Neo baseline
- Deep-narrow Transformer
- Shallow-wide Transformer
- Modernized Transformer (RMSNorm, RoPE, GQA, GEGLU)
- minGRU

Each model directory contains the final trained weights, model configuration, and tokenizer files. The corresponding architecture implementations, training configurations, evaluation notebooks, and experimental results are available in this repository.

## Phase 3: Transfer to Amharic

**Corpus.** 50,000 Amharic children's stories written by Gemini 3.8 Flash, following the
TinyStories recipe: each prompt asks for one verb, one noun and one adjective from an 815-word
child vocabulary, plus random story features. Character names, their relation and the setting
are also drawn at random for every story, and three human-written Amharic stories show the
style. After cleaning, 48,452 stories are used for training and 983 are held out.

**Models.** GPT-Neo at three sizes (0.79M, 2.36M and 7.86M parameters with a 4,000-token
SentencePiece vocabulary). Each size is trained from random weights and from the matching
English TinyStories checkpoint, under identical training.

Scratch → transfer:

| Size | Seeds | Perplexity | Name drift | Judge consistency (1 to 10) |
|---|---:|---|---|---|
| 1M | 1 | 33.82 → 29.27 | 97.8% → 97.6% | 1.06 → 1.04 |
| 3M | 3 | 15.61 → 13.94 | 71.7% → 49.7% | 1.62 → 2.06 |
| 8M | 3 | 9.71 → 9.31 | 30.2% → 15.1% | 2.77 → 3.13 |

*Name drift* is the share of continuations that introduce a character name absent from the
story opening. It is measured automatically on 50 openings with 10 samples each. Perplexity is
the mean over seeds and name drift is pooled over seeds; the judge scored one seed per model.

<p align="center">
  <img src="results/examples/amharic/fig_drift.png" width="55%" alt="Name drift by model size, from scratch and with transfer">
</p>

- Transfer lowers name drift by 22 points at 3M (95% interval 18 to 26) and by 15 points at 8M
  (11 to 20). It has no effect at 1M.
- Transfer does not change grammar scores or the share of real Amharic words.
- An English baseline with the same data size, vocabulary size and training steps drifts less
  than Amharic from scratch; Amharic with transfer comes close to it at 8M (15.1% against
  13.3%).
- Generated continuations share no more 5-word sequences with the training set (3.5% to 6.0%)
  than held-out stories do (6.1%).
- Four native speakers rated 25 continuations blind. They score Gemini's text at 4.8 of 5 and
  model text between 2.5 and 3.2.

Details, statistics and the human ratings: `results/examples/amharic/` and
`results/examples/english/`. Input files and their sources: `data/amharic/`.

## Limitations

- **Phase 1.** 44 prompts and one decoding setting. Labels are AI-drafted and human-reviewed,
  not independent annotation. The released checkpoints were not scored by an LLM judge.
- **Phase 2.** One seed per architecture, and no model had converged after 3 epochs.
- **Phase 3.** The corpus is synthetic. On 66 human-translated Amharic stories, perplexity
  stays near 600 for every model, with or without transfer. The 1M results use one seed, and
  the human evaluation is small.
- **Judges.** Gemini models scored the stories in Phases 2 and 3, and in Phase 3 a Gemini model
  also wrote the corpus. The judge's consistency score is not independent of name drift.

## Repository structure

```text
configs/                 Experiment settings, one YAML file per task
data/
  prompts/               Evaluation prompts (24 from the paper, 20 ours)
  annotations/           Phase 1 labels and how they were made
  reference/             The paper's own completions and verdicts
  amharic/               Word list, generation prompt, sources of the test stories
src/tinystories_project/
  inference/             Model loading and text generation
  evaluation/            Prompt evaluation, ROUGE, LLM judge
scripts/                 Phase 1 runs and tables; Phase 2 training
  amharic/               Phase 3: corpus generation, training, evaluation
notebooks/               Phase 2 training and evaluation notebooks
results/
  examples/              Final tables and figures for Phases 1 and 3
  phase2/                Phase 2 configurations, metrics and generated stories
docs/                    Project proposal; guide to evaluating your own model
tests/                   Unit tests
```

## Installation

Python 3.11 or later. The code runs on CUDA, Apple Silicon or CPU.

```bash
git clone https://github.com/WILLKAITIDING/ece661-tinystories.git
cd ece661-tinystories
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,analysis,task3,training,judge]"
pytest
```

Models and datasets download on first use. `requirements-lock.txt` lists the exact versions
used. No model weights or large datasets are stored in the repository.

## Reproducing the results

**Phase 1**

```bash
python scripts/run_task1.py --config configs/task1.yaml
python scripts/run_task2.py --config configs/task2.yaml            # about 4 minutes
python scripts/make_task2_tables.py
python scripts/run_task3.py --config configs/task3.yaml            # about 16 minutes
python scripts/make_task3_tables.py --config configs/task3.yaml
```

**Phase 2**

Each run's configuration is saved with its results:

```bash
python scripts/train_phase2.py --config results/phase2/gpt_neo_10m/config.yaml
```

The notebooks in `notebooks/` run all ten models and the evaluation.

**Phase 3**

```bash
cd scripts/amharic
export DATA=/path/to/data RUNS=/path/to/runs
A=../../data/amharic

python generate_stories.py --words $A/amharic_wordlist.csv --template $A/generation_prompt.txt \
    --n 50000 --out $DATA/stories.jsonl                       # needs GEMINI_API_KEY
python clean_corpus.py $DATA/stories.jsonl --out $DATA/clean
python train_tokenizer.py --train $DATA/clean/train.txt --valid $DATA/clean/valid.txt \
    --out $DATA/tokenizers --sizes 4000
bash run_all.sh                                               # all training runs
python eval_quality.py --runs $RUNS --valid $DATA/clean/valid.jsonl \
    --train $DATA/clean/train.jsonl --names names.csv --out $RUNS/quality
python copy_check.py --runs $RUNS --train $DATA/clean/train.jsonl
python judge_gemini.py $RUNS/quality/completions.jsonl --out $RUNS/quality   # needs GEMINI_API_KEY
python analyze.py --runs $RUNS
```

`run_english.sh` builds the English baseline in the same way. Every script documents its
options with `--help`.

To evaluate a model of your own with the Phase 1 pipeline, see
[`docs/using_your_own_model.md`](docs/using_your_own_model.md).

## Use of AI tools

- **Data.** Gemini 3.8 Flash wrote the synthetic Amharic corpus. Gemini models were also used
  to adapt and translate the word list.
- **Evaluation.** Gemini 3.6 Flash and Gemini 3.1 Pro scored generated stories.
- **Code and text.** Parts of the code, the draft labels of Phase 1 and the documentation were
  written with an AI coding assistant (Claude) and reviewed by the team.

## References

1. R. Eldan and Y. Li. *TinyStories: How Small Can Language Models Be and Still Speak Coherent
   English?* arXiv:2305.07759, 2023.
2. S. Black et al. *GPT-Neo: Large Scale Autoregressive Language Modeling with
   Mesh-Tensorflow.* Zenodo, 2021.
3. L. Feng et al. *Were RNNs All We Needed?* arXiv:2410.01201, 2024.
4. J. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.*
   arXiv:2104.09864, 2021.
5. T. Kudo and J. Richardson. *SentencePiece: A Simple and Language Independent Subword
   Tokenizer and Detokenizer for Neural Text Processing.* EMNLP: System Demonstrations, 2018.

The example stories in the Amharic generation prompt come from StoryWeaver and the African
Storybook initiative under Creative Commons Attribution licences; credits are in
`data/amharic/README.md`.

## License

The code is released under the MIT License (see `LICENSE`). Third-party stories keep their
original licences.
