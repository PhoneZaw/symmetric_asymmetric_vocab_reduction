# mBART-50 vocabulary reduction

This package builds the reduced mBART-50 checkpoints and scores them. The library is `VocabReduction/`. The commands you run are in `scripts/`.

Languages are Myanmar, Thai, and German. The parent translation checkpoint is `facebook/mbart-large-50-many-to-many-mmt`. The NLI upper bound uses `facebook/mbart-large-50`.

## Layout

```
VocabReduction/          library: data, models, metrics, builders
scripts/evaluate.py      BLEU, chrF, and syllable TER
scripts/syllables.py     syllable BLEU, chrF, and chrF++
scripts/significance.py  paired bootstrap for the main Myanmar table
scripts/efficiency.py    parameter count, peak VRAM, and latency
scripts/tokens.py        mean generated token count
scripts/examples.py      hand-checked sentences
scripts/errors.py        syllable WER and error counts
scripts/plots.py         figures from the score files
scripts/nli_eval.py      NLI accuracy and macro F1
scripts/build.py         train or reduce a checkpoint
```

Checkpoints are read from `models/` unless `MBART_MODELS` is set. The layout is one folder per direction (`en-my/`, `en-th/`, `en-de/`) plus `nli/`. Scores are written to `results/` unless `MBART_RESULTS` is set. Test sets are downloaded from the Hub once and cached in `results/datasets` unless `MBART_DATA` is set.

## Setup

Run every command in this README from the `thesis/` folder (`cd thesis` from the repository root), so that `third_party/`, `models/` and `results/` end up inside it.

Myanmar syllable breaks use [myWord](https://github.com/ye-kyaw-thu/myWord). Download it first. Importing `VocabReduction.syllables`, `VocabReduction.metrics`, or `VocabReduction.errors` fails without it, so `evaluate.py`, `syllables.py`, `significance.py`, `errors.py`, and `examples.py` cannot start. `third_party/` is in `.gitignore`, so the clone is not committed.

```bash
git clone --depth 1 https://github.com/ye-kyaw-thu/myWord.git third_party/myWord
```

To keep myWord somewhere else, set `MBART_MYWORD` to the directory that contains `syl_segment.py`.

Then install the requirements and check that the models are found:

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python scripts/evaluate.py --list
```

## Checkpoints

The fine-tuned checkpoints are not part of this repository, and `models/` is in `.gitignore`. To score models, build them first with `scripts/build.py` (see below), which writes them to the layout that `scripts/evaluate.py` expects. Only the public parent models are downloaded from the Hugging Face Hub.

## Build a model

Building refuses to replace a directory that already exists. Pass `--force` only when that replacement is intended. A full fine-tune is 3 epochs, batch 32, length 96, and learning rate `2e-5`.

```bash
python scripts/build.py baseline --lang my
python scripts/build.py symmetric --lang my --order prune_then_ft --threshold 1e-6
python scripts/build.py symmetric --lang my --order ft_then_prune --threshold 1e-5
python scripts/build.py asymmetric --lang th
python scripts/build.py decoder --source my_only --threshold 1e-6
python scripts/build.py widening --lang my --layout en-union
python scripts/build.py widening --lang my --layout union-target
python scripts/build.py nli --lang hi
python scripts/build.py nli --lang hi --stage reduce
python scripts/build.py nli --lang my
```

`en-union` keeps English on the encoder and English-or-target tokens on the decoder. `union-target` keeps English-or-target tokens on the encoder and target tokens on the decoder. Tau `1e-6` uses the main names. The other symmetric thresholds are `0`, `1e-7`, `1e-5`, and `1e-4` (`P0`, `P7`, `P5`, `P4`).

The NLI models start from `facebook/mbart-large-50` and are written under `nli/`. `--lang hi` fine-tunes on 100,000 Hindi XNLI examples and `--lang my` on 100,000 myXNLI examples, the upper bound. `--stage reduce` cuts the fine-tuned Hindi model to English-Myanmar tokens with the symmetric method and does not train again. `scripts/nli_eval.py` then scores Hindi on Hindi, and all three models on Myanmar.

## Score a model

Generation uses 5 beams, early stopping, and a maximum length of 200. A prediction file that already exists is scored as it is.

```bash
python scripts/evaluate.py --suite quality-my-after
python scripts/syllables.py
python scripts/significance.py --kind sentence
python scripts/significance.py --kind syllable
python scripts/efficiency.py --suite efficiency-my
python scripts/tokens.py --suite quality-my-after
python scripts/errors.py
python scripts/plots.py
```

Sentence BLEU uses FLORES-200 tokenization. chrF is character 6-grams only (`word_order=0`). TER and the syllable metrics break Myanmar with myWord, keep Latin words and numbers whole, and keep case. Syllable BLEU treats those tokens as the BLEU tokens. Syllable chrF keeps the spaces between them. Syllable chrF++ uses those tokens as its word n-grams.

The main-table baseline is the full mBART row. The paired test draws 1,000 resamples with seed 12345.
