# Vocabulary Reduction for mBART-50 Translation

Code for compressing [mBART-50](https://huggingface.co/facebook/mbart-large-50-many-to-many-mmt) by vocabulary reduction: keeping only the subword tokens a language pair needs and remapping the embedding and LM-head rows. The main pair is English → Myanmar.

The repository holds two versions of the work. Each folder is the exact code behind one publication, so use the folder that matches the results you want to reproduce.

| Folder | Publication | What it contains |
|--------|-------------|------------------|
| [`conference_paper/`](conference_paper/) | *Symmetric and Asymmetric Vocabulary Compression for English–Myanmar Translation* (conference paper) | Jupyter notebooks, English → Myanmar: baseline, symmetric, asymmetric and modular reduction, the decoder vocabulary-size ablation (Table V) and the cross-lingual NLI retention analysis (Table VI). Results: [`conference_paper/results.md`](conference_paper/results.md). |
| [`thesis/`](thesis/) | *Symmetric and Asymmetric Vocabulary Reduction for English-Myanmar Translation* (master's thesis) | The `VocabReduction` Python package and scripts. Adds significance tests and three seeds, Myanmar syllable-level metrics, the frequency-threshold sweep, English → Thai and English → German, a second dataset (ALT), error analysis and encoder/decoder widening. Results: [`thesis/results.md`](thesis/results.md). |

Each folder has its own README with setup and run instructions:

- [`conference_paper/README.md`](conference_paper/README.md)
- [`thesis/README.md`](thesis/README.md)

## Highlights

English → Myanmar, threshold 10⁻⁶, after post fine-tuning (thesis Tables 5.2 and 5.5; the conference paper reports the same BLEU and parameter counts):

| Model | BLEU | Parameters | Vocabulary | GPU speedup |
|---|---|---|---|---|
| mBART-50 fine-tuned (baseline) | 26.90 | 610.88M | 250,054 | – |
| Symmetric, pruned after fine-tuning | 26.90 | 383.34M | 27,845 | 1.68× |
| Asymmetric | 22.02 | 395.43M | 26,133 (src) + 6,762 (tgt) | 1.75× |

- Symmetric pruning removes 89% of the vocabulary and 37.2% of the parameters with no significant loss in BLEU or TER.
- Asymmetric pruning is a little faster but loses 4.88 BLEU on Myanmar. The thesis traces this to the encoder vocabulary: keeping English and Myanmar tokens on the encoder recovers 26.94 BLEU (thesis Table 5.20).
- Decoder vocabulary size, not total parameter count, drives latency (paper Table V, thesis Table 5.9).
- A Hindi-trained NLI model keeps its zero-shot Myanmar accuracy after its vocabulary is cut to English–Myanmar (paper Table VI, thesis Table A.1).

## Why the two folders report different numbers

The thesis is an improved version of the conference paper. BLEU is unchanged, but the thesis recalculates TER and chrF++ on Myanmar syllables (segmented with myWord), adds extra evaluations (significance tests, three seeds, more language pairs and datasets), and re-measures latency with warm-up and 16 timed blocks for more reliable results. Each folder reproduces its own publication.

## Repository layout

```
README.md              this file
LICENSE                MIT, covers both folders
conference_paper/      notebooks behind the conference paper, results.md
thesis/                VocabReduction package and scripts behind the thesis, results.md
  VocabReduction/      library: data, models, metrics, builders
  scripts/             build, evaluate and analysis commands
```

## Acknowledgements

Myanmar syllable segmentation in `thesis/` uses [myWord](https://github.com/ye-kyaw-thu/myWord) by Ye Kyaw Thu, which is downloaded separately and not included here.

## License

MIT. See [LICENSE](LICENSE).
