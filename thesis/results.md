# Thesis results

Headline numbers from the master's thesis *Symmetric and Asymmetric Vocabulary Reduction for English-Myanmar Translation*, produced by the `VocabReduction` package in this folder. Numbers are copied from the thesis; table numbers refer to it.

Setup: same parent model, data and threshold (10⁻⁶) as the conference paper. Evaluation uses the **1,670 unique premises** of the 5,010-pair myXNLI test split. TER, WER and the syllable metrics (Syl-BLEU, Syl-chrF++) are computed on Myanmar syllables from [myWord](https://github.com/ye-kyaw-thu/myWord); chrF is character 6-grams. Latency is the mean over 16 blocks of 100 sentences, after 20 warm-up sentences, with GPU synchronisation, on an NVIDIA DGX Spark (GB10). See Section 4.6 for the full protocol.

## Key findings

- **Symmetric pruning matches the baseline.** No significant BLEU or TER difference before or after fine-tuning (paired bootstrap, p ≥ 0.075). Over three seeds both symmetric variants stay within 0.13 points of the baseline on every metric (Tables 5.3 and 5.4).
- **37.2% smaller and about 1.7× faster on GPU.** Symmetric pruning gives 1.67–1.68× on GPU and 2.17× on CPU (Table 5.5, Section 5.4).
- **Asymmetric pruning is slightly faster but loses quality.** It reaches 1.75× but trails by 4.88 BLEU, significant on all five metrics (p ≤ 0.001) (Tables 5.3 and 5.5).
- **The asymmetric gap on Myanmar comes from the encoder vocabulary.** Widening the encoder to English + Myanmar raises BLEU from 22.02 to 26.94, slightly above the baseline (Table 5.20).
- **10⁻⁶ is the best threshold.** It is the smallest vocabulary (27,845 tokens) that keeps BLEU and chrF within 0.29 of the baseline in both pruning orders (Table 5.6).
- **The results hold on other pairs and data.** Symmetric pruning stays within 0.10 BLEU on English→Thai and English→German (Table 5.10) and within 0.09 BLEU on the ALT test set (Table 5.11).

## Translation quality after post fine-tuning (Table 5.2)

| Model | BLEU↑ | chrF↑ | Syl-BLEU↑ | Syl-chrF++↑ | TER↓ |
|---|---|---|---|---|---|
| mbart-large-50-m2m-ft | 26.90 | 53.76 | 37.84 | 54.27 | 48.88 |
| symmetric-mbart-ft-en-my | 26.90 | 53.64 | 37.75 | 54.15 | 48.94 |
| symmetric-mbart-en-my-ft | 26.69 | 53.47 | 37.73 | 53.98 | 49.24 |
| asymmetric-mbart-en-my-ft | 22.02 | 49.42 | 32.82 | 49.78 | 54.10 |

Before fine-tuning (Table 5.1): mbart-large-50-m2m scores 9.66 BLEU and 65.36 TER; symmetric-mbart-en-my scores 9.63 BLEU and 65.44 TER.

## Three training seeds (Table 5.4)

Mean over seeds 42, 21 and 84.

| Model | BLEU↑ | chrF↑ | Syl-BLEU↑ | Syl-chrF++↑ | TER↓ |
|---|---|---|---|---|---|
| mbart-large-50-m2m-ft | 26.78 | 53.68 | 37.78 | 54.20 | 48.82 |
| symmetric-mbart-ft-en-my | 26.74 | 53.55 | 37.67 | 54.07 | 48.93 |
| symmetric-mbart-en-my-ft | 26.76 | 53.62 | 37.78 | 54.13 | 48.95 |
| asymmetric-mbart-en-my-ft | 22.60 | 50.05 | 33.51 | 50.44 | 53.44 |

## Efficiency (Table 5.5)

| Model | Parameters | Vocab | VRAM (GiB)↓ | Latency (ms/sent)↓ | Speedup |
|---|---|---|---|---|---|
| mbart-large-50-m2m-ft | 610.88M | 250,054 | 2.36 | 418.56 | – |
| symmetric-mbart-ft-en-my | 383.34M | 27,845 | 1.50 | 249.58 | 1.68× |
| symmetric-mbart-en-my-ft | 383.34M | 27,845 | 1.51 | 250.91 | 1.67× |
| asymmetric-mbart-en-my-ft | 395.43M | 26,133 (src) + 6,762 (tgt) | 1.55 | 238.95 | 1.75× |

## Frequency threshold sweep, English→Myanmar (Table 5.6)

| τ | Vocab | Parameters | Prune-then-ft BLEU / chrF | Ft-then-prune BLEU / chrF |
|---|---|---|---|---|
| full | 250,054 | 610.88M | 26.90 / 53.76 | 26.90 / 53.76 |
| 0 | 83,275 | 440.10M | 26.90 / 53.71 | 26.91 / 53.77 |
| 10⁻⁷ | 43,650 | 399.52M | 26.73 / 53.68 | 26.88 / 53.72 |
| 10⁻⁶ | 27,845 | 383.34M | 26.69 / 53.47 | 26.90 / 53.64 |
| 10⁻⁵ | 11,551 | 366.65M | 26.28 / 53.22 | 24.60 / 51.36 |
| 10⁻⁴ | 2,416 | 357.30M | 23.54 / 50.91 | 9.54 / 32.47 |

## Decoder-vocabulary-size ablation (Table 5.9)

Encoder vocabulary fixed at 250,054 tokens.

| Model | BLEU↑ | chrF↑ | Parameters | Decoder vocab | Latency (ms/sent)↓ |
|---|---|---|---|---|---|
| mbart-large-50-m2m-ft | 26.90 | 53.76 | 610.88M (shared) | 250,054 | 418.56 |
| mbart-d-en-my-ft-full | 26.80 | 53.47 | 781.32M | 83,275 | 298.18 |
| mbart-d-en-my-ft | 26.50 | 53.37 | 667.80M | 27,845 | 255.26 |
| mbart-d-my-ft | 26.45 | 53.36 | 624.63M | 6,762 | 241.97 |
| mbart-d-my-P5-ft | 26.30 | 53.12 | 614.67M | 1,902 | 249.25 |
| mbart-d-my-P4-ft | 23.96 | 51.46 | 613.18M | 1,174 | 263.73 |

## Other language pairs, after fine-tuning (Table 5.10)

| Pair | Baseline BLEU | Symmetric BLEU | Asymmetric BLEU | Symmetric speedup |
|---|---|---|---|---|
| English→Myanmar | 26.90 | 26.69 | 22.02 | 1.67× |
| English→Thai | 9.09 | 8.99 | 7.84 | 1.66× |
| English→German | 30.43 | 30.50 | 29.09 | 1.66× |

## Widening the asymmetric vocabularies (Table 5.20)

| Model | Encoder | Decoder | BLEU↑ | chrF↑ |
|---|---|---|---|---|
| mbart-large-50-m2m-ft | full | full | 26.90 | 53.76 |
| asymmetric-mbart-en-my-ft | en | my | 22.02 | 49.42 |
| asymmetric-mbart-en+my-my-ft | en + my | my | 26.94 | 53.92 |
| asymmetric-mbart-en-en+my-ft | en | en + my | 23.35 | 50.51 |

## Zero-shot NLI, cross-lingual transfer retention (Table A.1)

| Model | Train | Test | Accuracy | F1 |
|---|---|---|---|---|
| mbart-nli-hi-ft | Hindi | Hindi | 69.68% | 69.60% |
| mbart-nli-hi-ft | Hindi | Myanmar | 66.63% | 66.63% |
| mbart-nli-hi-ft-en-my | Hindi | Myanmar | 66.43% | 66.42% |
| mbart-nli-my-ft | Myanmar | Myanmar | 71.92% | 71.81% |
