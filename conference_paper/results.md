# Conference paper results

Headline numbers from *Symmetric and Asymmetric Vocabulary Compression for English–Myanmar Translation*, produced by the notebooks in this folder. Numbers are copied from the published tables; table numbers refer to the paper.

Setup: `facebook/mbart-large-50-many-to-many-mmt`, English→Myanmar, frequency threshold 10⁻⁶ on 100k-sentence Wikipedia samples, 3 epochs of post fine-tuning on 100k myXNLI pairs, evaluation on the myXNLI test split (5,010 pairs). Latency is end-to-end per sentence on 100 test samples, on an NVIDIA DGX Spark (GB10).

## Key findings

- **Symmetric pruning keeps quality.** Pruned after fine-tuning, it matches the fine-tuned baseline at 26.90 BLEU (Table III).
- **It is much cheaper to run.** 37.2% fewer parameters, 37.1% less peak VRAM and 42.3% lower latency (1.73×) than the fine-tuned baseline (Table IV).
- **Asymmetric pruning is fastest but loses quality.** It has the lowest latency (174.09 ms/sentence, 1.83×) but trails the baseline by 4.88 BLEU (Tables III and IV).
- **Decoder vocabulary size drives latency.** With the encoder fixed at the full vocabulary, shrinking the decoder from 250,054 to 6,762 tokens lowers latency from 318.25 to 206.14 ms/sentence while BLEU stays between 26.45 and 26.90 (Table V).
- **Cross-lingual task knowledge survives pruning.** A Hindi-trained NLI model scores 66.65% on Myanmar, and 66.45% after its vocabulary is cut to English–Myanmar (Table VI).

## Translation quality before post fine-tuning (Table II)

| Model | BLEU↑ | ChrF++↑ | TER↓ |
|---|---|---|---|
| mbart-large-50-m2m | 9.66 | 38.66 | 252.07 |
| symmetric-mbart-en-my | 9.63 | 38.53 | 251.91 |

## Translation quality after post fine-tuning (Table III)

| Model | BLEU↑ | ChrF++↑ | TER↓ |
|---|---|---|---|
| mbart-large-50-m2m-ft | 26.90 | 43.69 | 86.53 |
| symmetric-mbart-en-my-ft | 26.69 | 43.44 | 86.67 |
| symmetric-mbart-ft-en-my | 26.90 | 43.62 | 86.49 |
| asymmetric-mbart-en-my-ft | 22.02 | 39.75 | 89.79 |

## Efficiency (Table IV)

| Model | Parameters | Vocab | VRAM (GB) | Latency (ms/sent)↓ |
|---|---|---|---|---|
| mbart-large-50-m2m-ft | 610.88M | 250,054 | 2.29 | 318.25 |
| symmetric-mbart-ft-en-my | 383.34M | 27,845 | 1.44 | 183.69 |
| asymmetric-mbart-en-my-ft | 395.43M | 26,133 (src) + 6,762 (tgt) | 1.52 | 174.09 |

## Decoder-vocabulary-size ablation (Table V)

Encoder vocabulary fixed at 250,054 tokens.

| Model | BLEU↑ | Parameters | Decoder vocab | Latency (ms/sent)↓ |
|---|---|---|---|---|
| mbart-large-50-m2m-ft | 26.90 | 610.88M (shared) | 250,054 | 318.25 |
| mbart-d-en-my-ft-full | 26.80 | 781.32M | 83,275 | 253.94 |
| mbart-d-en-my-ft | 26.50 | 667.80M | 27,845 | 213.10 |
| mbart-d-my-ft | 26.45 | 624.63M | 6,762 | 206.14 |

## Zero-shot NLI, cross-lingual transfer retention (Table VI)

| Model | Train | Test | Accuracy | F1 |
|---|---|---|---|---|
| mbart-nli-hi-ft | Hindi | Hindi | 69.70% | 69.62% |
| mbart-nli-hi-ft | Hindi | Myanmar | 66.65% | 66.65% |
| mbart-nli-hi-ft-en-my | Hindi | Myanmar | 66.45% | 66.44% |
| mbart-nli-my-ft | Myanmar | Myanmar | 71.92% | 71.81% |

`mbart-nli-hi-ft-en-my` is the Hindi-trained model after its vocabulary is reduced to English–Myanmar tokens.
