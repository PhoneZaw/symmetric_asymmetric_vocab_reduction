# Vocabulary Reduction for Multilingual Translation Models

This folder provides the reproducible notebooks behind the conference paper for **vocabulary reduction** — a model compression technique that shrinks multilingual translation models by retaining only the subword tokens relevant to a target language pair. We demonstrate the method on [mBART-50](https://huggingface.co/facebook/mbart-large-50-many-to-many-mmt) for **English → Myanmar** translation.

## Overview

Multilingual translation models like mBART-50 carry a 250k-token shared vocabulary covering 50 languages. When deploying for a single language pair, most of those tokens are never used, yet they consume substantial memory in the embedding matrix and LM head. Vocabulary reduction removes unused tokens and remaps the model's embedding layers, yielding a compact model with far fewer parameters and lower VRAM usage — while preserving translation quality after a short post fine-tuning stage.

## Reference Baseline

Before applying any vocabulary reduction, we reproduce the **unmodified mBART-50 baseline** and its fine-tuned counterpart on the myXNLI English→Myanmar corpus. The fine-tuned checkpoint it produces (`./mbart-large-50-m2m-ft`) is also the input to the `ft_then_prune` pipelines in the symmetric and asymmetric notebooks.

| Notebook | Description |
|----------|-------------|
| `Baseline_mBART.ipynb` | Loads the pretrained mBART-50, fine-tunes it on 100k myXNLI pairs, and evaluates both variants (BLEU / ChrF++ / TER and efficiency). Reference point for all reduction ratios reported in the other notebooks. |

## Reduction Approaches

We explore three complementary approaches:

| Approach | Notebook | Description |
|----------|----------|-------------|
| **Symmetric** | `Symmetric_Reduction.ipynb` | Builds a single shared bilingual vocabulary using the element-wise maximum of per-language token frequencies |
| **Asymmetric** | `Asymmetric_Reduction.ipynb` | Builds separate source (encoder) and target (decoder + LM head) vocabularies, breaking the shared-embedding design |
| **Modular** | `Symmetric_Modular.ipynb` | Packages the base model and language-pair tokenizers separately for multi-pair deployment |

## Additional Analyses

| Notebook | Description |
|----------|-------------|
| `Cross_Lingual_Transfer_Analysis.ipynb` | Checks whether task knowledge (NLI) acquired by fine-tuning in a high-resource pivot language (Hindi) survives after the pivot-language vocabulary is removed |
| `Decoder_Vocab_Size_Ablation.ipynb` | Isolates the effect of decoder vocabulary size on translation quality and latency by shrinking only the decoder embedding and LM head while keeping the encoder vocabulary fixed |