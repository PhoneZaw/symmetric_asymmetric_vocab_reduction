# Vocabulary Reduction for Multilingual Translation Models

This repository provides reproducible notebooks for **vocabulary reduction** — a model compression technique that shrinks multilingual translation models by retaining only the subword tokens relevant to a target language pair. We demonstrate the method on [mBART-50](https://huggingface.co/facebook/mbart-large-50-many-to-many-mmt) for **English → Myanmar** translation.

## Overview

Multilingual translation models like mBART-50 carry a 250k-token shared vocabulary covering 50 languages. When deploying for a single language pair, most of those tokens are never used, yet they consume substantial memory in the embedding matrix and LM head. Vocabulary reduction removes unused tokens and remaps the model's embedding layers, yielding a compact model with far fewer parameters and lower VRAM usage — while preserving translation quality after a short post fine-tuning stage.

We explore three complementary approaches:

| Approach | Notebook | Description |
|----------|----------|-------------|
| **Symmetric** | `Symmetric_Reduction.ipynb` | Builds a single shared bilingual vocabulary using the element-wise maximum of per-language token frequencies |
| **Asymmetric** | `Asymmetric_Reduction.ipynb` | Builds separate source (encoder) and target (decoder + LM head) vocabularies, breaking the shared-embedding design |
| **Modular** | `Symmetric_Modular.ipynb` | Packages the base model and language-pair tokenizers separately for multi-pair deployment |