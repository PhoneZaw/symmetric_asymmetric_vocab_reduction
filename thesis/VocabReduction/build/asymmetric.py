"""Asymmetric vocabulary reduction.

English tokens at or above tau stay on the encoder. Target-language tokens
at or above tau stay on the decoder. The two embeddings are no longer tied.
Post fine-tuning uses separate tokenizers and saves final-model, including
the keep masks and asym_mbart_ft.pt. This is the only builder that reloads
the checkpoint with the best eval loss.

    python scripts/build.py asymmetric --lang my
    python scripts/build.py asymmetric --lang th --threshold 1e-6
"""

import argparse
from pathlib import Path

import numpy as np

from VocabReduction.build.common import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    MAX_LENGTH,
    PARENT_MODEL,
    SAMPLE_SIZE,
    SOURCE_LANG,
    TRAIN_SIZE,
    assemble_asymmetric,
    finetune,
    force_added_tokens,
    LANG_CODES,
    language_code,
    load_bitext,
    load_parent,
    load_wikipedia,
    ensure_dir,
    reduce_tokenizer,
    refuse_existing,
    save_asymmetric_final,
    token_probabilities,
    tokenize_bitext_pair,
    tokenize_corpora,
)


def keep_masks(tokenizer, lang, threshold):
    corpora = load_wikipedia(lang, SAMPLE_SIZE)
    tokenized = tokenize_corpora(tokenizer, corpora)
    probabilities, _any_count = token_probabilities(tokenized, len(tokenizer))
    keep_source = probabilities["source"] >= threshold
    keep_target = probabilities["target"] >= threshold
    force_added_tokens(keep_source, tokenizer)
    force_added_tokens(keep_target, tokenizer)
    print(f"Retaining source: {int(keep_source.sum()):,} tokens out of {len(tokenizer):,}")
    print(f"Retaining target: {int(keep_target.sum()):,} tokens out of {len(tokenizer):,}")
    return keep_source, keep_target


def build(lang, threshold, root, force, seed=42):
    target_lang = language_code(lang)
    reduced_dir = root / f"asymmetric-mbart-en-{lang}"
    ft_dir = root / f"asymmetric-mbart-en-{lang}-ft"
    print(f"Seed: {seed}")
    refuse_existing(reduced_dir, force)
    refuse_existing(ft_dir, force)
    ensure_dir(reduced_dir)

    from transformers import AutoTokenizer

    model, source_tokenizer = load_parent()
    target_tokenizer = AutoTokenizer.from_pretrained(PARENT_MODEL)
    source_tokenizer.src_lang = SOURCE_LANG
    source_tokenizer.tgt_lang = SOURCE_LANG
    target_tokenizer.src_lang = target_lang
    target_tokenizer.tgt_lang = target_lang
    print(f"Original vocabulary size: {len(source_tokenizer):,} tokens")

    keep_source, keep_target = keep_masks(source_tokenizer, lang, threshold)
    reduce_tokenizer(source_tokenizer, keep_source)
    reduce_tokenizer(target_tokenizer, keep_target)
    source_tokenizer.save_pretrained(reduced_dir / "source_tokenizer")
    target_tokenizer.save_pretrained(reduced_dir / "target_tokenizer")
    np.save(reduced_dir / "source_embedding_keep.npy", keep_source)
    np.save(reduced_dir / "target_embedding_keep.npy", keep_target)
    model.save_pretrained(reduced_dir)
    print(f"Base model and embedding indices saved to {reduced_dir}")

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    source_tokenizer = AutoTokenizer.from_pretrained(reduced_dir / "source_tokenizer")
    target_tokenizer = AutoTokenizer.from_pretrained(reduced_dir / "target_tokenizer")
    asym_model = AutoModelForSeq2SeqLM.from_pretrained(reduced_dir, ignore_mismatched_sizes=True)
    keep_source = np.load(reduced_dir / "source_embedding_keep.npy")
    keep_target = np.load(reduced_dir / "target_embedding_keep.npy")
    source_tokenizer.src_lang = SOURCE_LANG
    source_tokenizer.tgt_lang = SOURCE_LANG
    target_tokenizer.src_lang = target_lang
    target_tokenizer.tgt_lang = target_lang
    assemble_asymmetric(asym_model, source_tokenizer, target_tokenizer, keep_source, keep_target)

    tokenized = tokenize_bitext_pair(
        load_bitext(lang), source_tokenizer, target_tokenizer, MAX_LENGTH
    )
    ensure_dir(ft_dir)
    trainer = finetune(
        asym_model,
        source_tokenizer,
        tokenized,
        ft_dir,
        TRAIN_SIZE,
        label_pad_token_id=-100,
        load_best=True,
        seed=seed,
    )
    save_asymmetric_final(
        trainer,
        source_tokenizer,
        target_tokenizer,
        ft_dir / "final-model",
        keep_source,
        keep_target,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default="my", choices=sorted(LANG_CODES))
    parser.add_argument("--threshold", type=float, default=1e-6)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    from VocabReduction.config import language_dir

    args = parse_args()
    print(f"Parent model: {PARENT_MODEL}")
    print(f"Epochs {EPOCHS}, batch {BATCH_SIZE}, lr {LEARNING_RATE}, max length {MAX_LENGTH}")
    build(args.lang, args.threshold, args.root or language_dir(args.lang), args.force, args.seed)


if __name__ == "__main__":
    main()
