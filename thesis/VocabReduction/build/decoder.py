"""Decoder-only vocabulary reduction.

The encoder tokenizer and encoder embedding stay at the full mBART size.
The decoder vocabulary is one of:

    full_en_my       every token that occurs in English or Myanmar
    filtered_en_my   max(P_en, P_my) >= tau
    my_only          P_my >= tau

The output names are mbart-d-en-my-full, mbart-d-en-my, and mbart-d-my.
my_only at 1e-5 and 1e-4 uses mbart-d-my-P5 and mbart-d-my-P4, which are
the same procedure with those thresholds.

Only en_XX, my_MM, and the special-token map are forced in. The reduced
target tokenizer also drops added tokens other than those.

    python scripts/build.py decoder --source my_only --threshold 1e-6
    python scripts/build.py decoder --source full_en_my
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
    assemble_decoder_only,
    finetune,
    force_decoder_specials,
    load_bitext,
    load_parent,
    load_wikipedia_split,
    ensure_dir,
    reduce_tokenizer,
    refuse_existing,
    save_asymmetric_final,
    token_probabilities,
    tokenize_bitext_pair,
    tokenize_corpora,
)


TARGET_LANG = "my_MM"
ESSENTIAL = ("<s>", "<pad>", "</s>", "<unk>", "<mask>", SOURCE_LANG, TARGET_LANG)


def directory_name(source, threshold):
    if source == "full_en_my":
        return "mbart-d-en-my-full"
    if source == "filtered_en_my":
        return "mbart-d-en-my"
    if source == "my_only" and threshold == 1e-6:
        return "mbart-d-my"
    if source == "my_only" and threshold == 1e-5:
        return "mbart-d-my-P5"
    if source == "my_only" and threshold == 1e-4:
        return "mbart-d-my-P4"
    raise SystemExit(
        "my_only supports thresholds 1e-6, 1e-5, and 1e-4. "
        "full_en_my and filtered_en_my have one output name each."
    )


def decoder_mask(tokenizer, source, threshold):
    corpora = {}
    if source in {"full_en_my", "filtered_en_my"}:
        corpora["source"] = load_wikipedia_split("en", SAMPLE_SIZE)
    corpora["target"] = load_wikipedia_split("my", SAMPLE_SIZE)
    tokenized = tokenize_corpora(tokenizer, corpora)
    probabilities, any_count = token_probabilities(tokenized, len(tokenizer))
    if source == "full_en_my":
        keep = any_count.copy()
    elif source == "filtered_en_my":
        combined = np.maximum(probabilities["source"], probabilities["target"])
        keep = combined >= threshold
    else:
        keep = probabilities["target"] >= threshold
    force_decoder_specials(keep, tokenizer, SOURCE_LANG, TARGET_LANG)
    print(f"Retained decoder tokens: {int(keep.sum()):,} of {len(tokenizer):,}")
    return keep


def build(source, threshold, root, force):
    name = directory_name(source, threshold)
    reduced_dir = root / name
    ft_dir = root / f"{name}-ft"
    print(f"Decoder vocab source: {source}")
    print(f"Output directory    : {reduced_dir}")
    refuse_existing(reduced_dir, force)
    refuse_existing(ft_dir, force)
    ensure_dir(reduced_dir)

    from transformers import AutoTokenizer

    model, source_tokenizer = load_parent()
    target_tokenizer = AutoTokenizer.from_pretrained(PARENT_MODEL)
    print(f"Original vocabulary size: {len(source_tokenizer):,} tokens")

    keep_target = decoder_mask(source_tokenizer, source, threshold)
    source_tokenizer.save_pretrained(reduced_dir / "source_tokenizer")
    reduce_tokenizer(
        target_tokenizer,
        keep_target,
        essential_added=ESSENTIAL,
        additional_special_tokens=(SOURCE_LANG, TARGET_LANG),
    )
    target_tokenizer.save_pretrained(reduced_dir / "target_tokenizer")
    np.save(reduced_dir / "target_embedding_keep.npy", keep_target)
    model.save_pretrained(reduced_dir)
    print(f"Base model and decoder index saved to {reduced_dir}")

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    source_tokenizer = AutoTokenizer.from_pretrained(reduced_dir / "source_tokenizer")
    target_tokenizer = AutoTokenizer.from_pretrained(reduced_dir / "target_tokenizer")
    reduced = AutoModelForSeq2SeqLM.from_pretrained(reduced_dir, ignore_mismatched_sizes=True)
    keep_target = np.load(reduced_dir / "target_embedding_keep.npy")
    source_tokenizer.src_lang = SOURCE_LANG
    target_tokenizer.tgt_lang = TARGET_LANG
    assemble_decoder_only(reduced, target_tokenizer, keep_target)

    tokenized = tokenize_bitext_pair(
        load_bitext("my"), source_tokenizer, target_tokenizer, MAX_LENGTH
    )
    ensure_dir(ft_dir)
    trainer = finetune(
        reduced,
        source_tokenizer,
        tokenized,
        ft_dir,
        TRAIN_SIZE,
        label_pad_token_id=-100,
    )
    save_asymmetric_final(
        trainer,
        source_tokenizer,
        target_tokenizer,
        ft_dir / "final-model",
        keep_target=keep_target,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="my_only",
        choices=("full_en_my", "filtered_en_my", "my_only"),
    )
    parser.add_argument("--threshold", type=float, default=1e-6)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    from VocabReduction.config import language_dir

    args = parse_args()
    root = args.root or language_dir("my")
    print(f"Parent model: {PARENT_MODEL}")
    print(f"Epochs {EPOCHS}, batch {BATCH_SIZE}, lr {LEARNING_RATE}, max length {MAX_LENGTH}")
    build(args.source, args.threshold, root, args.force)


if __name__ == "__main__":
    main()
