"""English encoder and English-or-target decoder.

The encoder keeps English tokens at or above tau. The decoder keeps a token
when the max of the English and target probabilities is at or above tau.
Added tokens are kept on both sides. The source tokenizer is cut the same
way as in the asymmetric builder. The target tokenizer also drops added
tokens other than the specials and the two language codes.

The reduced model is written to asymmetric-mbart-en-en+{lang} and the
fine-tuned model to that path plus -ft, so the saved final model is

    asymmetric-mbart-en-en+{lang}-ft/final-model

--layout union-target keeps a token on the encoder when either language is
at or above tau, and keeps only the target language on the decoder. That
writes asymmetric-mbart-en+{lang}-{lang}-ft/final-model.

    python scripts/build.py widening --lang my --layout en-union
    python scripts/build.py widening --lang my --layout union-target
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


def build(lang, threshold, root, force, layout="en-union"):
    target_lang = language_code(lang)
    if layout == "en-union":
        reduced_dir = root / f"asymmetric-mbart-en-en+{lang}"
        ft_dir = root / f"asymmetric-mbart-en-en+{lang}-ft"
    elif layout == "union-target":
        reduced_dir = root / f"asymmetric-mbart-en+{lang}-{lang}"
        ft_dir = root / f"asymmetric-mbart-en+{lang}-{lang}-ft"
    else:
        raise SystemExit("layout must be en-union or union-target.")
    print(f"Output directory: {reduced_dir}")
    refuse_existing(reduced_dir, force)
    refuse_existing(ft_dir, force)
    ensure_dir(reduced_dir)

    from transformers import AutoTokenizer

    model, source_tokenizer = load_parent()
    target_tokenizer = AutoTokenizer.from_pretrained(PARENT_MODEL)
    print(f"Original vocabulary size: {len(source_tokenizer):,} tokens")

    corpora = load_wikipedia(lang, SAMPLE_SIZE)
    tokenized = tokenize_corpora(source_tokenizer, corpora)
    probabilities, _any_count = token_probabilities(tokenized, len(source_tokenizer))
    english = probabilities["source"] >= threshold
    target = probabilities["target"] >= threshold
    if layout == "en-union":
        keep_source = english.copy()
        keep_target = np.maximum(probabilities["source"], probabilities["target"]) >= threshold
    else:
        keep_source = english | target
        keep_target = target.copy()
    force_added_tokens(keep_source, source_tokenizer)
    force_added_tokens(keep_target, source_tokenizer)
    print(f"Retaining source: {int(keep_source.sum()):,} tokens out of {len(source_tokenizer):,}")
    print(f"Retaining target: {int(keep_target.sum()):,} tokens out of {len(source_tokenizer):,}")

    reduce_tokenizer(source_tokenizer, keep_source)
    source_tokenizer.save_pretrained(reduced_dir / "source_tokenizer")
    if layout == "en-union":
        essential = ("<s>", "<pad>", "</s>", "<unk>", "<mask>", SOURCE_LANG, target_lang)
        reduce_tokenizer(
            target_tokenizer,
            keep_target,
            essential_added=essential,
            additional_special_tokens=(SOURCE_LANG, target_lang),
        )
    else:
        reduce_tokenizer(target_tokenizer, keep_target)
        np.save(reduced_dir / "source_embedding_keep.npy", keep_source)
    target_tokenizer.save_pretrained(reduced_dir / "target_tokenizer")
    np.save(reduced_dir / "target_embedding_keep.npy", keep_target)
    model.save_pretrained(reduced_dir)
    print(f"Base model and decoder index saved to {reduced_dir}")

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    source_tokenizer = AutoTokenizer.from_pretrained(reduced_dir / "source_tokenizer")
    target_tokenizer = AutoTokenizer.from_pretrained(reduced_dir / "target_tokenizer")
    widened = AutoModelForSeq2SeqLM.from_pretrained(reduced_dir, ignore_mismatched_sizes=True)
    keep_target = np.load(reduced_dir / "target_embedding_keep.npy")
    source_tokenizer.src_lang = SOURCE_LANG
    target_tokenizer.tgt_lang = target_lang
    assemble_asymmetric(widened, source_tokenizer, target_tokenizer, keep_source, keep_target)

    tokenized_bitext = tokenize_bitext_pair(
        load_bitext(lang), source_tokenizer, target_tokenizer, MAX_LENGTH
    )
    ensure_dir(ft_dir)
    trainer = finetune(
        widened,
        source_tokenizer,
        tokenized_bitext,
        ft_dir,
        TRAIN_SIZE,
        label_pad_token_id=-100,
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
    parser.add_argument("--layout", default="en-union", choices=("en-union", "union-target"))
    parser.add_argument("--threshold", type=float, default=1e-6)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    from VocabReduction.config import language_dir

    args = parse_args()
    root = args.root or language_dir(args.lang)
    print(f"Parent model: {PARENT_MODEL}")
    print(f"Epochs {EPOCHS}, batch {BATCH_SIZE}, lr {LEARNING_RATE}, max length {MAX_LENGTH}")
    build(args.lang, args.threshold, root, args.force, args.layout)


if __name__ == "__main__":
    main()
