"""Symmetric vocabulary reduction.

Two orders, selected with --order:

    prune_then_ft   prune the pretrained mBART, then fine-tune
                    symmetric-mbart-en-{lang}
                    symmetric-mbart-en-{lang}-ft
    ft_then_prune   fine-tune the full model, then prune
                    mbart-large-50-m2m-{lang}-ft
                    symmetric-mbart-ft-en-{lang}

Tau 1e-6 uses those names. The other thresholds in the sweep are 0, 1e-7,
1e-5, and 1e-4, written as mbart-{lang}-P0, P7, P5, and P4.

The kept vocabulary is the max of the English and target unigram
probabilities. Tau 0 keeps every token that occurred. The embedding stays
tied. Post fine-tuning runs only for prune_then_ft.

    python scripts/build.py symmetric --lang my --order prune_then_ft
    python scripts/build.py symmetric --lang my --order ft_then_prune --threshold 1e-5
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
    THRESHOLD_SUFFIX,
    TRAIN_SIZE,
    apply_threshold,
    finetune,
    force_added_tokens,
    LANG_CODES,
    language_code,
    load_bitext,
    load_parent,
    load_wikipedia,
    reduce_tokenizer,
    ensure_dir,
    refuse_existing,
    remap_tied_embeddings,
    token_probabilities,
    tokenize_bitext,
    tokenize_corpora,
)


def output_dirs(lang, order, threshold, root):
    """Directory names for the main threshold and the threshold sweep."""
    baseline_ft = root / f"mbart-large-50-m2m-{lang}-ft"
    if threshold == 1e-6:
        if order == "prune_then_ft":
            return root / f"symmetric-mbart-en-{lang}", root / f"symmetric-mbart-en-{lang}-ft", baseline_ft
        return root / f"symmetric-mbart-ft-en-{lang}", None, baseline_ft
    suffix = THRESHOLD_SUFFIX[threshold]
    if order == "prune_then_ft":
        return root / f"mbart-{lang}-{suffix}", root / f"mbart-{lang}-{suffix}-ft", baseline_ft
    return root / f"mbart-ft-{lang}-{suffix}", None, baseline_ft


def pre_finetune(model, tokenizer, lang, output_dir, seed=42):
    """Full-model fine-tune used only by ft_then_prune."""
    tokenizer.src_lang = "en_XX"
    tokenizer.tgt_lang = language_code(lang)
    tokenized = tokenize_bitext(load_bitext(lang), tokenizer, MAX_LENGTH)
    trainer = finetune(model, tokenizer, tokenized, output_dir, TRAIN_SIZE, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Baseline fine-tuned model saved to {output_dir}")
    return load_parent(str(output_dir))


def reduce(model, tokenizer, lang, threshold, output_dir):
    corpora = load_wikipedia(lang, SAMPLE_SIZE)
    tokenized = tokenize_corpora(tokenizer, corpora)
    probabilities, _any_count = token_probabilities(tokenized, len(tokenizer))
    combined = np.maximum(probabilities["source"], probabilities["target"])
    keep = apply_threshold(combined, threshold)
    force_added_tokens(keep, tokenizer)
    print(f"Retained tokens: {int(keep.sum()):,} of {len(tokenizer):,}")
    reduce_tokenizer(tokenizer, keep)
    tokenizer.save_pretrained(output_dir)
    remap_tied_embeddings(model, keep)
    model.save_pretrained(output_dir)
    print(f"Reduced model saved to {output_dir} (vocab_size={model.config.vocab_size:,})")
    return model, tokenizer


def post_finetune(model_dir, lang, output_dir, seed=42):
    model, tokenizer = load_parent(str(model_dir))
    tokenizer.src_lang = "en_XX"
    tokenizer.tgt_lang = language_code(lang)
    tokenized = tokenize_bitext(load_bitext(lang), tokenizer, MAX_LENGTH)
    finetune(model, tokenizer, tokenized, output_dir, TRAIN_SIZE, seed=seed)
    print(f"Post fine-tuning checkpoints are in {output_dir}")


def build(lang, order, threshold, root, force, seed=42, reuse_baseline=False):
    reduced_dir, ft_dir, baseline_dir = output_dirs(lang, order, threshold, root)
    print(f"Reduction order : {order}")
    print(f"Threshold       : {threshold}")
    print(f"Seed            : {seed}")
    print(f"Output directory: {reduced_dir}")
    if reuse_baseline and order != "ft_then_prune":
        raise SystemExit("--reuse-baseline applies only to --order ft_then_prune.")
    if order == "ft_then_prune" and not reuse_baseline:
        refuse_existing(baseline_dir, force)
    refuse_existing(reduced_dir, force)
    if order == "prune_then_ft":
        refuse_existing(ft_dir, force)
    if order == "ft_then_prune" and reuse_baseline:
        if not (baseline_dir / "config.json").is_file():
            raise SystemExit(f"No baseline fine-tune to reuse at {baseline_dir}.")
        print(f"Reusing baseline fine-tune at {baseline_dir}")
        model, tokenizer = load_parent(str(baseline_dir))
    elif order == "ft_then_prune":
        ensure_dir(baseline_dir)
        model, tokenizer = load_parent()
        model, tokenizer = pre_finetune(model, tokenizer, lang, baseline_dir, seed)
    else:
        model, tokenizer = load_parent()
        tokenizer.src_lang = "en_XX"
        tokenizer.tgt_lang = language_code(lang)
        print("Skipping baseline pre fine-tuning (order = prune_then_ft).")
    ensure_dir(reduced_dir)
    reduce(model, tokenizer, lang, threshold, reduced_dir)
    if order == "prune_then_ft":
        ensure_dir(ft_dir)
        print(f"Post fine-tuning input : {reduced_dir}")
        print(f"Post fine-tuning output: {ft_dir}")
        post_finetune(reduced_dir, lang, ft_dir, seed)
    else:
        print(f"Final pruned model is at {reduced_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default="my", choices=sorted(LANG_CODES))
    parser.add_argument("--order", default="prune_then_ft", choices=("prune_then_ft", "ft_then_prune"))
    parser.add_argument("--threshold", type=float, default=1e-6)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-baseline", action="store_true")
    return parser.parse_args()


def main():
    from VocabReduction.config import language_dir

    args = parse_args()
    if args.threshold not in THRESHOLD_SUFFIX:
        raise SystemExit(f"Threshold must be one of {sorted(THRESHOLD_SUFFIX)}.")
    print(f"Parent model: {PARENT_MODEL}")
    print(f"Epochs {EPOCHS}, batch {BATCH_SIZE}, lr {LEARNING_RATE}, max length {MAX_LENGTH}")
    build(
        args.lang,
        args.order,
        args.threshold,
        args.root or language_dir(args.lang),
        args.force,
        args.seed,
        args.reuse_baseline,
    )


if __name__ == "__main__":
    main()
