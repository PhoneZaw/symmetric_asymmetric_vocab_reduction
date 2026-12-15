"""Full mBART fine-tune.

The vocabulary is not reduced. The model is fine-tuned for 3 epochs on
100,000 English-target premises and saved to mbart-large-50-m2m-{lang}-ft.
That directory is the one ft_then_prune reloads.

    python scripts/build.py baseline --lang my
    python scripts/build.py baseline --lang de
"""

import argparse
from pathlib import Path

from VocabReduction.build.common import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    MAX_LENGTH,
    PARENT_MODEL,
    TRAIN_SIZE,
    finetune,
    LANG_CODES,
    language_code,
    load_bitext,
    ensure_dir,
    load_parent,
    refuse_existing,
    tokenize_bitext,
)


def build(lang, root, force, seed=42):
    output_dir = root / f"mbart-large-50-m2m-{lang}-ft"
    print(f"Parent model : {PARENT_MODEL}")
    print(f"Fine-tuned dir: {output_dir}")
    print(f"Seed          : {seed}")
    refuse_existing(output_dir, force)
    ensure_dir(output_dir)
    model, tokenizer = load_parent()
    print(f"Original vocabulary size: {len(tokenizer):,} tokens")
    print(f"Total parameters         : {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    tokenizer.src_lang = "en_XX"
    tokenizer.tgt_lang = language_code(lang)
    tokenized = tokenize_bitext(load_bitext(lang, TRAIN_SIZE), tokenizer, MAX_LENGTH)
    trainer = finetune(model, tokenizer, tokenized, output_dir, TRAIN_SIZE, seed=seed)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Fine-tuned baseline saved to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default="my", choices=sorted(LANG_CODES))
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    from VocabReduction.config import language_dir

    args = parse_args()
    print(f"Epochs {EPOCHS}, batch {BATCH_SIZE}, lr {LEARNING_RATE}, max length {MAX_LENGTH}")
    build(args.lang, args.root or language_dir(args.lang), args.force, args.seed)


if __name__ == "__main__":
    main()
