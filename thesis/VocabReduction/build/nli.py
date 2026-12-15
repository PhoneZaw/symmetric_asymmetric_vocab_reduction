"""NLI models for the cross-lingual retention check.

These are trained from facebook/mbart-large-50, not the many-to-many
translation checkpoint. NLI is framed as generation: the input is
"Premise: ... Hypothesis: ..." in the training language and the target is
one English label word.

    --stage train    fine-tune on 100,000 NLI examples of --lang
                     hi: XNLI Hindi, written to nli/mbart-nli-hi-ft
                     my: myXNLI, written to nli/mbart-nli-my-ft (upper bound)
    --stage reduce   cut a fine-tuned model to English-Myanmar tokens
                     nli/mbart-nli-{lang}-ft/checkpoint-9375
                     -> nli/mbart-nli-{lang}-ft-en-my

The reduction is the symmetric one: max of the English and Myanmar
Wikipedia probabilities at or above tau, plus en_XX, my_MM, and the special
tokens. Every other language code is dropped. No training follows it.

    python scripts/build.py nli --lang hi
    python scripts/build.py nli --lang hi --stage reduce
    python scripts/build.py nli --lang my
"""

import argparse
from pathlib import Path

import numpy as np

from VocabReduction.build.common import (
    SAMPLE_SIZE,
    ensure_dir,
    force_decoder_specials,
    load_wikipedia,
    reduce_tokenizer,
    refuse_existing,
    remap_tied_embeddings,
    token_probabilities,
    tokenize_corpora,
)
from VocabReduction.config import NLI_PARENT, nli_dir


MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 2e-5
TRAIN_SIZE = 100_000
LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}
TRAIN_LANGS = {"hi": "hi_IN", "my": "my_MM"}
LABEL_LANG = "en_XX"
FINAL_CHECKPOINT = "checkpoint-9375"
RETAIN_LANGS = ("en_XX", "my_MM")
ESSENTIAL = ("<s>", "<pad>", "</s>", "<unk>", "<mask>", *RETAIN_LANGS)


def label_text(value):
    if isinstance(value, str) and value.strip().lower() in LABELS.values():
        return value.strip().lower()
    return LABELS[int(value)]


def load_nli(lang):
    """Premise, hypothesis, and label columns for one training language."""
    from datasets import load_dataset

    if lang == "my":
        return load_dataset("akhtet/myanmar-xnli"), "sentence1_my", "sentence2_my"
    return load_dataset("xnli", lang), "premise", "hypothesis"


def train(lang, output_dir):
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(NLI_PARENT)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLI_PARENT)
    dataset, premise_key, hypothesis_key = load_nli(lang)

    def preprocess(examples):
        tokenizer.src_lang = TRAIN_LANGS[lang]
        tokenizer.tgt_lang = LABEL_LANG
        inputs = [
            f"Premise: {premise} Hypothesis: {hypothesis}"
            for premise, hypothesis in zip(examples[premise_key], examples[hypothesis_key])
        ]
        targets = [label_text(label) for label in examples["label"]]
        return tokenizer(inputs, text_target=targets, max_length=MAX_LENGTH, truncation=True)

    tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset["train"].column_names)
    print(f"Train examples: {len(tokenized['train']):,}")
    print(f"Validation examples: {len(tokenized['validation']):,}")
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=str(output_dir),
            eval_strategy="epoch",
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            optim="adamw_torch",
            fp16=False,
            bf16=True,
            tf32=True,
            weight_decay=0.01,
            save_total_limit=3,
            num_train_epochs=EPOCHS,
            predict_with_generate=True,
            generation_max_length=10,
            logging_steps=100,
            seed=42,
            report_to=[],
        ),
        train_dataset=tokenized["train"].shuffle(seed=42).select(range(TRAIN_SIZE)),
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    print(f"NLI checkpoints are in {output_dir}")


def reduce(checkpoint, output_dir, threshold):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    print(f"Loaded {checkpoint} ({len(tokenizer):,} tokens)")
    tokenized = tokenize_corpora(tokenizer, load_wikipedia("my", SAMPLE_SIZE))
    probabilities, _any_count = token_probabilities(tokenized, len(tokenizer))
    keep = np.maximum(probabilities["source"], probabilities["target"]) >= threshold
    force_decoder_specials(keep, tokenizer, *RETAIN_LANGS)
    print(f"Retained tokens: {int(keep.sum()):,} of {len(tokenizer):,}")
    reduce_tokenizer(tokenizer, keep, essential_added=ESSENTIAL)
    tokenizer.save_pretrained(output_dir)
    remap_tied_embeddings(model, keep)
    model.save_pretrained(output_dir)
    print(f"Reduced NLI model saved to {output_dir} (vocab_size={model.config.vocab_size:,})")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", default="hi", choices=sorted(TRAIN_LANGS))
    parser.add_argument("--stage", default="train", choices=("train", "reduce"))
    parser.add_argument("--threshold", type=float, default=1e-6)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    root = args.root or nli_dir()
    ft_dir = root / f"mbart-nli-{args.lang}-ft"
    print(f"Parent model: {NLI_PARENT}")
    if args.stage == "train":
        print(f"Training language: {TRAIN_LANGS[args.lang]}")
        print(f"Epochs {EPOCHS}, batch {BATCH_SIZE}, lr {LEARNING_RATE}, max length {MAX_LENGTH}")
        print(f"Output: {ft_dir}")
        refuse_existing(ft_dir, args.force)
        train(args.lang, ensure_dir(ft_dir))
        return
    checkpoint = ft_dir / FINAL_CHECKPOINT
    if not checkpoint.is_dir():
        raise SystemExit(f"{checkpoint} is missing. Run --stage train first.")
    output_dir = root / f"mbart-nli-{args.lang}-ft-en-my"
    print(f"Threshold: {args.threshold}")
    print(f"Output: {output_dir}")
    refuse_existing(output_dir, args.force)
    reduce(checkpoint, ensure_dir(output_dir), args.threshold)


if __name__ == "__main__":
    main()
