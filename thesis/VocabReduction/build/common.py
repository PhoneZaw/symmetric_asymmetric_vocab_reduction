"""Steps shared by the model builders.

The baseline, symmetric, asymmetric, decoder, and widening builders all use
the same parent checkpoint, Wikipedia sample, XNLI bitext, and Seq2Seq
training settings. The pieces below are those shared steps. Each builder
applies them in its own order.

Token frequencies are integer counts divided by their sum. A threshold of 0
keeps tokens with a count above 0. Any other threshold keeps tokens at or
above that probability.
"""

import json
from pathlib import Path

import numpy as np


PARENT_MODEL = "facebook/mbart-large-50-many-to-many-mmt"
SOURCE_LANG = "en_XX"
SAMPLE_SIZE = 100_000
TRAIN_SIZE = 100_000
EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LENGTH = 96
BATCH_SIZE = 32
WEIGHT_DECAY = 0.01

LANG_CODES = {
    "my": "my_MM",
    "th": "th_TH",
    "de": "de_DE",
}

# Directory suffixes for the threshold sweep.
THRESHOLD_SUFFIX = {
    0.0: "P0",
    1e-7: "P7",
    1e-6: "P6",
    1e-5: "P5",
    1e-4: "P4",
}


def language_code(lang):
    if lang not in LANG_CODES:
        raise SystemExit(f"Unsupported language {lang}. Choose from {', '.join(LANG_CODES)}.")
    return LANG_CODES[lang]


def load_parent(model_name=PARENT_MODEL):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


def load_wikipedia_split(code, sample_size=SAMPLE_SIZE):
    """First `sample_size` articles of one 20231101 Wikipedia."""
    from datasets import load_dataset

    data = load_dataset(
        "wikimedia/wikipedia", f"20231101.{code}", split=f"train[:{sample_size}]"
    )
    print(f"{code} articles: {len(data):,}")
    return data


def load_wikipedia(lang, sample_size=SAMPLE_SIZE):
    """English and target Wikipedia, first `sample_size` articles of 20231101."""
    return {
        "source": load_wikipedia_split("en", sample_size),
        "target": load_wikipedia_split(lang, sample_size),
    }


def tokenize_corpora(tokenizer, datasets):
    """Tokenize without special tokens for the frequency count."""

    def tokenize_function(examples):
        return tokenizer(examples["text"], add_special_tokens=False, truncation=True)

    return {
        name: corpus.map(tokenize_function, batched=True, desc=f"Tokenizing {name} corpus")
        for name, corpus in datasets.items()
    }


def token_probabilities(tokenized_datasets, vocab_size):
    """Unigram probability of each corpus, plus a mask of tokens that occur."""
    import datasets

    probabilities = {}
    any_count = np.zeros(vocab_size, dtype=bool)
    for split, examples in tokenized_datasets.items():
        if isinstance(examples, datasets.DatasetDict):
            examples = examples["train"]
        counts = np.zeros(vocab_size, dtype=np.int64)
        for example in examples["input_ids"]:
            for input_id in example:
                counts[input_id] += 1
        any_count |= counts > 0
        probabilities[split] = counts / counts.sum()
    return probabilities, any_count


def apply_threshold(probabilities, threshold):
    """Keep counts above 0 when tau is 0, else P >= tau."""
    if threshold == 0:
        return probabilities > threshold
    return probabilities >= threshold


def force_added_tokens(keep, tokenizer):
    """Keep every added token, including all the language codes."""
    for token in tokenizer.added_tokens_decoder.values():
        keep[tokenizer.vocab[str(token)]] = True
    return keep


def force_decoder_specials(keep, tokenizer, source_lang, target_lang):
    """Keep the two language codes and the special-token map.

    Used by the decoder ablation, which does not keep every added language
    code.
    """
    for lang in (source_lang, target_lang):
        if lang in tokenizer.get_vocab():
            keep[tokenizer.convert_tokens_to_ids(lang)] = True
    for special_token in tokenizer.special_tokens_map.values():
        tokens = special_token if isinstance(special_token, list) else [special_token]
        for token in tokens:
            keep[tokenizer.vocab[token]] = True
    return keep


def reduce_tokenizer(tokenizer, keep, essential_added=None, additional_special_tokens=None):
    """Drop vocab rows where `keep` is false and rebuild the SentencePiece model."""
    import tokenizers

    state = json.loads(tokenizer.backend_tokenizer.__getstate__())
    vocab = state["model"]["vocab"]
    state["model"]["vocab"] = [tuple(item) for index, item in enumerate(vocab) if keep[index]]
    if essential_added is not None:
        state["added_tokens"] = [
            added for added in state["added_tokens"] if added["content"] in essential_added
        ]
    tokenizer._tokenizer = tokenizers.Tokenizer.from_str(json.dumps(state))
    if additional_special_tokens is not None:
        tokenizer.additional_special_tokens = list(additional_special_tokens)
    return tokenizer


def remap_tied_embeddings(model, keep):
    """Symmetric reduction: resize the tied embedding and copy the kept rows."""
    keep_tokens = np.squeeze(np.argwhere(keep))
    new_input_weight = model.get_input_embeddings().weight.data[keep, :]
    new_output_weight = model.get_output_embeddings().weight.data[keep, :]
    model.resize_token_embeddings(len(keep_tokens))
    model.get_input_embeddings().weight.data = new_input_weight
    model.get_output_embeddings().weight.data = new_output_weight
    model.config.vocab_size = len(keep_tokens)
    return model


def assemble_asymmetric(model, source_tokenizer, target_tokenizer, keep_source, keep_target):
    """Separate encoder and decoder embeddings. Shared weights are removed."""
    import torch
    import torch.nn as nn

    new_input_weight = model.get_input_embeddings().weight.data[keep_source, :]
    new_output_weight = model.get_output_embeddings().weight.data[keep_target, :]
    src_vocab_size = source_tokenizer.vocab_size
    tgt_vocab_size = target_tokenizer.vocab_size
    d_model = model.config.d_model

    encoder = nn.Embedding(src_vocab_size, d_model)
    decoder = nn.Embedding(tgt_vocab_size, d_model)
    lm_head = nn.Linear(d_model, tgt_vocab_size, bias=False)
    encoder.weight.data = new_input_weight
    decoder.weight.data = new_output_weight.clone()
    lm_head.weight.data = new_output_weight.clone()

    model.model.encoder.embed_tokens = encoder
    model.model.decoder.embed_tokens = decoder
    model.lm_head = lm_head
    model.model.shared = None
    model.config.tie_word_embeddings = False
    model.config.vocab_size = tgt_vocab_size
    model.final_logits_bias = torch.zeros(
        (1, tgt_vocab_size),
        dtype=model.final_logits_bias.dtype,
        device=model.device,
    )
    print("Asymmetric model assembled:")
    print(f"  Encoder vocab: {src_vocab_size:,}")
    print(f"  Decoder vocab: {tgt_vocab_size:,}")
    return model


def assemble_decoder_only(model, target_tokenizer, keep_target):
    """Decoder ablation: the encoder embedding stays at the full vocabulary."""
    import torch
    import torch.nn as nn

    new_output_weight = model.get_output_embeddings().weight.data[keep_target, :]
    tgt_vocab_size = target_tokenizer.vocab_size
    d_model = model.config.d_model
    decoder = nn.Embedding(tgt_vocab_size, d_model)
    lm_head = nn.Linear(d_model, tgt_vocab_size, bias=False)
    decoder.weight.data = new_output_weight.clone()
    lm_head.weight.data = new_output_weight.clone()

    model.model.decoder.embed_tokens = decoder
    model.lm_head = lm_head
    model.model.shared = None
    model.config.tie_word_embeddings = False
    model.config.vocab_size = tgt_vocab_size
    model.final_logits_bias = torch.zeros(
        (1, tgt_vocab_size),
        dtype=model.final_logits_bias.dtype,
        device=model.device,
    )
    print("Decoder-reduced model assembled:")
    print(f"  Encoder vocab : {model.model.encoder.embed_tokens.num_embeddings:,}")
    print(f"  Decoder vocab : {tgt_vocab_size:,}")
    return model


def load_bitext(lang, train_size=TRAIN_SIZE):
    """English-target premises.

    Myanmar comes from myXNLI and keeps every training row; `finetune` then
    draws `train_size` rows after shuffling. Other languages come from XNLI
    premises, and the training split is cut to `train_size` before
    tokenization.
    """
    from datasets import Dataset, DatasetDict, load_dataset

    if lang == "my":
        raw = load_dataset("akhtet/myanmar-xnli")
        data = DatasetDict()
        for split in raw.keys():
            data[split] = Dataset.from_dict({
                "source": raw[split]["sentence1_en"],
                "target": raw[split]["sentence1_my"],
            })
        return data

    english = load_dataset("xnli", "en")
    target = load_dataset("xnli", lang)
    data = DatasetDict()
    for split in english.keys():
        data[split] = Dataset.from_dict({
            "source": english[split]["premise"],
            "target": target[split]["premise"],
        })
    actual = min(train_size, len(data["train"]))
    data["train"] = data["train"].select(range(actual))
    return data


def tokenize_bitext(dataset, tokenizer, max_length=MAX_LENGTH):
    """One tokenizer for the source and the target, using text_target."""

    def preprocess(examples):
        return tokenizer(
            examples["source"],
            text_target=examples["target"],
            max_length=max_length,
            truncation=True,
        )

    tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset["train"].column_names)
    print(f"Train examples: {len(tokenized['train']):,}")
    print(f"Validation examples: {len(tokenized['validation']):,}")
    return tokenized


def tokenize_bitext_pair(dataset, source_tokenizer, target_tokenizer, max_length=MAX_LENGTH):
    """Source ids from one tokenizer and labels from the other."""

    def preprocess(examples):
        model_inputs = source_tokenizer(
            examples["source"], max_length=max_length, truncation=True
        )
        labels = target_tokenizer(
            examples["target"], max_length=max_length, truncation=True
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset["train"].column_names)
    print(f"Train examples: {len(tokenized['train']):,}")
    print(f"Validation examples: {len(tokenized['validation']):,}")
    return tokenized


def training_arguments(output_dir, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
                       epochs=EPOCHS, load_best=False, seed=42):
    """Seq2Seq arguments shared by every builder.

    Only the asymmetric builder turns on load_best_model_at_end, so it is
    off by default.
    """
    from transformers import Seq2SeqTrainingArguments

    kwargs = dict(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        optim="adamw_torch",
        fp16=False,
        bf16=True,
        tf32=True,
        weight_decay=WEIGHT_DECAY,
        save_total_limit=3,
        num_train_epochs=epochs,
        predict_with_generate=True,
        logging_steps=100,
        push_to_hub=False,
        seed=seed,
        data_seed=seed,
    )
    if load_best:
        kwargs.update(
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_strategy="epoch",
        )
    return Seq2SeqTrainingArguments(**kwargs)


def finetune(model, tokenizer, tokenized, output_dir, train_size=TRAIN_SIZE,
             label_pad_token_id=None, load_best=False, seed=42):
    """Shuffle with `seed`, keep `train_size` rows, and train for 3 epochs."""
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer

    collator_kwargs = {"tokenizer": tokenizer, "model": model}
    if label_pad_token_id is not None:
        collator_kwargs["label_pad_token_id"] = label_pad_token_id
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_arguments(output_dir, load_best=load_best, seed=seed),
        train_dataset=tokenized["train"].shuffle(seed=seed).select(range(train_size)),
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(**collator_kwargs),
    )
    trainer.train()
    return trainer


def save_asymmetric_final(trainer, source_tokenizer, target_tokenizer, final_dir,
                          keep_source=None, keep_target=None):
    """final-model layout written by the asymmetric, decoder, and widening builders."""
    import torch

    final_dir = Path(final_dir)
    source_dir = final_dir / "source_tokenizer"
    target_dir = final_dir / "target_tokenizer"
    final_dir.mkdir(parents=True, exist_ok=True)
    source_tokenizer.save_pretrained(source_dir)
    target_tokenizer.save_pretrained(target_dir)
    if keep_source is not None:
        np.save(source_dir / "source_embedding_keep.npy", keep_source)
    if keep_target is not None:
        np.save(target_dir / "target_embedding_keep.npy", keep_target)
    torch.save(trainer.model.state_dict(), final_dir / "asym_mbart_ft.pt")
    print(f"Final model saved to {final_dir}")
    return final_dir


def refuse_existing(path, force):
    """Stop before a run that would write into a directory that is already there."""
    path = Path(path)
    if path.exists() and not force:
        raise SystemExit(
            f"{path} already exists. Pass --force to build it again."
        )
    return path


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
