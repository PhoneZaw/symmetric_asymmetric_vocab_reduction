"""Accuracy and macro F1 for the saved NLI checkpoints.

The input is "Premise: ... Hypothesis: ..." and the output is one English
label: entailment, neutral, or contradiction.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import torch
import tqdm

from VocabReduction.config import prediction_dir
from VocabReduction.generate import generation_kwargs
from VocabReduction.loading import load_model
from VocabReduction.records import append_jsonl, read_predictions, score_path, write_predictions
from VocabReduction.registry import resolve_path, select_models


LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}
LABEL_TO_ID = {label: index for index, label in LABELS.items()}
SOURCE_LANG = {"hi": "hi_IN", "my": "my_MM"}
SETTINGS = (("nli-hi", "hi"), ("nli-my", "my"))


def load_rows(lang):
    from datasets import load_dataset

    if lang == "my":
        dataset = load_dataset("akhtet/myanmar-xnli", split="test")
        premises, hypotheses = dataset["sentence1_my"], dataset["sentence2_my"]
        labels = [str(label).strip().lower() for label in dataset["label"]]
    else:
        dataset = load_dataset("xnli", "hi", split="test")
        premises, hypotheses = dataset["premise"], dataset["hypothesis"]
        labels = [LABELS[label] for label in dataset["label"]]
    return [
        {"premise": premise, "hypothesis": hypothesis, "reference": label}
        for premise, hypothesis, label in zip(premises, hypotheses, labels)
    ]


def predict(model, tokenizer, premises, hypotheses, src_lang):
    tokenizer.src_lang = src_lang
    formatted = [
        f"Premise: {premise} Hypothesis: {hypothesis}"
        for premise, hypothesis in zip(premises, hypotheses)
    ]
    inputs = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=128)
    inputs = inputs.to(model.device)
    generated = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("en_XX"),
        **generation_kwargs(10),
    )
    return tokenizer.batch_decode(generated, skip_special_tokens=True), formatted


def score_labels(rows):
    from sklearn.metrics import accuracy_score, f1_score

    predictions, references = [], []
    for row in rows:
        predictions.append(LABEL_TO_ID.get(row["prediction"].strip().lower(), -1))
        references.append(LABEL_TO_ID.get(row["reference"].strip().lower(), -1))
    return {
        "Accuracy": accuracy_score(references, predictions) * 100,
        "Macro F1": f1_score(references, predictions, average="macro", labels=[0, 1, 2]) * 100,
    }


def run_setting(spec, eval_lang, device, dtype, force):
    path = prediction_dir() / f"{spec.name}__{eval_lang}__nli.csv"
    if path.exists() and not force:
        print(f"Using saved predictions {path}")
        rows = read_predictions(path)
    else:
        examples = load_rows(eval_lang)
        model, tokenizer, _target = load_model(resolve_path(spec), spec.loader, device=device, dtype=dtype)
        model.eval()
        predictions, formatted = [], []
        with torch.inference_mode():
            for start in tqdm.tqdm(range(0, len(examples), 32)):
                batch = examples[start:start + 32]
                batch_predictions, batch_inputs = predict(
                    model, tokenizer,
                    [row["premise"] for row in batch],
                    [row["hypothesis"] for row in batch],
                    SOURCE_LANG[eval_lang],
                )
                predictions.extend(batch_predictions)
                formatted.extend(batch_inputs)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        rows = [
            {"id": str(index), "source": source, "prediction": prediction, "reference": example["reference"]}
            for index, (example, source, prediction) in enumerate(zip(examples, formatted, predictions))
        ]
        write_predictions(path, rows)
    scores = score_labels(rows)
    print(f"\n{spec.name} on {eval_lang}")
    for metric, score in scores.items():
        print(f"  {metric:<10} {score:.2f}%")
    append_jsonl(score_path("nli.jsonl"), {
        "model": spec.name,
        "eval_lang": eval_lang,
        "device": device,
        "dtype": dtype,
        "checkpoint": resolve_path(spec),
        "predictions": str(path),
        "n_rows": len(rows),
        **scores,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for suite, eval_lang in SETTINGS:
        for spec in select_models(suite):
            run_setting(spec, eval_lang, args.device, args.dtype, args.force)


if __name__ == "__main__":
    main()
