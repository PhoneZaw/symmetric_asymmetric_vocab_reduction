"""Translate the unique test premises and score BLEU, chrF, and syllable TER.

An existing prediction file is scored again and is not regenerated unless
--force is set.

    python scripts/evaluate.py --list
    python scripts/evaluate.py --suite quality-my-after
    python scripts/evaluate.py --suite precision --dtype fp16
    python scripts/evaluate.py --data alt --lang my --models mbart-large-50-m2m-ft
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import torch
import tqdm

from VocabReduction.config import GENERATE_MAX_LENGTH, LANGUAGES
from VocabReduction.data import load_alt_test_rows, load_translation_rows, unique_rows
from VocabReduction.generate import translate_batch
from VocabReduction.loading import load_model
from VocabReduction.metrics import score_sentences
from VocabReduction.records import append_jsonl, read_predictions, score_path, write_predictions
from VocabReduction.registry import (
    add_selection_arguments,
    prediction_path,
    print_selection,
    resolve_path,
    select_models,
)


BATCH_SIZE = 32


def generate_predictions(spec, rows, device, dtype, batch_size):
    language = LANGUAGES[spec.lang]
    model, source_tokenizer, target_tokenizer = load_model(
        resolve_path(spec), spec.loader, device=device, dtype=dtype
    )
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in tqdm.tqdm(range(0, len(rows), batch_size)):
            batch = rows[start:start + batch_size]
            predictions.extend(translate_batch(
                model,
                source_tokenizer,
                target_tokenizer,
                [row["source"] for row in batch],
                language["source"],
                language["target"],
                GENERATE_MAX_LENGTH,
            ))
    del model, source_tokenizer, target_tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()
    return [
        {
            "id": row["id"],
            "source": row["source"],
            "prediction": prediction,
            "reference": row["reference"],
        }
        for row, prediction in zip(rows, predictions)
    ]


def test_rows(spec, data):
    if data == "alt":
        if spec.lang != "my":
            raise SystemExit("The ALT test set is English-Myanmar. Pass --lang my.")
        return load_alt_test_rows()
    return unique_rows(load_translation_rows(spec.lang))


def run_quality(spec, device, dtype, force, batch_size, data):
    path = prediction_path(spec, device, dtype)
    score_name = "quality.jsonl"
    if data == "alt":
        path = path.with_name(path.stem + "__alt.csv")
        score_name = "alt_quality.jsonl"
    if path.exists() and not force:
        print(f"Using saved predictions {path}")
        rows = read_predictions(path)
        if data != "alt":
            rows = unique_rows(rows)
    else:
        rows = generate_predictions(
            spec,
            test_rows(spec, data),
            device,
            dtype,
            batch_size,
        )
        write_predictions(path, rows)
    scores = score_sentences(rows)
    print(f"\n{spec.name} ({spec.lang}, {device}, {dtype})")
    print(f"  Unique sentences {len(rows):,}")
    for metric in ("BLEU", "chrF", "TER"):
        print(f"  {metric:<8} {scores[metric]:.2f}")
    record = {
        "model": spec.name,
        "lang": spec.lang,
        "device": device,
        "dtype": dtype,
        "checkpoint": resolve_path(spec),
        "predictions": str(path),
        "n_unique": len(rows),
        **scores,
    }
    if data == "alt":
        record["dataset"] = "ALT test"
    append_jsonl(score_path(score_name), record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--data", default="xnli", choices=("xnli", "alt"))
    args = parser.parse_args()
    specs = select_models(args.suite, args.models, args.lang)
    if args.list or not (args.suite or args.models or args.lang):
        print_selection(specs)
        return
    if args.data == "alt" and any(spec.lang != "my" for spec in specs):
        raise SystemExit("The ALT test set is English-Myanmar. Pass --lang my.")
    for spec in specs:
        run_quality(spec, args.device, args.dtype, args.force, args.batch_size, args.data)


if __name__ == "__main__":
    main()
