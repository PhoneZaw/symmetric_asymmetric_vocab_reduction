"""Parameter count, peak allocated VRAM, and per-sentence latency.

Uses 20 warmup sentences, then 100 unique premises, one sentence at a time,
with 5 beams and max length 200. VRAM is torch.cuda.max_memory_allocated.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time

import torch
import tqdm

from VocabReduction.config import EARLY_STOPPING, GENERATE_MAX_LENGTH, LANGUAGES, NUM_BEAMS, prediction_dir
from VocabReduction.data import load_translation_rows, unique_rows
from VocabReduction.generate import translate_batch
from VocabReduction.loading import load_model
from VocabReduction.records import append_jsonl, score_path, write_predictions
from VocabReduction.registry import (
    add_selection_arguments,
    print_selection,
    resolve_path,
    select_models,
)


def run_efficiency(spec, device, dtype, num_sentences, warmup_sentences):
    language = LANGUAGES[spec.lang]
    unique = unique_rows(load_translation_rows(spec.lang))
    needed = num_sentences + warmup_sentences
    if len(unique) < needed:
        raise SystemExit(f"Need {needed} unique sentences, found {len(unique)}.")
    rows = unique[:num_sentences]
    warmup = unique[num_sentences:needed]
    model, source_tokenizer, target_tokenizer = load_model(
        resolve_path(spec), spec.loader, device=device, dtype=dtype
    )
    model.eval()
    predictions = []
    with torch.inference_mode():
        for row in warmup:
            translate_batch(
                model, source_tokenizer, target_tokenizer,
                [row["source"]], language["source"], language["target"], GENERATE_MAX_LENGTH,
            )
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        for row in tqdm.tqdm(rows):
            predictions.extend(translate_batch(
                model, source_tokenizer, target_tokenizer,
                [row["source"]], language["source"], language["target"], GENERATE_MAX_LENGTH,
            ))
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
    completed = [
        {"id": row["id"], "source": row["source"], "prediction": prediction, "reference": row["reference"]}
        for row, prediction in zip(rows, predictions)
    ]
    path = prediction_dir() / f"{spec.name}__{spec.lang}__{device}_{dtype}__latency100.csv"
    write_predictions(path, completed)
    vram_gb = None
    if device == "cuda":
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    record = {
        "model": spec.name,
        "lang": spec.lang,
        "device": device,
        "dtype": dtype,
        "checkpoint": resolve_path(spec),
        "predictions": str(path),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "source_vocab": len(source_tokenizer),
        "target_vocab": len(target_tokenizer),
        "encoder_embeddings": model.model.encoder.embed_tokens.num_embeddings,
        "decoder_embeddings": model.model.decoder.embed_tokens.num_embeddings,
        "vram_gib": vram_gb,
        "vram_unit": "GiB",
        "sentences": len(rows),
        "warmup_sentences": len(warmup),
        "max_length": GENERATE_MAX_LENGTH,
        "num_beams": NUM_BEAMS,
        "early_stopping": EARLY_STOPPING,
        "latency_ms": elapsed_ms / len(rows),
    }
    print(f"\n{spec.name}: {record['parameters'] / 1e6:.2f}M parameters")
    if vram_gb is not None:
        print(f"  Peak VRAM {vram_gb:.2f} GiB")
    print(f"  Latency {record['latency_ms']:.2f} ms/sentence")
    append_jsonl(score_path("efficiency.jsonl"), record)
    del model, source_tokenizer, target_tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--sentences", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    specs = select_models(args.suite, args.models, args.lang)
    if args.list or not (args.suite or args.models or args.lang):
        print_selection(specs)
        return
    for spec in specs:
        run_efficiency(spec, args.device, args.dtype, args.sentences, args.warmup)


if __name__ == "__main__":
    main()
