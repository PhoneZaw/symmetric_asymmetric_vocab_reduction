"""Mean number of ids returned by generate() on the 1,670 Myanmar premises.

The output count includes the decoder start token, the language code, the
translation pieces, and the final end token. The content count drops special
tokens. Models already present in the output file are skipped unless --force.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import torch
import tqdm

from VocabReduction.config import GENERATE_MAX_LENGTH, LANGUAGES
from VocabReduction.data import load_translation_rows, unique_rows
from VocabReduction.generate import generation_kwargs
from VocabReduction.loading import load_model
from VocabReduction.records import append_jsonl, read_jsonl, score_path
from VocabReduction.registry import add_selection_arguments, print_selection, resolve_path, select_models


def count_model(spec, sources, batch_size):
    language = LANGUAGES[spec.lang]
    model, source_tokenizer, target_tokenizer = load_model(
        resolve_path(spec), spec.loader, device="cuda", dtype="fp32"
    )
    model.eval()
    pad_id = model.config.pad_token_id
    special_ids = set(target_tokenizer.all_special_ids)
    generated_lengths = []
    content_lengths = []
    with torch.inference_mode():
        for start in tqdm.tqdm(range(0, len(sources), batch_size), desc=spec.name):
            batch = sources[start:start + batch_size]
            source_tokenizer.src_lang = language["source"]
            inputs = source_tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
            inputs = inputs.to(model.device)
            forced_bos = target_tokenizer.encode(language["target"], add_special_tokens=False)[0]
            generated = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                **generation_kwargs(GENERATE_MAX_LENGTH),
            )
            for row in generated:
                ids = [int(token_id) for token_id in row.tolist() if int(token_id) != pad_id]
                generated_lengths.append(len(ids))
                content_lengths.append(sum(token_id not in special_ids for token_id in ids))
    del model
    torch.cuda.empty_cache()
    count = len(generated_lengths)
    return {
        "model": spec.name,
        "lang": spec.lang,
        "device": "cuda",
        "dtype": "fp32",
        "checkpoint": resolve_path(spec),
        "n_unique": count,
        "max_length": GENERATE_MAX_LENGTH,
        "mean_output_tokens": sum(generated_lengths) / count,
        "mean_content_tokens": sum(content_lengths) / count,
        "min_output_tokens": min(generated_lengths),
        "max_output_tokens": max(generated_lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    specs = select_models(args.suite, args.models, args.lang)
    if args.list or not (args.suite or args.models or args.lang):
        print_selection(specs)
        return
    output = score_path("output_tokens.jsonl")
    done = set()
    if output.exists() and not args.force:
        done = {row["model"] for row in read_jsonl(output)}
    elif args.force and output.exists():
        output.unlink()
    sources = [row["source"] for row in unique_rows(load_translation_rows("my"))]
    for spec in specs:
        if spec.lang != "my":
            raise SystemExit("Token counts are defined for the Myanmar test set.")
        if spec.name in done:
            print(f"Skipping {spec.name}")
            continue
        record = count_model(spec, sources, args.batch_size)
        append_jsonl(output, record, with_environment=False)
        print(
            f"{spec.name:<28} output {record['mean_output_tokens']:.2f}  "
            f"content {record['mean_content_tokens']:.2f}"
        )


if __name__ == "__main__":
    main()
