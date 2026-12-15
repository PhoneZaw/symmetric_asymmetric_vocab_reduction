"""Print and save the hand-checked sentences.

Saved quality translations are reused. Sentences that are not in those files
are generated.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import torch

from VocabReduction.config import GENERATE_MAX_LENGTH, LANGUAGES, prediction_dir
from VocabReduction.data import load_translation_rows
from VocabReduction.generate import translate_batch
from VocabReduction.loading import load_model
from VocabReduction.metrics import score_sentences
from VocabReduction.records import read_predictions, write_predictions
from VocabReduction.registry import prediction_path, resolve_path, select_models


EXAMPLES = (
    "I've been hunting him this year past.",
    "In some ways joint work has gotten better, and in some ways worse.",
    "huh-uh uh not downhill we do have cross country skies and",
    "oh and then if you try to get it outside of your uh corporation you're gonna pay an arm and a leg",
    "NEW ARRIVALS EVERY GIFT MAKES A DIFFERENCE!",
    "For the subsequent identification, see CIA cable, follow-up source on KSM, July 11, 2001.",
    "The conventional wisdom about the musical Ragtime continues to fluctuate.",
    "New arrivals, every gift makes a difference!",
)
THAI = "Just as there is a spectrum of alcohol use problems, there may be a family of solutions."
MODELS = ("mbart-large-50-m2m-ft", "symmetric-mbart-en-my-ft", "asymmetric-mbart-en-my-ft")


def one_model(spec, sources, device, dtype, reuse):
    language = LANGUAGES[spec.lang]
    saved = {}
    path = prediction_path(spec, device, dtype)
    if reuse and path.exists():
        for row in read_predictions(path):
            saved.setdefault(row["source"], row)
    missing = [source for source in sources if source not in saved]
    generated = {}
    if missing:
        print(f"Generating {len(missing)} sentence(s) with {spec.name}")
        model, source_tokenizer, target_tokenizer = load_model(
            resolve_path(spec), spec.loader, device=device, dtype=dtype
        )
        model.eval()
        with torch.inference_mode():
            predictions = translate_batch(
                model, source_tokenizer, target_tokenizer, missing,
                language["source"], language["target"], GENERATE_MAX_LENGTH,
            )
        generated = dict(zip(missing, predictions))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    rows = []
    for index, source in enumerate(sources):
        if source in saved:
            prediction = saved[source]["prediction"]
            reference = saved[source]["reference"]
        else:
            prediction = generated[source]
            reference = ""
        rows.append({
            "id": f"{spec.name}-{index}",
            "source": source,
            "prediction": prediction,
            "reference": reference,
        })
    return rows


def fill_references(rows, lang):
    by_source = {}
    for row in load_translation_rows(lang):
        by_source.setdefault(row["source"], row["reference"])
    for row in rows:
        if not row["reference"]:
            row["reference"] = by_source.get(row["source"], "")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--no-reuse", action="store_true")
    args = parser.parse_args()
    specs = []
    seen = set()
    for spec in select_models(names=MODELS, lang="my"):
        if spec.name not in seen:
            seen.add(spec.name)
            specs.append(spec)
    rows = []
    for spec in specs:
        rows.extend(one_model(spec, EXAMPLES, args.device, args.dtype, not args.no_reuse))
    rows = fill_references(rows, "my")
    write_predictions(prediction_dir() / "examples_en_my.csv", rows)
    for row in rows:
        print(f"\n{row['id']}\n  {row['prediction']}")

    thai_specs = select_models("quality-th-before")
    thai_rows = []
    for spec in thai_specs:
        thai_rows.extend(one_model(spec, [THAI], args.device, args.dtype, not args.no_reuse))
    thai_rows = fill_references(thai_rows, "th")
    write_predictions(prediction_dir() / "examples_en_th.csv", thai_rows)
    for spec in thai_specs:
        scored = [row for row in thai_rows if row["id"].startswith(spec.name) and row["reference"]]
        if scored:
            scores = score_sentences(scored)
            print(f"{spec.name}: sentence BLEU {scores['BLEU']:.2f}  chrF {scores['chrF']:.2f}")


if __name__ == "__main__":
    main()
