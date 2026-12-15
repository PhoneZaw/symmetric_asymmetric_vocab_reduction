"""Paired bootstrap for the main English-Myanmar table.

--kind sentence scores FLORES-200 BLEU, chrF, and syllable TER.
--kind syllable scores syllable BLEU and syllable chrF++.

The first model in each group is the baseline. Resamples: 1,000. Seed: 12345.
Alpha: 0.05.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

from VocabReduction.data import unique_rows
from VocabReduction.metrics import (
    N_SAMPLES,
    comparisons,
    paired_bootstrap,
    sentence_metrics,
    syllable_metrics,
)
from VocabReduction.records import read_predictions, score_path
from VocabReduction.registry import MAIN_AFTER, MAIN_BEFORE, prediction_path, select_models
from VocabReduction.syllables import segment


def paths_for(names):
    chosen = []
    for name in names:
        matches = select_models(names=[name], lang="my")
        chosen.append((name, prediction_path(matches[0], "cuda", "fp32")))
    return chosen


def load_aligned(named_paths, syllable):
    grouped = {}
    order = None
    for name, path in named_paths:
        rows = unique_rows(read_predictions(path))
        rows.sort(key=lambda row: int(row["id"]))
        keys = [(row["id"], row["source"], row["reference"]) for row in rows]
        if order is None:
            order = keys
        elif keys != order:
            raise SystemExit(f"{name} is not aligned with the baseline file.")
        if syllable:
            grouped[name] = [segment(row["prediction"]) for row in rows]
            references = [segment(row["reference"]) for row in rows]
        else:
            grouped[name] = [row["prediction"] for row in rows]
            references = [row["reference"] for row in rows]
    return grouped, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("sentence", "syllable"), default="sentence")
    parser.add_argument("--samples", type=int, default=N_SAMPLES)
    args = parser.parse_args()
    groups = (
        ("before-fine-tuning", MAIN_BEFORE),
        ("after-fine-tuning", MAIN_AFTER),
    )
    metrics = syllable_metrics() if args.kind == "syllable" else sentence_metrics()
    payload = []
    for stage, names in groups:
        print(f"\n{stage}")
        hypotheses, references = load_aligned(paths_for(names), args.kind == "syllable")
        signatures, scores = paired_bootstrap(
            list(names), hypotheses, references, metrics, args.samples
        )
        payload.append({
            "stage": stage,
            "kind": args.kind,
            "baseline": names[0],
            "systems": list(names[1:]),
            "comparisons": comparisons(list(names), scores, signatures),
        })
    name = (
        "bleu_chrfpp_myword_significance.json"
        if args.kind == "syllable"
        else "significance.json"
    )
    path = score_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
