"""Syllable BLEU, chrF, and chrF++ for every row in quality.jsonl.

Reads the saved translations. It does not generate again.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from VocabReduction.config import prediction_dir
from VocabReduction.data import unique_rows
from VocabReduction.metrics import score_syllable_bleu_chrf, score_syllable_chrfpp
from VocabReduction.records import append_jsonl, latest_rows, read_predictions, score_path, write_predictions
from VocabReduction.syllables import TOKENS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, default=score_path("quality.jsonl"))
    args = parser.parse_args()
    bleu_path = score_path("bleu_chrf_myword.jsonl")
    chrfpp_path = score_path("chrfpp_myword.jsonl")
    segmented_dir = prediction_dir() / "myword"
    bleu_path.parent.mkdir(parents=True, exist_ok=True)
    bleu_path.write_text("", encoding="utf-8")
    chrfpp_path.write_text("", encoding="utf-8")
    for row in latest_rows(args.quality):
        predictions = Path(row["predictions"])
        sentences = unique_rows(read_predictions(predictions))
        scored, hypotheses, references = score_syllable_bleu_chrf(sentences)
        chrfpp = score_syllable_chrfpp(hypotheses, references)
        segmented = []
        for sentence, hypothesis, reference in zip(sentences, hypotheses, references):
            segmented.append({
                "id": sentence["id"],
                "source": sentence["source"],
                "prediction": hypothesis,
                "reference": reference,
            })
        stem = predictions.stem
        write_predictions(segmented_dir / f"{stem}__myword.csv", segmented)
        append_jsonl(bleu_path, {
            "model": row["model"],
            "lang": row["lang"],
            "device": row["device"],
            "dtype": row["dtype"],
            "checkpoint": row.get("checkpoint"),
            "predictions": str(predictions),
            "n_unique": len(sentences),
            "tokens": TOKENS,
            **scored,
        }, with_environment=False)
        append_jsonl(chrfpp_path, {
            "model": row["model"],
            "lang": row["lang"],
            "device": row["device"],
            "dtype": row["dtype"],
            "checkpoint": row.get("checkpoint"),
            "predictions": str(predictions),
            "n_unique": len(sentences),
            "tokens": TOKENS,
            **chrfpp,
        }, with_environment=False)
        print(
            f"{row['model']} {row['lang']}: "
            f"BLEU {scored['BLEU']:.2f}  chrF {scored['chrF']:.2f}  chrF++ {chrfpp['chrF++']:.2f}"
        )
    print(f"Saved {bleu_path}")
    print(f"Saved {chrfpp_path}")


if __name__ == "__main__":
    main()
