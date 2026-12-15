"""Prediction tables and score files."""

import csv
import json
from pathlib import Path

from VocabReduction.config import score_dir


COLUMNS = ("id", "source", "prediction", "reference")


def environment_fields():
    import torch
    import transformers
    import sacrebleu

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sacrebleu": sacrebleu.__version__,
        "gpu": gpu,
    }


def read_predictions(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    missing = set(COLUMNS) - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return rows


def write_predictions(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in COLUMNS})
    print(f"Saved {len(rows):,} predictions to {path}")
    return path


def append_jsonl(path, record, with_environment=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(record)
    if with_environment:
        record["environment"] = environment_fields()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved score to {path}")
    return path


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def latest_rows(path):
    """Last score written for each model, language, device, and dtype."""
    chosen = {}
    for row in read_jsonl(path):
        key = (row.get("model"), row.get("lang"), row.get("device"), row.get("dtype"))
        chosen[key] = row
    return list(chosen.values())


def score_path(name):
    return score_dir() / name
