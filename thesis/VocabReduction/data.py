"""English-target test premises.

Myanmar comes from myXNLI. Thai and German come from XNLI. Each released
split repeats a premise once per NLI label, so callers keep the first copy.
The ALT test set is the English-Myanmar test split saved beside this project.
"""

import os
import re
from pathlib import Path

from VocabReduction.config import LANGUAGES, PROJECT_DIR, data_dir


MYANMAR_CHAR = r"[\u1000-\u109f\ua9e0-\ua9ff\uaa60-\uaa7f]"
SEGMENT_SPACE = re.compile(rf"(?<={MYANMAR_CHAR})\s+(?={MYANMAR_CHAR})")


def load_translation_rows(lang):
    from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

    if lang not in LANGUAGES or lang == "hi":
        raise SystemExit(f"No translation test set for {lang}.")
    language = LANGUAGES[lang]
    save_path = data_dir() / f"xnli_en_{language['xnli']}_aligned"
    if save_path.is_dir():
        print(f"Loading aligned dataset from {save_path}")
        dataset = load_from_disk(str(save_path))
    else:
        aligned = DatasetDict()
        if lang == "my":
            print("Downloading Myanmar XNLI (akhtet/myanmar-xnli)...")
            raw = load_dataset("akhtet/myanmar-xnli")
            for split in raw.keys():
                aligned[split] = Dataset.from_dict({
                    "en_sentence": raw[split]["sentence1_en"],
                    "target_sentence": raw[split]["sentence1_my"],
                })
        else:
            print(f"Downloading XNLI (en, {language['xnli']})...")
            english = load_dataset("xnli", "en")
            target = load_dataset("xnli", language["xnli"])
            for split in english.keys():
                aligned[split] = Dataset.from_dict({
                    "en_sentence": english[split]["premise"],
                    "target_sentence": target[split]["premise"],
                })
        os.makedirs(save_path.parent, exist_ok=True)
        aligned.save_to_disk(str(save_path))
        print(f"Saved aligned dataset to {save_path}")
        dataset = aligned
    test = dataset["test"]
    return [
        {"id": str(index), "source": source, "reference": reference}
        for index, (source, reference) in enumerate(
            zip(test["en_sentence"], test["target_sentence"])
        )
    ]


def alt_dir():
    configured = os.environ.get("ALT_DIR")
    if configured:
        return Path(configured)
    return PROJECT_DIR.parent / "alt"


def load_alt_test_rows():
    """English-Myanmar ALT test sentences.

    test.en and test.my are the public ALT test split. Myanmar is stored with
    the released word spaces. Those spaces are removed here, because the
    models write Myanmar without spaces between words. A space next to Latin
    text is kept.
    """
    directory = alt_dir()
    english_path = directory / "test.en"
    myanmar_path = directory / "test.my"
    if not english_path.is_file() or not myanmar_path.is_file():
        raise SystemExit(f"ALT test files are missing in {directory} (test.en, test.my).")
    english = english_path.read_text(encoding="utf-8").splitlines()
    myanmar = myanmar_path.read_text(encoding="utf-8").splitlines()
    if len(english) != len(myanmar):
        raise SystemExit(
            f"ALT test files differ in length: {len(english)} English, {len(myanmar)} Myanmar."
        )
    rows = []
    for index, (source, reference) in enumerate(zip(english, myanmar)):
        source = source.strip()
        reference = SEGMENT_SPACE.sub("", reference.strip())
        if not source or not reference:
            continue
        rows.append({"id": str(index), "source": source, "reference": reference})
    print(f"Loaded {len(rows):,} ALT test sentences from {directory}")
    return rows


def unique_rows(rows):
    """Keep the first copy of each source and reference pair."""
    kept = []
    seen = set()
    for row in rows:
        key = (row["source"], row["reference"])
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept
