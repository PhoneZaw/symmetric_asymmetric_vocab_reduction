"""Syllable WER and the loop, name-copy, and number checks.

Reads the English-Myanmar prediction files. It does not load a model.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from datetime import datetime

from VocabReduction.errors import analyze, format_report
from VocabReduction.records import read_predictions, score_path
from VocabReduction.registry import prediction_path, select_models
from VocabReduction.syllables import syllables


def self_test():
    cases = {
        "Rudolph Anderson ဟာ ၂၀၀၁ ခုနှစ်တွင် ပစ်ချခံခဲ့ရပါတယ်။":
            ["Rudolph", "Anderson", "ဟာ", "2001", "ခု", "နှစ်", "တွင်", "ပစ်", "ချ", "ခံ", "ခဲ့", "ရ", "ပါ", "တယ်", "။"],
        "ငါတို့၀င်သွားတယ်": ["ငါ", "တို့", "ဝင်", "သွား", "တယ်"],
        "အစီး ၃၀ သို့မဟုတ် 40": ["အ", "စီး", "30", "သို့", "မ", "ဟုတ်", "40"],
    }
    ok = True
    for text, expected in cases.items():
        got = syllables(text)
        ok &= got == expected
        print(("OK " if got == expected else "DIFF ") + text)
        print(f"     {got}")
    print("self-test passed" if ok else "self-test differs")
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="fp32")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    named = []
    for spec in select_models("error-analysis"):
        path = prediction_path(spec, args.device, args.dtype)
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run scripts/evaluate.py --suite quality-my-after")
        named.append((spec.name, read_predictions(path)))
    reports = {
        "case_sensitive": analyze(named, True),
        "case_insensitive": analyze(named, False),
    }
    output_dir = score_path("quality.jsonl").parent
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"error_analysis_{stamp}.json"
    json_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    text = "\n\n".join(format_report(label, reports[label]) for label in reports)
    print(text)
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
