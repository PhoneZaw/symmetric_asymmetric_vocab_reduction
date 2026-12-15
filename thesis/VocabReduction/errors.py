"""Syllable edit counts, loops, copied names, and short outputs."""

import re
from collections import Counter

from VocabReduction.syllables import syllables


CHARACTER_LOOP = re.compile(r"(.)\1{4,}")
LATIN_TOKEN = re.compile(r"[A-Za-z]{2,}")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
PUNCTUATION_ONLY = re.compile(r"^[၊။\W_]+$")


def edit_counts(reference, hypothesis):
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    cost = [[0] * cols for _ in range(rows)]
    back = [[None] * cols for _ in range(rows)]
    for i in range(1, rows):
        cost[i][0] = i
        back[i][0] = "del"
    for j in range(1, cols):
        cost[0][j] = j
        back[0][j] = "ins"
    for i in range(1, rows):
        for j in range(1, cols):
            if reference[i - 1] == hypothesis[j - 1]:
                choices = [(cost[i - 1][j - 1], "eq")]
            else:
                choices = [(cost[i - 1][j - 1] + 1, "sub")]
            choices.append((cost[i - 1][j] + 1, "del"))
            choices.append((cost[i][j - 1] + 1, "ins"))
            cost[i][j], back[i][j] = min(choices, key=lambda item: item[0])

    substitutions = Counter()
    counts = Counter()
    i, j = rows - 1, cols - 1
    while i > 0 or j > 0:
        step = back[i][j]
        counts[step] += 1
        if step in {"eq", "sub"}:
            if step == "sub":
                substitutions[(reference[i - 1], hypothesis[j - 1])] += 1
            i -= 1
            j -= 1
        elif step == "del":
            i -= 1
        else:
            j -= 1
    edits = counts["sub"] + counts["del"] + counts["ins"]
    return edits, substitutions


def has_ngram_loop(tokens):
    length = len(tokens)
    for width in range(1, 6):
        span = width * 4
        if length < span:
            continue
        for start in range(length - span + 1):
            block = tokens[start:start + width]
            if tokens[start:start + span] == block * 4:
                return True
    return False


def _number_counts(text):
    from VocabReduction.syllables import normalize

    return Counter(NUMBER.findall(normalize(text).replace(",", "")))


def _punctuation_pair(pair):
    left, right = pair
    return bool(PUNCTUATION_ONLY.match(left) and PUNCTUATION_ONLY.match(right))


def analyze(named_rows, case_sensitive=True):
    baseline_name = named_rows[0][0]
    baseline = {row["id"]: row for row in named_rows[0][1]}
    report_models = {}
    pair_counts = Counter()
    substitution_model = "symmetric-mbart-en-my-ft"
    reference_loops = {"character_loops": 0, "ngram_loops": 0}

    for name, rows in named_rows:
        edits = 0
        reference_tokens = 0
        character_loops = 0
        ngram_loops = 0
        any_loop = 0
        short = 0
        different = 0
        latin_total = 0
        latin_absent = 0
        reference_latin = 0
        more_english = 0
        numbers_kept = 0
        numbers_total = 0
        for row in rows:
            reference = row["reference"]
            prediction = row["prediction"]
            ref_syllables = syllables(reference, case_sensitive)
            hyp_syllables = syllables(prediction, case_sensitive)
            sentence_edits, _ = edit_counts(ref_syllables, hyp_syllables)
            edits += sentence_edits
            reference_tokens += len(ref_syllables)
            if name != baseline_name and prediction != baseline[row["id"]]["prediction"]:
                different += 1
            if name == substitution_model:
                base_syllables = syllables(baseline[row["id"]]["prediction"], case_sensitive)
                _, base_substitutions = edit_counts(base_syllables, hyp_syllables)
                pair_counts.update(base_substitutions)
            character = CHARACTER_LOOP.search(prediction) is not None
            ngram = has_ngram_loop(hyp_syllables)
            character_loops += int(character)
            ngram_loops += int(ngram)
            any_loop += int(character or ngram)
            ref_chars = len("".join(reference.split()))
            hyp_chars = len("".join(prediction.split()))
            if ref_chars and hyp_chars * 2 < ref_chars:
                short += 1
            source = row["source"] if case_sensitive else row["source"].lower()
            prediction_latin = LATIN_TOKEN.findall(prediction)
            reference_latin_tokens = LATIN_TOKEN.findall(reference)
            reference_latin += len(reference_latin_tokens)
            if len(prediction_latin) > len(reference_latin_tokens):
                more_english += 1
            for token in prediction_latin:
                latin_total += 1
                compared = token if case_sensitive else token.lower()
                if compared not in source:
                    latin_absent += 1
            source_numbers = _number_counts(row["source"])
            hyp_numbers = _number_counts(prediction)
            numbers_total += sum(source_numbers.values())
            numbers_kept += sum(
                min(count, hyp_numbers[number]) for number, count in source_numbers.items()
            )
        report_models[name] = {
            "sentences": len(rows),
            "wer": (edits / reference_tokens * 100) if reference_tokens else None,
            "reference_tokens": reference_tokens,
            "outputs_different_from_baseline": different if name != baseline_name else 0,
            "character_loops": character_loops,
            "ngram_loops": ngram_loops,
            "any_loop": any_loop,
            "short_outputs": short,
            "latin_tokens": latin_total,
            "latin_tokens_copied_from_source": latin_total - latin_absent,
            "latin_tokens_absent_from_source": latin_absent,
            "name_copy_corruption": (latin_absent / latin_total) if latin_total else None,
            "reference_latin_tokens": reference_latin,
            "sentences_with_more_english_than_reference": more_english,
            "source_numbers": numbers_total,
            "numbers_preserved": numbers_kept,
        }

    for row in named_rows[0][1]:
        reference = row["reference"]
        reference_loops["character_loops"] += int(CHARACTER_LOOP.search(reference) is not None)
        reference_loops["ngram_loops"] += int(has_ngram_loop(syllables(reference, case_sensitive)))

    def as_list(counter):
        return [
            {"baseline": left, "system": right, "count": count}
            for (left, right), count in counter.most_common(10)
        ]

    word_pairs = Counter({pair: count for pair, count in pair_counts.items() if not _punctuation_pair(pair)})
    punctuation_pairs = Counter({pair: count for pair, count in pair_counts.items() if _punctuation_pair(pair)})
    return {
        "case": "sensitive" if case_sensitive else "insensitive",
        "tokenization": (
            "myWord syllables for Myanmar; Latin words and numbers kept whole; "
            "isolated U+1040 read as U+101D; Myanmar digits mapped to 0-9; "
            + ("Latin case kept" if case_sensitive else "Latin case folded")
        ),
        "models": report_models,
        "reference_control": reference_loops,
        "top_baseline_to_symmetric_substitutions": as_list(word_pairs),
        "top_punctuation_substitutions": as_list(punctuation_pairs),
    }


def format_report(label, report):
    lines = [label, report["tokenization"]]
    for name, scores in report["models"].items():
        lines.append(
            f"{name}: WER {scores['wer']:.2f}, "
            f"loops {scores['any_loop']} "
            f"(char {scores['character_loops']}, ngram {scores['ngram_loops']}), "
            f"short {scores['short_outputs']}, "
            f"name corruption {scores['name_copy_corruption']:.4f}, "
            f"numbers {scores['numbers_preserved']}/{scores['source_numbers']}"
        )
    return "\n".join(lines)
