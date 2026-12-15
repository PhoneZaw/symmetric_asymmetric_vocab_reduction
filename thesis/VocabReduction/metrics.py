"""Corpus scores and paired bootstrap tests.

Sentence scores use FLORES-200 BLEU, chrF with word order 0, and TER on the
syllable tokens. Syllable scores join those tokens with spaces. Syllable BLEU
then uses tokenize="none". Syllable chrF keeps the boundary spaces. Syllable
chrF++ drops spaces inside character n-grams and treats the syllables as words.
"""

import os

from VocabReduction.syllables import segment, syllables


CHAR_ORDER = 6
BETA = 2
SEED = 12345
ALPHA = 0.05
N_SAMPLES = 1000
TER_SETUP = (
    "myWord syllables for Myanmar; Latin words and numbers kept whole; "
    "other symbols one token each; case kept; "
    "TER normalized=False asian_support=False case_sensitive=True"
)


def _prepare_ter(text):
    return " ".join(syllables(text))


class SyllableTER:
    def __init__(self):
        from sacrebleu.metrics import TER

        self.metric = TER(normalized=False, asian_support=False, case_sensitive=True)
        self.metric._preprocess_segment = _prepare_ter

    def corpus_score(self, hypotheses, references):
        return self.metric.corpus_score(hypotheses, references)


def chrf_metric(word_order=0, whitespace=None):
    from sacrebleu.metrics import CHRF

    kwargs = {"char_order": CHAR_ORDER, "word_order": word_order, "beta": BETA}
    if whitespace is not None:
        kwargs["whitespace"] = whitespace
    return CHRF(**kwargs)


def score_sentences(rows):
    from sacrebleu.metrics import BLEU

    hypotheses = [row["prediction"] for row in rows]
    references = [row["reference"] for row in rows]
    chrf = chrf_metric(word_order=0)
    ter = SyllableTER()
    return {
        "BLEU": BLEU(tokenize="flores200").corpus_score(hypotheses, [references]).score,
        "chrF": chrf.corpus_score(hypotheses, [references]).score,
        "TER": ter.corpus_score(hypotheses, [references]).score,
        "chrF_setup": "CHRF char_order=6 word_order=0 beta=2",
        "TER_setup": TER_SETUP,
    }


def score_syllable_bleu_chrf(rows):
    from sacrebleu.metrics import BLEU

    hypotheses = [segment(row["prediction"]) for row in rows]
    references = [segment(row["reference"]) for row in rows]
    bleu = BLEU(tokenize="none", force=True)
    chrf = chrf_metric(word_order=0, whitespace=True)
    return {
        "BLEU": bleu.corpus_score(hypotheses, [references]).score,
        "chrF": chrf.corpus_score(hypotheses, [references]).score,
        "tokens": "WER tokens (syllables)",
        "chrF_whitespace": True,
    }, hypotheses, references


def score_syllable_chrfpp(hypotheses, references):
    metric = chrf_metric(word_order=2)
    return {
        "chrF++": metric.corpus_score(hypotheses, [references]).score,
        "char_order": CHAR_ORDER,
        "word_order": 2,
        "beta": BETA,
        "chrF_whitespace": False,
        "signature": str(metric.get_signature()),
    }


def _rename_chrf(scores):
    if "chrF2" in scores:
        scores["chrF"] = scores.pop("chrF2")
    if "chrF2++" in scores:
        scores["chrF++"] = scores.pop("chrF2++")
    return scores


def paired_bootstrap(names, hypotheses, references, metrics, n_samples=N_SAMPLES):
    from sacrebleu.significance import PairedTest

    os.environ["SACREBLEU_SEED"] = str(SEED)
    paired = PairedTest(
        named_systems=[(name, hypotheses[name]) for name in names],
        metrics=metrics,
        references=[references],
        test_type="bs",
        n_samples=n_samples,
        n_jobs=1,
    )
    signatures = {name: str(metric.get_signature()) for name, metric in metrics.items()}
    scores = _rename_chrf(paired())
    return signatures, scores


def sentence_metrics():
    from sacrebleu.metrics import BLEU

    return {
        "BLEU": BLEU(tokenize="flores200"),
        "chrF": chrf_metric(word_order=0),
        "TER": SyllableTER().metric,
    }


def syllable_metrics():
    from sacrebleu.metrics import BLEU

    return {
        "BLEU": BLEU(tokenize="none", force=True),
        "chrF++": chrf_metric(word_order=2),
    }


HIGHER_IS_BETTER = {
    "BLEU": True,
    "chrF": True,
    "chrF++": True,
    "TER": False,
}


def comparisons(names, scores, signatures):
    baseline_name = names[0]
    rows = []
    metric_names = [name for name in scores if name != "System"]
    for metric in metric_names:
        results = scores[metric]
        baseline = results[0]
        print(metric)
        print(f"  {baseline_name:<28} {baseline.score:.2f}")
        for system_name, result in zip(names[1:], results[1:]):
            delta = result.score - baseline.score
            higher = HIGHER_IS_BETTER[metric]
            if delta == 0:
                better = "tie"
            elif (delta > 0) == higher:
                better = system_name
            else:
                better = baseline_name
            significant = result.p_value < ALPHA
            print(
                f"  {system_name:<28} {result.score:.2f}  "
                f"delta {delta:+.2f}  p {result.p_value:.4f}"
                f"{' *' if significant else ''}"
            )
            rows.append({
                "metric": metric,
                "system": system_name,
                "baseline": baseline_name,
                "baseline_score": baseline.score,
                "system_score": result.score,
                "delta": delta,
                "better": better,
                "p_value": result.p_value,
                "significant": significant,
                "signature": signatures.get(metric, ""),
            })
        print()
    return rows
