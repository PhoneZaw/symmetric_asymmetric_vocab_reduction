"""Saved checkpoints used by the evaluation scripts.

Paths are relative to the models directory. The public mBART checkpoint is
loaded from the Hub.
"""

from dataclasses import dataclass
from pathlib import Path

from VocabReduction.config import HUB_MODEL, LANGUAGES, models_dir, prediction_dir


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: str
    loader: str
    lang: str
    suites: tuple


def _spec(name, path, loader, lang, *suites):
    return ModelSpec(name, path, loader, lang, suites)


MODELS = (
    _spec("mbart-large-50-m2m", HUB_MODEL, "hub", "my", "quality-my-before"),
    _spec("symmetric-mbart-en-my", "en-my/symmetric-mbart-en-my", "standard", "my", "quality-my-before"),
    _spec(
        "mbart-large-50-m2m-ft",
        "en-my/mbart-large-50-m2m-my-ft/checkpoint-9375",
        "standard",
        "my",
        "quality-my-after",
        "efficiency-my",
        "precision",
        "error-analysis",
        "threshold-prune-then-ft",
        "threshold-ft-then-prune",
        "decoder",
        "widening-my",
    ),
    _spec(
        "symmetric-mbart-ft-en-my",
        "en-my/symmetric-mbart-ft-en-my",
        "standard",
        "my",
        "quality-my-after",
        "efficiency-my",
        "threshold-ft-then-prune",
    ),
    _spec(
        "symmetric-mbart-en-my-ft",
        "en-my/symmetric-mbart-en-my-ft/checkpoint-9375",
        "standard",
        "my",
        "quality-my-after",
        "efficiency-my",
        "precision",
        "error-analysis",
        "threshold-prune-then-ft",
    ),
    _spec(
        "asymmetric-mbart-en-my-ft",
        "en-my/asymmetric-mbart-en-my-ft/final-model",
        "asym",
        "my",
        "quality-my-after",
        "efficiency-my",
        "precision",
        "error-analysis",
        "widening-my",
    ),
    _spec("mbart-my-P0-ft", "en-my/mbart-my-P0-ft/checkpoint-9375", "standard", "my", "threshold-prune-then-ft"),
    _spec("mbart-my-P7-ft", "en-my/mbart-my-P7-ft/checkpoint-9375", "standard", "my", "threshold-prune-then-ft"),
    _spec("mbart-my-P5-ft", "en-my/mbart-my-P5-ft/checkpoint-9375", "standard", "my", "threshold-prune-then-ft"),
    _spec("mbart-my-P4-ft", "en-my/mbart-my-P4-ft/checkpoint-9375", "standard", "my", "threshold-prune-then-ft"),
    _spec("mbart-ft-my-P0", "en-my/mbart-ft-my-P0", "standard", "my", "threshold-ft-then-prune"),
    _spec("mbart-ft-my-P7", "en-my/mbart-ft-my-P7", "standard", "my", "threshold-ft-then-prune"),
    _spec("mbart-ft-my-P5", "en-my/mbart-ft-my-P5", "standard", "my", "threshold-ft-then-prune"),
    _spec("mbart-ft-my-P4", "en-my/mbart-ft-my-P4", "standard", "my", "threshold-ft-then-prune"),
    _spec("mbart-d-en-my-ft-full", "en-my/mbart-d-en-my-full-ft/final-model", "asym", "my", "decoder"),
    _spec("mbart-d-en-my-ft", "en-my/mbart-d-en-my-ft/final-model", "asym", "my", "decoder"),
    _spec("mbart-d-my-ft", "en-my/mbart-d-my-ft/final-model", "asym", "my", "decoder", "widening-my"),
    _spec("mbart-d-my-P5-ft", "en-my/mbart-d-my-P5-ft/final-model", "asym", "my", "decoder"),
    _spec("mbart-d-my-P4-ft", "en-my/mbart-d-my-P4-ft/final-model", "asym", "my", "decoder"),
    _spec("asymmetric-mbart-en+my-my-ft", "en-my/asymmetric-mbart-en+my-my-ft/final-model", "asym", "my", "widening-my"),
    _spec(
        "asymmetric-mbart-en-en+my-ft",
        "en-my/asymmetric-mbart-en-en+my-ft/final-model",
        "asym",
        "my",
        "widening-my",
    ),
    _spec("mbart-large-50-m2m", HUB_MODEL, "hub", "th", "quality-th-before"),
    _spec("symmetric-mbart-en-th", "en-th/symmetric-mbart-en-th", "standard", "th", "quality-th-before"),
    _spec(
        "mbart-large-50-m2m-ft",
        "en-th/mbart-large-50-m2m-th-ft/checkpoint-9375",
        "standard",
        "th",
        "quality-th-after",
        "efficiency-th",
    ),
    _spec(
        "symmetric-mbart-en-th-ft",
        "en-th/symmetric-mbart-en-th-ft/checkpoint-9375",
        "standard",
        "th",
        "quality-th-after",
        "efficiency-th",
    ),
    _spec("symmetric-mbart-ft-en-th", "en-th/symmetric-mbart-ft-en-th", "standard", "th", "quality-th-after"),
    _spec(
        "asymmetric-mbart-en-th-ft",
        "en-th/asymmetric-mbart-en-th-ft/final-model",
        "asym",
        "th",
        "quality-th-after",
        "efficiency-th",
    ),
    _spec(
        "asymmetric-mbart-en+th-th-ft",
        "en-th/asymmetric-mbart-en+th-th-ft/final-model",
        "asym",
        "th",
        "widening-th",
    ),
    _spec(
        "asymmetric-mbart-en-en+th-ft",
        "en-th/asymmetric-mbart-en-en+th-ft/final-model",
        "asym",
        "th",
        "widening-th",
    ),
    _spec("mbart-large-50-m2m", HUB_MODEL, "hub", "de", "quality-de-before"),
    _spec("symmetric-mbart-en-de", "en-de/symmetric-mbart-en-de", "standard", "de", "quality-de-before"),
    _spec(
        "mbart-large-50-m2m-ft",
        "en-de/mbart-large-50-m2m-de-ft/checkpoint-9375",
        "standard",
        "de",
        "quality-de-after",
        "efficiency-de",
    ),
    _spec(
        "symmetric-mbart-en-de-ft",
        "en-de/symmetric-mbart-en-de-ft/checkpoint-9375",
        "standard",
        "de",
        "quality-de-after",
        "efficiency-de",
    ),
    _spec("symmetric-mbart-ft-en-de", "en-de/symmetric-mbart-ft-en-de", "standard", "de", "quality-de-after"),
    _spec(
        "asymmetric-mbart-en-de-ft",
        "en-de/asymmetric-mbart-en-de-ft/final-model",
        "asym",
        "de",
        "quality-de-after",
        "efficiency-de",
    ),
    _spec("mbart-nli-hi-ft", "nli/mbart-nli-hi-ft/checkpoint-9375", "standard", "hi", "nli-hi", "nli-my"),
    _spec("mbart-nli-hi-ft-en-my", "nli/mbart-nli-hi-ft-en-my", "standard", "my", "nli-my"),
    _spec("mbart-nli-my-ft", "nli/mbart-nli-my-ft/checkpoint-9375", "standard", "my", "nli-my"),
)

MAIN_BEFORE = ("mbart-large-50-m2m", "symmetric-mbart-en-my")
MAIN_AFTER = (
    "mbart-large-50-m2m-ft",
    "symmetric-mbart-ft-en-my",
    "symmetric-mbart-en-my-ft",
    "asymmetric-mbart-en-my-ft",
)


def suites():
    names = []
    for spec in MODELS:
        for suite in spec.suites:
            if suite not in names:
                names.append(suite)
    return names


def select_models(suite=None, names=None, lang=None):
    specs = list(MODELS)
    if suite:
        specs = [spec for spec in specs if suite in spec.suites]
    if names:
        wanted = set(names)
        specs = [spec for spec in specs if spec.name in wanted]
    if lang:
        specs = [spec for spec in specs if spec.lang == lang]
    unique = []
    seen = set()
    for spec in specs:
        key = (spec.name, spec.path, spec.lang)
        if key in seen:
            continue
        seen.add(key)
        unique.append(spec)
    if not unique:
        raise SystemExit("No saved models matched that selection.")
    return unique


def resolve_path(spec):
    if spec.loader == "hub":
        return spec.path
    path = Path(spec.path)
    if not path.is_absolute():
        path = models_dir() / path
    if not path.exists():
        raise FileNotFoundError(f"Saved model is missing: {path}")
    return str(path)


def prediction_path(spec, device, dtype):
    return prediction_dir() / f"{spec.name}__{spec.lang}__{device}_{dtype}.csv"


def add_selection_arguments(parser):
    parser.add_argument("--suite", choices=suites())
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--lang", choices=sorted(language for language in LANGUAGES if language != "hi"))
    parser.add_argument("--list", action="store_true")


def print_selection(specs):
    for spec in specs:
        print(f"{spec.lang:<4} {spec.loader:<8} {spec.name:<32} {spec.path}")
