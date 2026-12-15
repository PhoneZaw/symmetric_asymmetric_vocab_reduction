"""Paths and the settings shared by training and evaluation.

Models default to models/ in this project. Results default to results/ in
this project. Cached test sets go to results/datasets. myWord is looked up in
third_party/myWord. Each place can be moved with an environment variable:

    MBART_MODELS   checkpoint root
    MBART_RESULTS  scores and prediction files
    MBART_DATA     cached aligned test sets
    MBART_MYWORD   directory that contains syl_segment.py
"""

import os
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent

HUB_MODEL = "facebook/mbart-large-50-many-to-many-mmt"
NLI_PARENT = "facebook/mbart-large-50"

NUM_BEAMS = 5
EARLY_STOPPING = True
GENERATE_MAX_LENGTH = 200
TRAIN_MAX_LENGTH = 96

LANGUAGES = {
    "my": {"source": "en_XX", "target": "my_MM", "xnli": "my"},
    "th": {"source": "en_XX", "target": "th_TH", "xnli": "th"},
    "de": {"source": "en_XX", "target": "de_DE", "xnli": "de"},
    "hi": {"source": "hi_IN", "target": "en_XX", "xnli": "hi"},
}


MODELS_DIR = PROJECT_DIR / "models"


def models_dir():
    return Path(os.environ.get("MBART_MODELS", MODELS_DIR))


def results_dir():
    return Path(os.environ.get("MBART_RESULTS", PROJECT_DIR / "results"))


def data_dir():
    return Path(os.environ.get("MBART_DATA", results_dir() / "datasets"))


def myword_dir():
    configured = os.environ.get("MBART_MYWORD")
    if configured:
        return Path(configured)
    bundled = PROJECT_DIR / "third_party" / "myWord"
    if (bundled / "syl_segment.py").is_file():
        return bundled
    raise FileNotFoundError(
        "myWord was not found. Set MBART_MYWORD to the directory that contains syl_segment.py."
    )


def language_dir(lang, root=None):
    return Path(root or models_dir()) / f"en-{lang}"


def nli_dir(root=None):
    return Path(root or models_dir()) / "nli"


def prediction_dir():
    return results_dir() / "predictions"


def score_dir():
    return results_dir() / "scores"
