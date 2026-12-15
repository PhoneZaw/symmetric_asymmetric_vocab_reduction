"""Myanmar syllable tokens shared by TER, syllable BLEU, and the error counts.

1. An isolated Myanmar digit zero (U+1040) is read as the letter wa (U+101D).
2. Myanmar digits are mapped to 0-9.
3. Myanmar runs are split by myWord. Latin words and numbers stay whole.
   Every other symbol is one token. Spaces in the original text are ignored.
"""

import re
import sys

from VocabReduction.config import myword_dir


_myword = myword_dir()
if str(_myword) not in sys.path:
    sys.path.insert(0, str(_myword))
import syl_segment  # noqa: E402


MYANMAR_RANGES = "\u1000-\u109f\ua9e0-\ua9ff\uaa60-\uaa7f"
MYANMAR_RUN = re.compile(f"[{MYANMAR_RANGES}]+")
ISOLATED_ZERO = re.compile(r"(?<![၀-၉0-9])၀(?![၀-၉0-9])")
MYANMAR_DIGITS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
TOKEN = re.compile(
    r"[A-Za-z]+"
    r"|[0-9]+(?:[.,][0-9]+)*"
    f"|[{MYANMAR_RANGES}]+"
    r"|\S"
)
TOKENS = "WER tokens (syllables)"


def normalize(text):
    text = ISOLATED_ZERO.sub("ဝ", text)
    return text.translate(MYANMAR_DIGITS)


def syllables(text, case_sensitive=True):
    tokens = []
    for chunk in TOKEN.findall(normalize(text)):
        if MYANMAR_RUN.fullmatch(chunk):
            syl_segment.delimiter = " "
            tokens.extend(token for token in syl_segment.syllable(chunk).split(" ") if token)
        else:
            if not case_sensitive and chunk.isascii() and chunk.isalpha():
                chunk = chunk.lower()
            tokens.append(chunk)
    return tokens


def segment(text):
    """Syllable tokens joined by single spaces."""
    return " ".join(syllables(text))
