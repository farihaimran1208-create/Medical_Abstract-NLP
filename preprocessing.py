"""
preprocessing.py
----------------
Text-cleaning pipeline shared by the training script, the notebook and the
Streamlit app, so that training-time and prediction-time preprocessing are
EXACTLY the same (this is important - otherwise the saved model would see
differently-processed text in the web app than it saw during training).

Steps
  1. Lower-casing
  2. Remove URLs, e-mail addresses and HTML tags
  3. Remove numbers and punctuation / special characters (keep letters only)
  4. Tokenisation (simple regex tokenizer - no external data download needed)
  5. Stop-word removal (scikit-learn English stop-word list)
  6. Remove very short tokens (length <= 2)
  7. Stemming (Porter stemmer) to reduce words to their root form
"""
import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_STEMMER = PorterStemmer()
_STOPWORDS = frozenset(ENGLISH_STOP_WORDS)

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL_RE = re.compile(r"\S+@\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_SPACES_RE = re.compile(r"\s+")


@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    return _STEMMER.stem(word)


def clean_text(text: str) -> str:
    """Return the cleaned + stemmed version of *text* as a single string."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text).strip()
    tokens = [
        _stem(tok)
        for tok in text.split()
        if len(tok) > 2 and tok not in _STOPWORDS
    ]
    return " ".join(tokens)


if __name__ == "__main__":
    demo = ("Catheterization laboratory events and hospital outcome with direct "
            "angioplasty for acute myocardial infarction in 250 patients (p<0.05).")
    print("RAW  :", demo)
    print("CLEAN:", clean_text(demo))
