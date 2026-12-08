"""Reusable text preprocessing for training and prediction."""

import html
import re
import unicodedata

IMPORTANT_TERMS = {
    "not", "no", "never", "unable", "failed", "failure", "error", "urgent",
    "immediately", "crash", "crashes", "down", "blocked", "cannot", "can't",
    "lost", "payment", "refund", "security", "breach", "outage",
}


def clean_text(text: object) -> str:
    """Clean ticket text without removing common negation terms."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    if not value.strip():
        return ""
    value = html.unescape(value)
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = value.lower()
    value = re.sub(r"[^a-z0-9\s']", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def preprocess_text(text: object) -> str:
    """Clean, tokenize, and lightly remove stopwords from ticket text."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    try:
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words("english"))
    except (ImportError, LookupError):
        stop_words = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
            "this", "to", "was", "were", "with",
        }
    stop_words -= IMPORTANT_TERMS
    tokens = [token for token in re.findall(r"[a-z0-9']+", cleaned) if token not in stop_words]
    return " ".join(tokens)
