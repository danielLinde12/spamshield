"""Text cleaning for SpamShield.

The trained model runs `clean_series` as its first step, so the app cleans
messages exactly the same way the training data was cleaned. If you change
the cleaning rules, retrain the model (python -m src.train).
"""

import re

import pandas as pd

# Order matters: emails and URLs are replaced before phone numbers,
# so digits inside a link aren't mistaken for a phone number.
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(com|net|org|co|uk|ly|io|info|biz)(/\S*)?)",
                    re.IGNORECASE)
PHONE_RE = re.compile(r"\+?\d[\d\s\-()]{6,}\d")  # 8+ digits, allowing spaces, dashes, brackets
MONEY_RE = re.compile(r"[£$€]\s?\d+([.,]\d+)?")
NON_WORD_RE = re.compile(r"[^a-z0-9\s]")
SPACES_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean one message.

    Example:
        "WIN £1000! Call 0871-872-9758 or visit bit.ly/x7Kq"
        -> "win moneytoken call phonetoken or visit urltoken"
    """
    if not isinstance(text, str):
        return ""
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = MONEY_RE.sub(" moneytoken ", text)
    text = text.lower()
    text = NON_WORD_RE.sub(" ", text)
    return SPACES_RE.sub(" ", text).strip()


def clean_series(texts) -> list:
    """Clean a list/Series of messages. Used as the first step of the model pipeline."""
    return [clean_text(t) for t in pd.Series(texts).tolist()]
