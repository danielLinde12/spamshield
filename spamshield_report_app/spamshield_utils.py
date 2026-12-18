import re
from nltk.tokenize import RegexpTokenizer

_URL = re.compile(r"(?:https?://\S+|www\.\S+|\b[\w-]+\.(?:com|co\.uk|net|org|biz|info|ly|gl|me|io)\b\S*)", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_PHONE = re.compile(r"\b\d[\d ]{8,}\d\b")
_MONEY = re.compile(r"[£$€]\s?\d+(\.\d+)?")
_NUM = re.compile(r"\b\d+\b")
_TOKENIZER = RegexpTokenizer(r"[a-z]+")

def clean_text(text):
    """Lowercase, swap special patterns for tokens, drop punctuation, tokenize with NLTK."""
    t = str(text).lower()
    t = _URL.sub(" urltoken ", t)
    t = _EMAIL.sub(" emailtoken ", t)
    t = _PHONE.sub(" phonetoken ", t)
    t = _MONEY.sub(" moneytoken ", t)
    t = _NUM.sub(" numtoken ", t)
    return " ".join(_TOKENIZER.tokenize(t))
