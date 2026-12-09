"""Text normalisation shared by the alias tables and the extractor."""
import html
import re
import unicodedata

_WORD = re.compile(r"[^\W_]+", re.UNICODE)   # letters/digits; splits on - ' _ . etc.


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def norm(text: str) -> str:
    """'Sergio Pérez' -> 'sergio perez'; 'Spa-Francorchamps' -> 'spa francorchamps'."""
    return " ".join(tokens(text))


def tokens(text: str) -> list[str]:
    text = strip_accents(html.unescape(text)).lower()
    return _WORD.findall(text)


def raw_tokens(text: str) -> list[str]:
    """Same split as tokens() but keeps the original case (needed for 3-letter driver codes)."""
    return _WORD.findall(strip_accents(html.unescape(text)))
