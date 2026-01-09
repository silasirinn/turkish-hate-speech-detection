import re
import string
from .zemberek_lite_wrapper import get_zemberek_lite
from .zemberek_real_wrapper import get_zemberek_real

URL_RE = re.compile(r"http\S+|www\.\S+|https\S+", re.MULTILINE)
MENTION_RE = re.compile(r"@\w+")
MULTISPACE_RE = re.compile(r"\s+")

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    # keep Turkish letters
    text = re.sub(r"[^a-zçğıöşü\s]", " ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text

def preprocess_baseline(text: str) -> str:
    return clean_text(text)

def preprocess_morph_lite(text: str) -> str:
    cleaned = clean_text(text)
    z = get_zemberek_lite()
    return z.lemmatize(cleaned)

def preprocess_morph_real(text: str) -> str:
    cleaned = clean_text(text)
    z = get_zemberek_real()
    return z.lemmatize(cleaned)
