import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOPWORDS = None
LEMMATIZER = None


def _ensure_nltk_data():
    global STOPWORDS, LEMMATIZER
    try:
        STOPWORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        STOPWORDS = set(stopwords.words("english"))

    try:
        LEMMATIZER = WordNetLemmatizer()
    except Exception:
        LEMMATIZER = WordNetLemmatizer()


_ensure_nltk_data()


def preprocess_text(text):
    if text is None:
        return ""

    text = str(text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    tokens = word_tokenize(text)
    tokens = [token for token in tokens if token not in STOPWORDS]
    tokens = [LEMMATIZER.lemmatize(token) for token in tokens]
    cleaned_text = " ".join(tokens)
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

    return cleaned_text
