import re
from collections import defaultdict

from langdetect import DetectorFactory, LangDetectException, detect
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import TreebankWordTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer

from ml.preprocess import preprocess_text

DetectorFactory.seed = 0

LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bn": "Bengali",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mr": "Marathi",
    "nl": "Dutch",
    "pt": "Portuguese",
    "ru": "Russian",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
}

DATE_PATTERN = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{4})\b",
    re.IGNORECASE,
)


def _sentences(text):
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if sentence.strip()]


def _words(text):
    return re.findall(r"\b[\w]+(?:['’][\w]+)?\b", text, flags=re.UNICODE)


def detect_language(text):
    words = _words(str(text or ""))
    try:
        code = detect(text) if len(words) >= 5 else "unknown"
    except LangDetectException:
        code = "unknown"
    name = LANGUAGE_NAMES.get(code, code.upper() if code != "unknown" else "Unknown")
    return code, name


def _readability_score(words, sentences, text):
    if not words or not sentences:
        return None
    syllable_count = 0
    for word in words:
        groups = re.findall(r"[aeiouy]+", word.lower())
        syllables = max(1, len(groups) - (1 if word.lower().endswith("e") and len(groups) > 1 else 0))
        syllable_count += syllables
    return round(206.835 - 1.015 * (len(words) / len(sentences)) - 84.6 * (syllable_count / len(words)), 2)


def _sentiment_analysis(sentences):
    try:
        analyzer = SentimentIntensityAnalyzer()
    except LookupError:
        return {
            "sentiment": "Unavailable",
            "sentiment_percentages": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
            "sentiment_method": "VADER lexicon is not installed; run the NLTK setup command in README.md.",
        }

    counts = {"positive": 0, "neutral": 0, "negative": 0}
    compound_scores = []
    for sentence in sentences:
        compound = analyzer.polarity_scores(sentence)["compound"]
        compound_scores.append(compound)
        bucket = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
        counts[bucket] += 1

    sentence_total = max(1, len(sentences))
    percentages = {key: round(value * 100 / sentence_total, 1) for key, value in counts.items()}
    average_compound = sum(compound_scores) / sentence_total
    sentiment = "Positive" if average_compound >= 0.05 else "Negative" if average_compound <= -0.05 else "Neutral"
    return {
        "sentiment": sentiment,
        "sentiment_percentages": percentages,
        "sentiment_method": "VADER sentence-level polarity",
    }


def _extract_entities(text, limit=12):
    entities = {"people": [], "organizations": [], "locations": [], "dates": []}
    for match in DATE_PATTERN.finditer(text):
        value = match.group().strip()
        if value not in entities["dates"]:
            entities["dates"].append(value)

    try:
        tokens = TreebankWordTokenizer().tokenize(text)
        tree = nltk.ne_chunk(nltk.pos_tag(tokens), binary=False)
    except LookupError:
        return entities, "NLTK named-entity models are not installed; run the NLTK setup command in README.md."

    category_names = {
        "PERSON": "people",
        "ORGANIZATION": "organizations",
        "GPE": "locations",
        "LOCATION": "locations",
        "FACILITY": "locations",
    }
    for subtree in tree.subtrees(lambda node: node.label() in category_names):
        category = category_names[subtree.label()]
        name = " ".join(token for token, _ in subtree.leaves())
        if name and name not in entities[category]:
            entities[category].append(name)

    for category in ("people", "organizations", "locations", "dates"):
        entities[category] = entities[category][:limit]
    return entities, "NLTK named-entity chunker; date patterns extracted from article text."


def _extract_keywords(text, vectorizer=None):
    try:
        cleaned_text = preprocess_text(text)
    except LookupError:
        return [], "Required NLTK preprocessing data is missing; install the resources listed in README.md."
    if not cleaned_text:
        return [], None
    try:
        if vectorizer is None:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            features = vectorizer.fit_transform([cleaned_text])
        else:
            features = vectorizer.transform([cleaned_text])
    except ValueError:
        return [], "No trained TF-IDF terms matched this article."

    feature_names = vectorizer.get_feature_names_out()
    row = features.tocsr()
    weighted_terms = sorted(zip(row.indices, row.data), key=lambda item: -item[1])[:10]
    keywords = [
        {"word": str(feature_names[index]), "score": round(float(score), 5)}
        for index, score in weighted_terms
    ]
    return keywords, None


def analyze_text(text, vectorizer=None):
    text = str(text or "").strip()
    words = _words(text)
    sentences = _sentences(text)
    paragraphs = [paragraph for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]

    language_code, language_name = detect_language(text)

    sentiment_result = _sentiment_analysis(sentences)
    entities, entity_method = _extract_entities(text)
    keywords, keyword_warning = _extract_keywords(text, vectorizer)
    sentiment_percentages = sentiment_result["sentiment_percentages"]
    sentiment_breakdown = {
        key: {"percentage": value, "sentences": round(value * len(sentences) / 100)}
        for key, value in sentiment_percentages.items()
    }

    return {
        "language": language_name,
        "language_code": language_code,
        "supported_for_prediction": language_code == "en",
        "word_count": len(words),
        "character_count": len(text),
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
        "average_sentence_length": round(len(words) / len(sentences), 2) if sentences else 0,
        "estimated_read_minutes": max(1, (len(words) + 219) // 220),
        "readability_score": _readability_score(words, sentences, text) if language_code == "en" else None,
        "sentiment": sentiment_result["sentiment"],
        "sentiment_percentages": sentiment_percentages,
        "sentiment_breakdown": sentiment_breakdown,
        "sentiment_method": sentiment_result["sentiment_method"],
        "keywords": keywords,
        "keyword_method": "Trained TF-IDF vectorizer" if vectorizer is not None else "Article-local TF-IDF ranking",
        "keyword_warning": keyword_warning,
        "entities": entities,
        "entity_method": entity_method,
    }


def summarize_article(text, max_sentences=3):
    sentences = _sentences(str(text or ""))
    if not sentences:
        return {"summary": "", "sentences": 0, "method": "Extractive keyword ranking"}

    word_count = defaultdict(int)
    for word in _words(" ".join(sentences)):
        word_count[word.lower()] += 1
    scored = []
    for index, sentence in enumerate(sentences):
        terms = [word.lower() for word in _words(sentence)]
        score = sum(word_count[word] for word in terms) / max(len(terms), 1)
        scored.append((score, index, sentence))

    selected = sorted(scored, key=lambda item: (-item[0], item[1]))[:max(1, max_sentences)]
    summary = " ".join(sentence for _, _, sentence in sorted(selected, key=lambda item: item[1]))
    return {"summary": summary, "sentences": len(selected), "method": "Extractive keyword ranking"}