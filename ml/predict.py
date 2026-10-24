import json
import math
import sys
from functools import lru_cache
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib

from ml.preprocess import preprocess_text
from ml.analysis import analyze_text
from config import MIN_ARTICLE_WORDS

MODEL_DIR = Path(__file__).resolve().parent / "models"


@lru_cache(maxsize=1)
def _load_artifacts():
    model_path = MODEL_DIR / "best_model.pkl"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"
    metadata_path = MODEL_DIR / "model_metadata.pkl"

    if not model_path.exists():
        raise FileNotFoundError("Machine learning model not found. Please train the model using:\npython ml/train_model.py")
    if not vectorizer_path.exists():
        raise FileNotFoundError("TF-IDF vectorizer not found. Please train the model using:\npython ml/train_model.py")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    metadata = joblib.load(metadata_path) if metadata_path.exists() else {}
    return model, vectorizer, metadata


def preload_model():
    _load_artifacts()


def _top_features(model, vectorizer, features, predicted_label, limit=10):
    estimator = model
    if not hasattr(estimator, "coef_"):
        calibrated = getattr(model, "calibrated_classifiers_", [])
        if calibrated:
            estimator = getattr(calibrated[0], "estimator", model)

    coefficients = getattr(estimator, "coef_", None)
    if coefficients is None:
        return []

    row = features.tocsr()
    coefficient_rows = coefficients.toarray() if hasattr(coefficients, "toarray") else coefficients
    classes = list(getattr(estimator, "classes_", getattr(model, "classes_", [0, 1])))
    if len(coefficient_rows.shape) == 1:
        coefficient_row = coefficient_rows
        binary_model = True
    elif coefficient_rows.shape[0] == 1:
        coefficient_row = coefficient_rows[0]
        binary_model = True
    else:
        class_index = classes.index(predicted_label)
        coefficient_row = coefficient_rows[class_index]
        binary_model = False

    contributions = []
    for index, value in zip(row.indices, row.data):
        raw_contribution = float(value * coefficient_row[index])
        if binary_model and int(predicted_label) != int(classes[-1]):
            raw_contribution *= -1
        if raw_contribution:
            contributions.append((index, raw_contribution))
    contributions.sort(key=lambda item: -abs(item[1]))
    feature_names = vectorizer.get_feature_names_out()
    return [
        {
            "term": str(feature_names[index]),
            "direction": "Positive" if contribution > 0 else "Negative",
            "effect": "Supports prediction" if contribution > 0 else "Opposes prediction",
            "score": round(abs(contribution), 6),
            "contribution": round(contribution, 6),
        }
        for index, contribution in contributions[:limit]
    ]


def predict_news(text):
    if text is None or not str(text).strip():
        raise ValueError("Please enter a news article.")
    if len(str(text).split()) < MIN_ARTICLE_WORDS:
        raise ValueError(f"Please provide at least {MIN_ARTICLE_WORDS} words so the model has enough context to classify the article.")

    cleaned_text = preprocess_text(text)
    if len(cleaned_text.strip()) < 3:
        raise ValueError("Please enter a longer news article for better analysis.")

    model, vectorizer, metadata = _load_artifacts()
    features = vectorizer.transform([cleaned_text])
    if features.nnz == 0:
        raise ValueError("The article has no terms recognized by this model. Try a different or more detailed article.")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        classes = list(model.classes_)
    else:
        decision = model.decision_function(features)[0]
        classes = [0, 1]
        probabilities = [1 / (1 + __import__('math').exp(-decision)), 1 - (1 / (1 + __import__('math').exp(-decision)))]

    prob_map = {int(cls): float(prob) for cls, prob in zip(classes, probabilities)}
    fake_probability = float(prob_map.get(0, 1.0 - prob_map.get(1, 0.0)))
    real_probability = float(prob_map.get(1, 1.0 - fake_probability))

    predicted_label = int(model.predict(features)[0])
    label_name = "REAL" if predicted_label == 1 else "FAKE"
    confidence = max(fake_probability, real_probability) * 100
    top_features = _top_features(model, vectorizer, features, predicted_label)
    analysis = analyze_text(text, vectorizer)

    return {
        "prediction": label_name,
        "label": predicted_label,
        "fake_probability": round(fake_probability, 4),
        "real_probability": round(real_probability, 4),
        "confidence": round(confidence, 2),
        "model_name": metadata.get("best_model", "unknown"),
        "top_features": top_features,
        "analysis": analysis,
        "keywords": analysis["keywords"],
        "entities": analysis["entities"],
        "explainability": {
            "important_features": top_features,
            "positive_features": [item for item in top_features if item["direction"] == "Positive"],
            "negative_features": [item for item in top_features if item["direction"] == "Negative"],
        },
    }
