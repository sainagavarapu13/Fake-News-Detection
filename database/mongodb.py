import logging
import json
import os
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pymongo import MongoClient

logger = logging.getLogger(__name__)
LOCAL_HISTORY_PATH = Path(__file__).resolve().parent.parent / "instance" / "predictions.json"
_LOCAL_STORE_LOCK = threading.Lock()


def _read_local_predictions():
    try:
        with LOCAL_HISTORY_PATH.open("r", encoding="utf-8") as file:
            records = json.load(file)
        return records if isinstance(records, list) else []
    except FileNotFoundError:
        return []
    except Exception as exc:
        logger.warning("Failed to read local prediction history: %s", exc)
        return []


def _write_local_prediction(document):
    try:
        with _LOCAL_STORE_LOCK:
            LOCAL_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            records = _read_local_predictions()
            records.append(document)
            temporary_path = LOCAL_HISTORY_PATH.with_suffix(".tmp")
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(records, file, ensure_ascii=True)
            temporary_path.replace(LOCAL_HISTORY_PATH)
        return True
    except Exception as exc:
        logger.warning("Failed to save local prediction history: %s", exc)
        return False


def _get_local_history(limit=15, search_query="", prediction_filter="all", user_id=None):
    records = _read_local_predictions()
    records = [item for item in records if item.get("user_id") == user_id]
    if prediction_filter and prediction_filter.lower() != "all":
        expected_prediction = prediction_filter.upper()
        records = [item for item in records if item.get("prediction") == expected_prediction]
    if search_query:
        query = search_query.casefold()
        records = [item for item in records if query in item.get("news", "").casefold()]
    records.sort(key=lambda item: item.get("timestamp", ""), reverse=True)
    return records[:limit]


def _dashboard_data_from_predictions(records, metrics, user_id=None):
    records = [item for item in records if item.get("user_id") == user_id]
    real_predictions = sum(item.get("prediction") == "REAL" for item in records)
    fake_predictions = sum(item.get("prediction") == "FAKE" for item in records)
    confidences = [float(item.get("confidence", 0)) for item in records]
    average_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0

    today = datetime.now(timezone.utc).date()
    trend_dates = [today - timedelta(days=offset) for offset in range(6, -1, -1)]
    trend_counts = {day: {"REAL": 0, "FAKE": 0} for day in trend_dates}
    for record in records:
        timestamp = record.get("timestamp")
        try:
            parsed_timestamp = timestamp if isinstance(timestamp, datetime) else datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            continue
        if parsed_timestamp.tzinfo is None:
            parsed_timestamp = parsed_timestamp.replace(tzinfo=timezone.utc)
        record_date = parsed_timestamp.astimezone(timezone.utc).date()
        prediction = record.get("prediction")
        if record_date in trend_counts and prediction in {"REAL", "FAKE"}:
            trend_counts[record_date][prediction] += 1

    confidence_labels = ["0-59%", "60-69%", "70-79%", "80-89%", "90-100%"]
    confidence_counts = [0] * len(confidence_labels)
    for confidence in confidences:
        if confidence < 60:
            confidence_counts[0] += 1
        elif confidence < 70:
            confidence_counts[1] += 1
        elif confidence < 80:
            confidence_counts[2] += 1
        elif confidence < 90:
            confidence_counts[3] += 1
        else:
            confidence_counts[4] += 1

    keyword_counts = Counter()
    feature_totals = {}
    for record in records:
        analysis = record.get("nlp_analysis") or {}
        keywords = record.get("keywords") or analysis.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [keywords]
        record_keywords = set()
        for keyword in keywords:
            word = keyword.get("word", "") if isinstance(keyword, dict) else keyword
            word = " ".join(str(word).split()).strip()
            if word:
                record_keywords.add(word.casefold())
        keyword_counts.update(record_keywords)

        explainability = record.get("explainability") or {}
        important_features = explainability.get("important_features") or record.get("top_features") or []
        for feature in important_features:
            if not isinstance(feature, dict):
                continue
            term = " ".join(str(feature.get("term", "")).split()).strip()
            if not term:
                continue
            try:
                score = abs(float(feature.get("score", feature.get("contribution", 0)) or 0))
            except (TypeError, ValueError):
                continue
            aggregate = feature_totals.setdefault(term, {"supporting_impact": 0.0, "opposing_impact": 0.0, "appearances": 0})
            direction = feature.get("direction")
            if direction == "Positive":
                aggregate["supporting_impact"] += score
            elif direction == "Negative":
                aggregate["opposing_impact"] += score
            aggregate["appearances"] += 1

    top_keywords = [
        {"word": word, "count": count}
        for word, count in sorted(keyword_counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    ]
    feature_importance = []
    for term, aggregate in feature_totals.items():
        appearances = aggregate["appearances"]
        feature_importance.append({
            "term": term,
            "supporting_impact": round(aggregate["supporting_impact"], 6),
            "opposing_impact": round(aggregate["opposing_impact"], 6),
            "impact": round((aggregate["supporting_impact"] + aggregate["opposing_impact"]) / appearances, 6),
            "appearances": appearances,
        })
    feature_importance.sort(key=lambda item: (-item["impact"], item["term"]))

    return {
        "application_stats": {
            "total_predictions": len(records),
            "real_predictions": real_predictions,
            "fake_predictions": fake_predictions,
            "average_confidence": average_confidence,
        },
        "metrics": metrics,
        "prediction_distribution": {"REAL": real_predictions, "FAKE": fake_predictions},
        "prediction_trends": {
            "labels": [day.strftime("%b %d") for day in trend_dates],
            "real": [trend_counts[day]["REAL"] for day in trend_dates],
            "fake": [trend_counts[day]["FAKE"] for day in trend_dates],
        },
        "confidence_distribution": {"labels": confidence_labels, "counts": confidence_counts},
        "top_keywords": top_keywords,
        "feature_importance": feature_importance[:10],
    }


def get_mongo_client():
    uri = os.getenv("MONGODB_URI")
    if not uri:
        logger.info("MONGODB_URI is not configured. Using local prediction history.")
        return None

    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        return client
    except Exception as exc:
        logger.warning("MongoDB is unavailable: %s", exc)
        return None


def save_prediction(
    news,
    prediction,
    label,
    fake_probability,
    real_probability,
    confidence,
    user_id=None,
    nlp_analysis=None,
    keywords=None,
    entities=None,
    explainability=None,
    source=None,
):
    document = {
        "news": news,
        "user_id": user_id,
        "prediction": prediction,
        "label": int(label),
        "fake_probability": float(fake_probability),
        "real_probability": float(real_probability),
        "confidence": float(confidence),
        "nlp_analysis": nlp_analysis or {},
        "keywords": keywords or [],
        "entities": entities or {"people": [], "organizations": [], "locations": [], "dates": []},
        "explainability": explainability or {"important_features": [], "positive_features": [], "negative_features": []},
        "source": source or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    client = get_mongo_client()
    if client is None:
        return _write_local_prediction(document)

    try:
        db = client["fake_news_db"]
        collection = db["predictions"]
        collection.insert_one(document)
        return True
    except Exception as exc:
        logger.warning("Failed to save prediction: %s", exc)
        return _write_local_prediction(document)


def get_history(limit=15, search_query="", prediction_filter="all", user_id=None):
    client = get_mongo_client()
    if client is None:
        return _get_local_history(limit, search_query, prediction_filter, user_id)

    try:
        db = client["fake_news_db"]
        collection = db["predictions"]
        query = {"user_id": user_id}
        if prediction_filter and prediction_filter != "all":
            query["prediction"] = prediction_filter.upper()
        if search_query:
            query["news"] = {"$regex": search_query, "$options": "i"}
        documents = list(collection.find(query).sort("timestamp", -1).limit(limit))
        return documents
    except Exception as exc:
        logger.warning("Failed to fetch prediction history: %s", exc)
        return _get_local_history(limit, search_query, prediction_filter, user_id)


def get_dashboard_data(user_id=None):
    client = get_mongo_client()
    metrics_path = Path(__file__).resolve().parent.parent / "ml" / "models" / "metrics.json"
    metrics = {}

    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as file:
                metrics = json.load(file)
        except Exception as exc:
            logger.warning("Could not load metrics file: %s", exc)

    if client is None:
        return _dashboard_data_from_predictions(_read_local_predictions(), metrics, user_id)

    try:
        db = client["fake_news_db"]
        collection = db["predictions"]
        query = {"user_id": user_id}
        projection = {
            "_id": 0,
            "user_id": 1,
            "prediction": 1,
            "confidence": 1,
            "timestamp": 1,
            "keywords": 1,
            "nlp_analysis": 1,
            "explainability": 1,
            "top_features": 1,
        }
        records = list(collection.find(query, projection))
        return _dashboard_data_from_predictions(records, metrics, user_id)
    except Exception as exc:
        logger.warning("Failed to build dashboard metrics: %s", exc)
        return _dashboard_data_from_predictions(_read_local_predictions(), metrics, user_id)
