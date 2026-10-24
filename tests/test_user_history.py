import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from database import mongodb


class _Cursor(list):
    def sort(self, *args):
        return self

    def limit(self, count):
        return _Cursor(self[:count])


class _Collection:
    def __init__(self):
        self.count_queries = []
        self.find_queries = []

    def count_documents(self, query):
        self.count_queries.append(query)
        if query.get("prediction") == "REAL":
            return 2
        if query.get("prediction") == "FAKE":
            return 1
        return 3

    def find(self, query, projection=None):
        self.find_queries.append(query)
        timestamp = datetime.now(timezone.utc).isoformat()
        documents = [
            {"user_id": 303, "prediction": "REAL", "confidence": 80, "timestamp": timestamp},
            {"user_id": 303, "prediction": "REAL", "confidence": 80, "timestamp": timestamp},
            {"user_id": 303, "prediction": "FAKE", "confidence": 80, "timestamp": timestamp},
        ]
        if projection:
            documents = [
                {key: document[key] for key, include in projection.items() if include and key in document}
                for document in documents
            ]
        return _Cursor(documents)


class _Client:
    def __init__(self, collection):
        self.collection = collection

    def __getitem__(self, name):
        return {"predictions": self.collection}


class TestAccountScopedHistory(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        path_patcher = patch.object(mongodb, "LOCAL_HISTORY_PATH", Path(self.temp_dir.name) / "predictions.json")
        path_patcher.start()
        self.addCleanup(path_patcher.stop)
        mongo_patcher = patch.object(mongodb, "get_mongo_client", return_value=None)
        mongo_patcher.start()
        self.addCleanup(mongo_patcher.stop)

    def _save(self, news, prediction, user_id):
        label = 1 if prediction == "REAL" else 0
        mongodb.save_prediction(news, prediction, label, 0.2, 0.8, 80, user_id=user_id)

    def test_history_and_analytics_are_separated_by_account(self):
        self._save("Account one real article", "REAL", 101)
        self._save("Account one fake article", "FAKE", 101)
        self._save("Account two fake article", "FAKE", 202)
        self._save("Guest real article", "REAL", None)

        account_one_history = mongodb.get_history(user_id=101)
        account_two_history = mongodb.get_history(user_id=202)
        guest_history = mongodb.get_history(user_id=None)
        account_one_stats = mongodb.get_dashboard_data(user_id=101)["application_stats"]
        account_two_stats = mongodb.get_dashboard_data(user_id=202)["application_stats"]

        self.assertEqual(len(account_one_history), 2)
        self.assertEqual(len(account_two_history), 1)
        self.assertEqual(len(guest_history), 1)
        self.assertEqual(account_one_stats["total_predictions"], 2)
        self.assertEqual(account_one_stats["real_predictions"], 1)
        self.assertEqual(account_two_stats["total_predictions"], 1)
        self.assertEqual(account_two_stats["fake_predictions"], 1)

    def test_unowned_legacy_records_are_guest_only(self):
        path = mongodb.LOCAL_HISTORY_PATH
        path.write_text(json.dumps([{
            "news": "An older article without account ownership",
            "prediction": "REAL",
            "confidence": 80,
            "timestamp": "2026-09-30T00:00:00+00:00",
        }]), encoding="utf-8")

        self.assertEqual(len(mongodb.get_history(user_id=None)), 1)
        self.assertEqual(mongodb.get_history(user_id=101), [])
        self.assertEqual(mongodb.get_dashboard_data(user_id=101)["application_stats"]["total_predictions"], 0)

    def test_dashboard_analytics_aggregate_saved_prediction_details(self):
        timestamp = datetime.now(timezone.utc).isoformat()
        records = [
            {
                "user_id": 101,
                "prediction": "REAL",
                "confidence": 92,
                "timestamp": timestamp,
                "keywords": ["climate", "energy"],
                "explainability": {"important_features": [
                    {"term": "climate", "direction": "Positive", "score": 0.3},
                    {"term": "policy", "direction": "Negative", "score": 0.1},
                ]},
            },
            {
                "user_id": 101,
                "prediction": "FAKE",
                "confidence": 84,
                "timestamp": timestamp,
                "keywords": ["climate", "report"],
                "explainability": {"important_features": [
                    {"term": "climate", "direction": "Negative", "score": 0.2},
                ]},
            },
            {"user_id": 202, "prediction": "FAKE", "confidence": 99, "timestamp": timestamp},
        ]

        data = mongodb._dashboard_data_from_predictions(records, {}, user_id=101)

        self.assertEqual(data["prediction_trends"]["real"][-1], 1)
        self.assertEqual(data["prediction_trends"]["fake"][-1], 1)
        self.assertEqual(data["confidence_distribution"]["counts"], [0, 0, 0, 1, 1])
        self.assertEqual(data["top_keywords"][0], {"word": "climate", "count": 2})
        self.assertEqual(data["feature_importance"][0]["term"], "climate")
        self.assertGreater(data["feature_importance"][0]["supporting_impact"], 0)
        self.assertGreater(data["feature_importance"][0]["opposing_impact"], 0)

    def test_prediction_history_persists_analysis_keywords_entities_and_explanation(self):
        analysis = {"word_count": 35, "sentiment": "Neutral"}
        entities = {"people": ["A. Reporter"], "organizations": [], "locations": [], "dates": []}
        explainability = {"important_features": [{"term": "report", "direction": "Positive"}]}

        mongodb.save_prediction(
            "Article text", "REAL", 1, 0.2, 0.8, 80, user_id=101,
            nlp_analysis=analysis, keywords=["report"], entities=entities,
            explainability=explainability,
        )

        saved = mongodb.get_history(user_id=101)[0]
        self.assertEqual(saved["nlp_analysis"], analysis)
        self.assertEqual(saved["keywords"], ["report"])
        self.assertEqual(saved["entities"], entities)
        self.assertEqual(saved["explainability"], explainability)

    def test_mongodb_history_and_dashboard_queries_include_owner(self):
        collection = _Collection()
        mongo_patcher = patch.object(mongodb, "get_mongo_client", return_value=_Client(collection))
        with mongo_patcher:
            mongodb.get_history(user_id=303)
            stats = mongodb.get_dashboard_data(user_id=303)["application_stats"]

        self.assertEqual(collection.find_queries[0], {"user_id": 303})
        self.assertTrue(all(query.get("user_id") == 303 for query in collection.find_queries))
        self.assertEqual(stats["total_predictions"], 3)
        self.assertEqual(collection.find_queries[-1], {"user_id": 303})


if __name__ == "__main__":
    unittest.main()