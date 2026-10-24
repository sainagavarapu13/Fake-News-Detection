import unittest

from ml.predict import predict_news


class TestPrediction(unittest.TestCase):
    def test_rejects_text_with_no_model_vocabulary(self):
        sample = "Quantum nebula quasar xenolith zephyr glaucous umbral verdigris syzygy zirconium tessellate " * 5
        with self.assertRaisesRegex(ValueError, "no terms recognized"):
            predict_news(sample)

    def test_predict_news_returns_valid_format(self):
        sample = (
            "The government announced a major economic policy in the city while the department "
            "reported a strong growth forecast and new infrastructure support for local workers. "
            "Officials said the program will be reviewed by independent auditors, and the full "
            "report includes projected costs, implementation dates, public comments, and expected "
            "effects on regional employment over the next several years. The agency also published "
            "the underlying documents and named the offices responsible for carrying out the plan."
        )
        result = predict_news(sample)
        self.assertIn("prediction", result)
        self.assertIn("label", result)
        self.assertIn("fake_probability", result)
        self.assertIn("real_probability", result)
        self.assertIn("confidence", result)
        self.assertIn("top_features", result)
        self.assertIn(result["prediction"], ["REAL", "FAKE"])
        self.assertIn(result["label"], [0, 1])
        self.assertGreaterEqual(result["fake_probability"], 0)
        self.assertGreaterEqual(result["real_probability"], 0)
        self.assertLessEqual(result["fake_probability"] + result["real_probability"], 1.01)

    def test_short_headline_is_rejected_before_classification(self):
        with self.assertRaisesRegex(ValueError, "at least 50 words"):
            predict_news("The health department reported strong progress on its vaccination program today.")


if __name__ == "__main__":
    unittest.main()
