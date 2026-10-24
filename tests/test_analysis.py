import unittest
from unittest.mock import patch

import nltk
from ml.analysis import analyze_text, summarize_article


class TestTextAnalysis(unittest.TestCase):
    @patch("ml.analysis.preprocess_text", return_value="national weather service announced useful update new delhi today effective plan support community growth public safety")
    @patch("ml.analysis.nltk.pos_tag", return_value=[])
    @patch("ml.analysis.nltk.ne_chunk")
    @patch("ml.analysis.SentimentIntensityAnalyzer")
    def test_analyze_text_returns_measured_stats_sentiment_keywords_and_entities(
        self, sentiment_mock, chunk_mock, _tag_mock, _preprocess_mock
    ):
        article = (
            "The National Weather Service announced a useful update in New Delhi today. "
            "The effective plan supports community growth and public safety.\n\n"
            "A separate paragraph reports details."
        )
        organization = nltk.Tree("ORGANIZATION", [("National", "NNP"), ("Weather", "NNP"), ("Service", "NNP")])
        location = nltk.Tree("GPE", [("New", "NNP"), ("Delhi", "NNP")])
        chunk_mock.return_value = nltk.Tree("S", [organization, ("in", "IN"), location])
        analyzer = sentiment_mock.return_value
        analyzer.polarity_scores.side_effect = [{"compound": 0.6}, {"compound": 0.0}, {"compound": -0.6}]

        result = analyze_text(article)

        self.assertEqual(result["language_code"], "en")
        self.assertTrue(result["supported_for_prediction"])
        self.assertEqual(result["sentence_count"], 3)
        self.assertEqual(result["paragraph_count"], 2)
        self.assertEqual(result["character_count"], len(article))
        self.assertGreater(result["average_sentence_length"], 0)
        self.assertEqual(result["sentiment_percentages"], {"positive": 33.3, "neutral": 33.3, "negative": 33.3})
        self.assertEqual(result["sentiment"], "Neutral")
        self.assertIn("update", [item["word"] for item in result["keywords"]])
        self.assertEqual(result["entities"]["organizations"], ["National Weather Service"])
        self.assertEqual(result["entities"]["locations"], ["New Delhi"])

    def test_summarize_article_returns_selected_sentences_in_source_order(self):
        article = (
            "A short opening report described weather observations. "
            "Officials announced a major public safety response after the storm. "
            "The response includes shelters, medical support, and transport updates. "
            "Further updates will be published tomorrow."
        )

        result = summarize_article(article, max_sentences=2)

        self.assertEqual(result["sentences"], 2)
        source_sentences = [sentence.strip().rstrip(".") for sentence in article.split(". ")]
        selected_sentences = [sentence.strip().rstrip(".") for sentence in result["summary"].split(". ")]
        selected_positions = [source_sentences.index(sentence) for sentence in selected_sentences]
        self.assertEqual(selected_positions, sorted(selected_positions))

    def test_empty_article_has_empty_summary(self):
        self.assertEqual(summarize_article("")["summary"], "")


if __name__ == "__main__":
    unittest.main()