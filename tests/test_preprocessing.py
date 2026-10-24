import unittest

from ml.preprocess import preprocess_text


class TestPreprocessing(unittest.TestCase):
    def test_preprocess_text_basic(self):
        text = "<b>Breaking:</b>  Trump wins the election!!! Visit https://example.com"
        result = preprocess_text(text)
        self.assertIn("break", result.lower())
        self.assertIn("trump", result.lower())
        self.assertIn("win", result.lower())
        self.assertIn("election", result.lower())
        self.assertNotIn("https", result.lower())
        self.assertNotIn("<", result)
        self.assertNotIn("!", result)


if __name__ == "__main__":
    unittest.main()
