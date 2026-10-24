import unittest

import pandas as pd

from ml.dataset_report import build_dataset_summary


class TestDatasetReport(unittest.TestCase):
    def test_summary_reports_quality_and_label_counts(self):
        frame = pd.DataFrame({
            "id": [1, 2, 3],
            "title": ["First", "Second", "First"],
            "text": ["Article one", "Article two", "Article one"],
            "label": [0, 1, 0],
        })

        result = build_dataset_summary(frame, "train.csv")

        self.assertEqual(result["record_count"], 3)
        self.assertEqual(result["duplicate_content"], 1)
        self.assertEqual(result["label_distribution"], {"0": 2, "1": 1})
        self.assertTrue(result["valid_labels"])


if __name__ == "__main__":
    unittest.main()