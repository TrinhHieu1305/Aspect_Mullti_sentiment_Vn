"""Noise subset scoring follows the trainer's requested metric protocol."""

import unittest

from noise_reporting import noise_metrics
from research_reporting import metric_record


class NoiseMetricTests(unittest.TestCase):
    def test_fixed_labels_include_absent_classes_and_match_primary_metric(self):
        truth = {"Room": [[3, 3]], "Food": [[0, 0]]}
        prediction = {"Room": [[3, 3]], "Food": [[0, 0]]}
        result = noise_metrics([True, True], truth, prediction, "off", fixed_labels=True)
        self.assertEqual(result["macro_f1"], 0.25)
        self.assertEqual(result["macro_f1"], metric_record(truth, prediction)["f_score"])
        self.assertEqual(noise_metrics([True, True], truth, prediction)["macro_f1"], 1.0)

    def test_only_selected_records_are_scored(self):
        truth = {"Room": [[1, 3], [2]]}
        prediction = {"Room": [[1, 0], [0]]}
        result = noise_metrics([True, False, False], truth, prediction, fixed_labels=True)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["aspects"]["Room"], [0.25, 0.25, 0.25])

    def test_empty_subset(self):
        result = noise_metrics([False], {"Room": [[1]]}, {"Room": [[1]]}, fixed_labels=True)
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["aspects"], {})
        self.assertIsNone(result["macro_f1"])

    def test_misaligned_records_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "align"):
            noise_metrics([True], {"Room": [[1, 2]]}, {"Room": [[1, 2]]}, fixed_labels=True)


if __name__ == "__main__":
    unittest.main()
