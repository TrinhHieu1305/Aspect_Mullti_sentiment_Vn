import json
from pathlib import Path
import tempfile
import unittest
from baseline_data import labels_for, audit
from check_baseline_artifacts import inspect


class BaselineDataTests(unittest.TestCase):
    def test_text_labels_do_not_leak_multimodal_target(self):
        row = dict(text_label=[], text_img_label=["Room#Positive"])
        self.assertEqual(labels_for(row), [0] * 6)
        self.assertEqual(labels_for(row, "text_img_label")[2], 3)
        for bad in (None, ["Room#Wrong"], ["Room#Positive", "Room#Negative"]):
            with self.assertRaises(ValueError):
                labels_for(dict(text_label=bad))
        with self.assertRaises(KeyError):
            labels_for({})

    def test_split_audit_and_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "dev", "test"):
                (root / (split + ".json")).write_text(
                    json.dumps([dict(comment="review", text_label=["Food#Negative"])]),
                    encoding="utf-8",
                )
            report = audit(root)
            self.assertEqual(report["splits"]["train"]["class_counts"]["Food"], {1: 1})
            self.assertEqual(inspect(root)["status"], "incomplete_evidence")


if __name__ == "__main__":
    unittest.main()
