import json
from pathlib import Path
import tempfile
import unittest

from scripts.report_sweep import aggregate, validate_predictions, ASPECTS
from scripts.tcva_compare import best_dev, select_loss, MODELS, LOSSES, VERSION


class ExperimentAuditTests(unittest.TestCase):
    def test_paired_drop_and_missing_seed(self):
        values = {(0, s, "clean", "overall"): 0.9 for s in range(3)}
        for seed in range(3):
            values[0, seed, "a", "overall"] = 0.6 + seed * 0.1
            values[0, seed, "b", "overall"] = 0.8 - seed * 0.1
        row = aggregate(values, 0, "overall", ["a", "b"])
        self.assertAlmostEqual(row["drop_mean"], 0.2)
        self.assertAlmostEqual(row["f1_std"], 0)
        del values[0, 2, "b", "overall"]
        self.assertIsNone(aggregate(values, 0, "overall", ["a", "b"])["f1_mean"])

    def test_fixed_four_and_prediction_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pred.jsonl"
            labels = dict.fromkeys(ASPECTS, 0)
            path.write_text(json.dumps(dict(sample_index=0, truth=labels, predictions=labels)))
            m = [[0] * 4 for _ in range(4)]
            m[0][0] = 1
            record = dict(
                aspects=dict.fromkeys(ASPECTS, [0, 0, 0.25]),
                f_score=0.25,
                class_details=dict.fromkeys(ASPECTS, dict(confusion_matrix=m)),
            )
            validate_predictions(path, record, 1)
            m[0][0] = 0
            with self.assertRaises(ValueError):
                validate_predictions(path, record, 1)

    def test_common_loss_uses_all_seeds_and_models(self):
        scores = {(m, l, s): dict(f_score=0.5) for m in MODELS for l in LOSSES for s in range(3)}
        self.assertEqual(select_loss(scores), "ce")
        scores[MODELS[1], "focal", 2]["f_score"] = 0.9
        self.assertEqual(select_loss(scores), "focal")
        del scores[MODELS[0], "ce", 0]
        with self.assertRaises(KeyError):
            select_loss(scores)

    def test_dev_tie_follows_trainer_and_rejects_incomplete(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "dev_results.jsonl").write_text(
                "\n".join(
                    json.dumps(dict(split="dev", metric_protocol=VERSION, epoch=i, f_score=0.8))
                    for i in range(2)
                )
            )
            self.assertEqual(best_dev(run, 2)["epoch"], 1)
            with self.assertRaises(ValueError):
                best_dev(run, 8)
