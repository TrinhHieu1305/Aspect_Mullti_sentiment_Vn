import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from baseline_data import ASPECTS
from TCVA_losses import loss_policy, sentiment_loss
from TCVA_model import Content2Model, transfer_text_checkpoint


class TargetLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(1)
        self.train = dict(class_counts={a: {"0": 8, "1": 2, "2": 0, "3": 2} for a in ASPECTS})

    def test_loss_math_gradient_and_partition_invariance(self):
        x = torch.tensor(
            [[1000.0, -1000.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [-1.0, 2.0, 0.0, 1.0]],
            requires_grad=True,
        )
        y = torch.tensor([1, 0, 3])
        torch.testing.assert_close(
            sentiment_loss(x, y, 0, loss_policy(self.train)), F.cross_entropy(x, y)
        )
        torch.testing.assert_close(
            sentiment_loss(x, y, 0, loss_policy(self.train, "focal", 0)),
            F.cross_entropy(x, y),
        )
        for kind in ("ce", "weighted_ce", "focal"):
            policy = loss_policy(self.train, kind)
            full = sentiment_loss(x, y, 0, policy)
            split = (
                2 * sentiment_loss(x[:2], y[:2], 0, policy)
                + sentiment_loss(x[2:], y[2:], 0, policy)
            ) / 3
            torch.testing.assert_close(full, split)
            grad = torch.autograd.grad(full, x, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum(), 0)
        weights = loss_policy(self.train, "weighted_ce")["class_weights"][0]
        self.assertEqual(weights[2], 0)
        self.assertGreater(weights[1], weights[0])
        self.assertAlmostEqual(sum(n * w for n, w in zip([8, 2, 0, 2], weights)) / 12, 1.0)
        for gamma in (-1, float("nan")):
            with self.assertRaises(ValueError):
                loss_policy(self.train, "focal", gamma)

    def test_fractional_focal_gamma_has_finite_gradient_at_perfect_prediction(self):
        logits = torch.tensor([[1000.0, -1000.0, 0.0, 0.0]], requires_grad=True)
        loss = sentiment_loss(logits, torch.tensor([0]), 0, loss_policy(self.train, "focal", 0.5))
        self.assertEqual(loss.item(), 0)
        torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.zeros_like(logits))

    def test_cross_target_keeps_encoder_but_not_source_head(self):
        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=16, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 16)

        source = Content2Model(None, encoder=Encoder())
        target = Content2Model(None, encoder=Encoder())
        metadata = dict(format="phobert-text-only-v3", label_field="text_label")
        state = {"encoder." + k: v for k, v in source.encoder.state_dict().items()}
        state.update({"classifier." + k: v for k, v in source.classifier.state_dict().items()})
        before = target.classifier.weight.detach().clone()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.pth"
            torch.save(
                dict(
                    text_metadata=metadata,
                    model_state_dict=state,
                    epoch=1,
                    training_config={"consistency_learning": True},
                    consistency_evidence={"pair_mask": 2},
                ),
                path,
            )
            with self.assertRaises(ValueError):
                transfer_text_checkpoint(target, path, metadata, "text_img_label")
            result = transfer_text_checkpoint(
                target, path, metadata, "text_img_label", cross_label_transfer=True
            )
            torch.testing.assert_close(
                target.encoder.embedding.weight, source.encoder.embedding.weight
            )
            torch.testing.assert_close(target.classifier.weight, before, rtol=0, atol=0)
            self.assertEqual(result["classifier_transfer"], "fresh_target_head")
            self.assertEqual(result["source_label_field"], "text_label")
            self.assertEqual(result["target_label_field"], "text_img_label")
            with self.assertRaises(ValueError):
                transfer_text_checkpoint(
                    target, path, metadata, "text_label", cross_label_transfer=True
                )

    def test_all_training_losses_save_restore_target_contract(self):
        # Real optimizer/checkpoint path with the existing tiny synthetic trainer fixture.
        import sys
        from unittest.mock import patch
        import run_TCVA as trainer
        from test_TCVA_core import Content2Tests

        main, audit = trainer.main, trainer.audit
        for kind in ("ce", "weighted_ce", "focal"):

            def synthetic_audit(directory, field):
                result = audit(directory, "text_label")
                result["label_field"] = field
                return result

            def invoke():
                arguments = list(sys.argv)
                training = "--evaluate_only" not in arguments
                if training:
                    arguments += [
                        "--label_field",
                        "text_img_label",
                        "--cross_label_transfer",
                        "--sentiment_loss",
                        kind,
                    ]
                with patch.object(sys, "argv", arguments):
                    main()
                root = Path(arguments[arguments.index("--output_dir") + 1])
                contract = json.loads((root / "text_metadata.json").read_text())
                self.assertEqual(contract["label_field"], "text_img_label")
                self.assertEqual(contract["sentiment_objective"]["kind"], kind)

            with (
                patch.object(trainer, "main", side_effect=invoke),
                patch.object(trainer, "audit", side_effect=synthetic_audit),
            ):
                Content2Tests(
                    "test_training_and_evaluation_pipeline"
                ).test_training_and_evaluation_pipeline()
