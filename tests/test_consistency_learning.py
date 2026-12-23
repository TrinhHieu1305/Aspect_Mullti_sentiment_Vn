import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "Requires PyTorch")
class ConsistencyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_js_symmetry_gradients_and_noop(self):
        from consistency_learning import clean_noisy_loss

        p = torch.randn(2, 6, 4, requires_grad=True)
        q = torch.randn(2, 6, 4, requires_grad=True)
        labels = torch.zeros(2, 6, dtype=torch.long)
        active = torch.tensor([True, False])
        loss, terms = clean_noisy_loss(p, q, labels, active)
        _, swapped = clean_noisy_loss(q, p, labels, active)
        torch.testing.assert_close(terms["consistency"], swapped["consistency"])
        self.assertGreater(terms["consistency"], 0)
        loss.backward()
        self.assertGreater(p.grad.abs().sum(), 0)
        self.assertGreater(q.grad[0].abs().sum(), 0)
        self.assertEqual(q.grad[1].count_nonzero(), 0)
        # Verify JS itself has gradients, independently of supervised CE.
        p2 = p.detach().clone().requires_grad_()
        q2 = q.detach().clone().requires_grad_()
        _, js_terms = clean_noisy_loss(p2, q2, labels, active)
        js_terms["consistency"].backward()
        self.assertGreater(p2.grad[0].abs().sum(), 0)
        self.assertGreater(q2.grad[0].abs().sum(), 0)
        _, same = clean_noisy_loss(p, p, labels, torch.ones(2, dtype=torch.bool))
        torch.testing.assert_close(same["consistency"], torch.tensor(0.0), atol=1e-6, rtol=0)
        clean_only, disabled = clean_noisy_loss(p, q, labels, torch.zeros(2, dtype=torch.bool))
        torch.testing.assert_close(
            clean_only, torch.nn.functional.cross_entropy(p.flatten(0, 1), labels.flatten()) * 6
        )
        self.assertEqual(disabled["consistency"], 0)
        with self.assertRaises(ValueError):
            clean_noisy_loss(p, q, labels, active, temperature=0)

    def test_extreme_logits_finite(self):
        from consistency_learning import clean_noisy_loss

        p = torch.tensor([[[10000.0, -10000.0, 0.0, 0.0]]], requires_grad=True)
        q = (-p.detach()).requires_grad_()
        loss, _ = clean_noisy_loss(
            p, q, torch.zeros(1, 1, dtype=torch.long), torch.tensor([True]), temperature=2
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_empty_pair_epoch_guard(self):
        from consistency_learning import validate_pair_counts

        self.assertIsNotNone(validate_pair_counts({"pair_mask": 0}, 10))
        self.assertIsNotNone(validate_pair_counts({"pair_mask": 1}, 10, 0.2))
        self.assertIsNone(validate_pair_counts({"pair_mask": 2}, 10, 0.2))

    def test_dataset_pairs_before_preprocessing(self):
        from text_only import TextOnlyDataset

        class Tokenizer:
            def __call__(self, text, **kwargs):
                return dict(
                    input_ids=([ord(c) % 31 for c in text] + [0] * 170)[:170],
                    attention_mask=[1] * 170,
                )

        calls = []

        def augmenter(text, sample_id, epoch):
            calls.append((sample_id, epoch))
            return text + str(epoch)

        data = TextOnlyDataset(
            [dict(comment="review", text_label=["Room#Positive"])],
            Tokenizer(),
            lambda text: text,
            augmenter=augmenter,
        )
        data.set_epoch(2)
        item = data[0]
        self.assertEqual(calls, [(0, 2)])
        self.assertEqual(item["noisy_input_ids"].shape, (6, 170))
        self.assertTrue(item["pair_mask"])
        # A normalizer can erase a corruption: consistency must then be disabled.
        erased = TextOnlyDataset(
            [dict(comment="review", text_label=[])],
            Tokenizer(),
            lambda text: text.rstrip("0123456789"),
            augmenter=augmenter,
        )[0]
        self.assertTrue(erased["raw_changed"])
        self.assertFalse(erased["processed_changed"])
        self.assertFalse(erased["pair_mask"])

    def test_trainer_train_dev_test_checkpoint(self):
        from unittest.mock import patch
        import run_text_only as trainer
        from text_only import TextOnlyClassifier

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=8, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(32, 8)

            def forward(self, input_ids, attention_mask):
                embedded = self.embedding(input_ids)
                # Contextualize token zero so different review text affects logits.
                return SimpleNamespace(last_hidden_state=embedded + embedded.mean(1, keepdim=True))

        class Tokenizer:
            def __call__(self, text, **kwargs):
                return dict(
                    input_ids=([ord(c) % 31 for c in text] + [0] * 170)[:170],
                    attention_mask=[1] * 170,
                )

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)

        class Preprocessor:
            from phobert_common.preprocessing.normalization_v3 import (
                VietnameseNormalizerV3,
                clean_surface,
            )

            normalizer = VietnameseNormalizerV3()

            def __call__(self, text):
                return self.normalizer(text)

            def normalize_text(self, text):
                return self.normalizer(text)

            def segment_surface(self, text):
                from phobert_common.preprocessing.normalization_v3 import clean_surface

                return clean_surface(text)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            for split in ("train", "dev", "test"):
                (data / f"{split}.json").write_text(
                    json.dumps(
                        [
                            dict(comment="khách sạn không đẹp", text_label=["Room#Negative"]),
                            dict(comment="nhân viên tốt", text_label=["Service#Positive"]),
                            dict(comment="review", text_label=[]),
                        ]
                    ),
                    encoding="utf-8",
                )
            args = [
                "run_text_only.py",
                "--data_dir",
                str(data),
                "--pretrained_model",
                "unused",
                "--vncorenlp_dir",
                "unused",
                "--output_dir",
                str(root / "run"),
                "--no_cuda",
                "--do_train",
                "--do_eval",
                "--num_train_epochs",
                "2",
                "--train_batch_size",
                "2",
                "--gradient_accumulation_steps",
                "2",
                "--consistency_learning",
                "--noise_probability",
                "1",
                "--noise_severity",
                "1",
                "--noise_kinds",
                "teencode",
            ]
            with (
                patch("sys.argv", args),
                patch.object(
                    trainer, "build_phobert_text", return_value=(Tokenizer(), Preprocessor(), {})
                ),
                patch.object(
                    trainer,
                    "TextOnlyClassifier",
                    side_effect=lambda *args: TextOnlyClassifier(encoder=Encoder()),
                ),
            ):
                trainer.main()
                # Evaluate-only uses the saved tokenizer/metadata without needing train flags.
                eval_args = [a for a in args if a != "--do_train"]
                with patch("sys.argv", eval_args):
                    trainer.main()
                with patch(
                    "sys.argv",
                    args + ["--output_dir", str(root / "empty"), "--noise_probability", "0"],
                ):
                    with self.assertRaisesRegex(RuntimeError, "No effective"):
                        trainer.main()
                self.assertFalse((root / "empty/seed_0_text_only_model.pth").exists())
            dev = [
                json.loads(line)
                for line in (root / "run/dev_results.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(dev), 2)
            self.assertIn("training_objective", dev[0])
            self.assertGreater(dev[0]["noise_pair_counts"]["pair_mask"], 0)
            self.assertTrue((root / "run/test_predictions.jsonl").exists())
            checkpoint = torch.load(root / "run/seed_0_text_only_model.pth", weights_only=True)
            self.assertTrue(checkpoint["training_config"]["consistency_learning"])
            self.assertIn("data_fingerprints", checkpoint)
            self.assertGreater(checkpoint["consistency_evidence"]["pair_mask"], 0)
            self.assertEqual(
                checkpoint["training_objective"]["pair_strategy"], "normalized_surface"
            )


if __name__ == "__main__":
    unittest.main()
