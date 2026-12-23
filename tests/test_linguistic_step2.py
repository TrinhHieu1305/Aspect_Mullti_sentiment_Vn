import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from linguistic_features import extract, fit_config, vector
from normalization_review import prepare, score

try:
    import torch
except ModuleNotFoundError:
    torch = None


class ReviewFeatureTests(unittest.TestCase):
    def test_cues_boundaries_and_scaler_identity(self):
        text = "KHÔNG tốt!!! ko hơiiii 😡 👩\u200d💻 ... https://không.vn"
        row = extract(text)
        self.assertEqual(len(row), 24)
        self.assertEqual(row["negation_count"], 2)
        self.assertEqual(row["negative_emoji_cue"], 1)
        self.assertEqual(row["unknown_emoji"], 1)
        self.assertGreater(row["elongated_words"], 0)
        self.assertEqual(row["url_count"], 1)
        self.assertEqual(extract("Nikon koala abc_ko")["negation_count"], 0)
        config = fit_config(["không tốt 😡", "rất đẹp!!!", "bình thường"])
        self.assertEqual(len(vector(text, config)), 24)
        self.assertTrue(all(-5 <= v <= 5 for v in vector(text, config)))
        self.assertEqual(len(fit_config(["x"], ["negation"])["names"]), 4)
        with self.assertRaises(ValueError):
            vector(text, {**config, "extractor_sha256": "wrong"})
        self.assertTrue(all(v == 0 for v in extract(None).values()))

    def test_gold_is_never_invented_and_source_cannot_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train.json"
            train.write_text(
                json.dumps(
                    [
                        {"comment": "ko sạch"},
                        {"comment": "tốt"},
                        {"comment": "tốt"},
                        {"comment": "khum đẹp"},
                    ]
                ),
                encoding="utf-8",
            )
            manifest = prepare(train, root / "review", 4)
            self.assertEqual(manifest["count"], 3)
            form = root / "review/review.csv"
            mp = root / "review/manifest.json"
            result = score(mp, form)
            self.assertEqual(result["annotated"], 0)
            self.assertIsNone(result["sentiment_preservation_rate"])
            with self.assertRaises(ValueError):
                score(mp, form, require_complete=True)
            with form.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            fields = list(rows[0])
            for row in rows:
                row.update(
                    gold_text=row["candidate"],
                    reviewer="unit-test-reviewer",
                    needs_correction="yes" if row["raw"] != row["candidate"] else "no",
                    preserves_sentiment="yes",
                )

            def write():
                with form.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)

            write()
            self.assertEqual(
                score(mp, form, require_complete=True)["sentiment_preservation_rate"], 1
            )
            rows[0]["raw"] = "modified"
            write()
            with self.assertRaises(ValueError):
                score(mp, form)


@unittest.skipIf(torch is None, "PyTorch required")
class EnhancementTests(unittest.TestCase):
    def test_shapes_gradients_roundtrip_and_feature_only_pairs(self):
        from text_only import TextOnlyDataset, TextOnlyClassifier
        from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3

        torch.set_num_threads(1)

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=16, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 16)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        class Tokenizer:
            def __call__(self, text, **kwargs):
                return dict(input_ids=[1] * 170, attention_mask=[1] * 170)

        config = fit_config(["không sạch", "ko sạch 😡!!!", "rất tốt"])
        normalizer = VietnameseNormalizerV3()
        data = TextOnlyDataset(
            [dict(comment="không sạch", text_label=[])],
            Tokenizer(),
            normalizer,
            augmenter=lambda text, **kw: text.replace("không", "ko"),
            feature_config=config,
        )
        item = data[0]
        self.assertFalse(item["token_changed"])
        self.assertTrue(item["feature_changed"])
        self.assertTrue(item["pair_mask"])
        model = TextOnlyClassifier(encoder=Encoder(), feature_config=config).eval()
        ids = item["input_ids"][None]
        mask = item["attention_mask"][None]
        cues = item["linguistic_features"][None]
        logits, h = model(ids, mask, linguistic_features=cues, return_representation=True)
        self.assertEqual(h.shape, (1, 6, 16))
        logits.square().mean().backward()
        for name in ("projection.0.weight", "gate.weight"):
            self.assertGreater(dict(model.enhancement.named_parameters())[name].grad.abs().sum(), 0)
        clone = TextOnlyClassifier(encoder=Encoder(), feature_config=config).eval()
        clone.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(clone(ids, mask, linguistic_features=cues), logits)
        with self.assertRaises(ValueError):
            model(ids, mask)

    def test_enhanced_trainer_checkpoint_and_eval_restore(self):
        from unittest.mock import patch
        import run_text_only as trainer
        from text_only import TextOnlyClassifier
        from phobert_common.preprocessing.normalization_v3 import (
            VietnameseNormalizerV3,
            clean_surface,
        )

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=16, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 16)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        class Tokenizer:
            def __call__(self, text, **kwargs):
                return dict(input_ids=[1] * 170, attention_mask=[1] * 170)

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)

        class Preprocess:
            norm = VietnameseNormalizerV3()

            def __call__(self, text):
                return self.norm(text)

            def normalize_text(self, text):
                return self.norm(text)

            def segment_surface(self, text):
                return clean_surface(text)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "dev", "test"):
                (root / f"{split}.json").write_text(
                    json.dumps(
                        [
                            dict(comment="không sạch!!!", text_label=["Room#Negative"]),
                            dict(comment="rất tốt", text_label=["Room#Positive"]),
                        ]
                    ),
                    encoding="utf-8",
                )
            args = [
                "run_text_only.py",
                "--data_dir",
                str(root),
                "--pretrained_model",
                "unused",
                "--vncorenlp_dir",
                "unused",
                "--output_dir",
                str(root / "run"),
                "--linguistic_features",
                "--consistency_learning",
                "--noise_probability",
                "1",
                "--noise_severity",
                "1",
                "--num_train_epochs",
                "1",
                "--no_cuda",
                "--do_train",
                "--do_eval",
            ]
            with (
                patch("sys.argv", args),
                patch.object(
                    trainer, "build_phobert_text", return_value=(Tokenizer(), Preprocess(), {})
                ),
                patch.object(
                    trainer,
                    "TextOnlyClassifier",
                    side_effect=lambda *a, **k: TextOnlyClassifier(encoder=Encoder(), **k),
                ),
            ):
                trainer.main()
                eval_args = [a for a in args if a not in ("--do_train", "--linguistic_features")]
                with patch("sys.argv", eval_args):
                    trainer.main()
            checkpoint = torch.load(root / "run/seed_0_text_only_model.pth", weights_only=True)
            self.assertEqual(checkpoint["text_metadata"]["format"], "phobert-text-only-v3")
            self.assertEqual(
                checkpoint["text_metadata"]["linguistic_features"]["fitted_samples"], 2
            )
            self.assertIn("enhancement.gate.weight", checkpoint["model_state_dict"])


if __name__ == "__main__":
    unittest.main()
