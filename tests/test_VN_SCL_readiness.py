"""Content 1 contracts, update equivalence and C0-C4 trainer smoke."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from baseline_data import audit
from run_full_research import plan

try:
    import torch
except ModuleNotFoundError:
    torch = None


class Content1Contracts(unittest.TestCase):
    def test_content1_plan_has_no_visual_tasks(self):
        args = SimpleNamespace(
            content="content1",
            output_root="unused",
            data_dir=".",
            image_dir="missing",
            model="missing",
            vncorenlp="missing",
            seeds=[0, 1, 2],
            epochs=8,
        )
        tasks, runs = plan(args)
        self.assertEqual(sum(t["stage"] == "train" for t in tasks), 15)
        self.assertEqual(sum(t["stage"] == "evaluate" for t in tasks), 226)
        self.assertTrue(all(r["phase"] == "content1" for r in runs))
        self.assertFalse(any("--image_dir" in t["command"] for t in tasks))

    def test_invalid_comments_fail_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for bad in ({}, {"comment": []}, {"comment": {}}):
                for split in ("train", "dev", "test"):
                    (root / f"{split}.json").write_text(
                        json.dumps([{**bad, "text_label": []}]), encoding="utf-8"
                    )
                with self.assertRaisesRegex(ValueError, "comment"):
                    audit(root)

    def test_text_preflight_does_not_require_visual_assets(self):
        import research_preflight as module

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "dev", "test"):
                (root / f"{split}.json").write_text(
                    json.dumps([dict(comment="review", text_label=[])]), encoding="utf-8"
                )
            # Other requirements may be absent; only the visual requirements differ.
            with (
                patch.object(module, "validate_model_folder"),
                patch.object(module.shutil, "which", return_value=None),
                patch.dict("os.environ", {"TORCH_HOME": str(root / "absent")}),
            ):
                text = module.preflight(
                    root, root / "absent", root, root, require_cuda=False, text_only=True
                )
                full = module.preflight(root, root / "absent", root, root, require_cuda=False)
            self.assertNotIn("images", text["environment"])
            self.assertFalse(any("ResNet" in e or "roi_data" in e for e in text["errors"]))
            self.assertTrue(any("ResNet" in e for e in full["errors"]))
            self.assertTrue(any("roi_data" in e for e in full["errors"]))


@unittest.skipIf(torch is None, "PyTorch required")
class Content1Training(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)

    def test_accumulation_matches_review_mean_with_partial_batch_and_window(self):
        from training_steps import accumulation_sample_weight

        for count, microbatch, accumulation in ((5, 2, 3), (9, 2, 3), (5, 1, 3)):
            with self.subTest(count=count, microbatch=microbatch):
                x, y = torch.randn(count, 3), torch.randn(count, 2)
                full = torch.nn.Linear(3, 2)
                accumulated = torch.nn.Linear(3, 2)
                accumulated.load_state_dict(full.state_dict())
                opt1 = torch.optim.SGD(full.parameters(), lr=0.01)
                opt2 = torch.optim.SGD(accumulated.parameters(), lr=0.01)
                batches = (count + microbatch - 1) // microbatch
                for start in range(0, count, microbatch * accumulation):
                    end = start + microbatch * accumulation
                    opt1.zero_grad()
                    torch.nn.functional.mse_loss(full(x[start:end]), y[start:end]).backward()
                    opt1.step()
                opt2.zero_grad()
                for step, start in enumerate(range(0, count, microbatch)):
                    weight, update = accumulation_sample_weight(
                        step, batches, accumulation, count, microbatch
                    )
                    loss = torch.nn.functional.mse_loss(
                        accumulated(x[start : start + microbatch]), y[start : start + microbatch]
                    )
                    (loss * weight).backward()
                    if update:
                        opt2.step()
                        opt2.zero_grad()
                for a, b in zip(full.parameters(), accumulated.parameters()):
                    torch.testing.assert_close(a, b)

    def test_paired_loss_partition_invariant_with_inactive_pairs(self):
        from consistency_learning import clean_noisy_loss

        p = torch.randn(5, 6, 4, requires_grad=True)
        q = torch.randn(5, 6, 4, requires_grad=True)
        labels = torch.randint(4, (5, 6))
        mask = torch.tensor([True, False, False, True, False])
        full, _ = clean_noisy_loss(p, q, labels, mask)
        expected = torch.autograd.grad(full, (p, q))
        partitioned = sum(
            clean_noisy_loss(p[i : i + 2], q[i : i + 2], labels[i : i + 2], mask[i : i + 2])[0]
            * len(p[i : i + 2])
            / len(p)
            for i in range(0, 5, 2)
        )
        actual = torch.autograd.grad(partitioned, (p, q))
        torch.testing.assert_close(partitioned, full)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)

    def test_c0_c4_training_checkpoint_and_inference(self):
        import run_text_only as trainer
        from text_only import TextOnlyClassifier
        from linguistic_features import fit_config
        from phobert_common.preprocessing.normalization_v3 import (
            VietnameseNormalizerV3,
            clean_surface,
        )
        from research_inference import predict

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=12, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(32, 12)

            def forward(self, input_ids, attention_mask):
                h = self.embedding(input_ids)
                return SimpleNamespace(last_hidden_state=h + h.mean(1, keepdim=True))

        class Tokenizer:
            def __call__(self, text, **kw):
                return dict(
                    input_ids=([ord(c) % 31 for c in text] + [0] * 170)[:170],
                    attention_mask=[1] * 170,
                )

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)

        class Preprocess:
            def __init__(self, mode):
                self.norm = VietnameseNormalizerV3() if mode == "rules_v3" else lambda s: s

            def __call__(self, text):
                return self.norm(text)

            def normalize_text(self, text):
                return self.norm(text)

            def segment_surface(self, text):
                return clean_surface(text)

        def build(*args, **kw):
            mode = args[4] if len(args) > 4 else "off"
            return Tokenizer(), Preprocess(mode), {"preprocessing": {}, "config": {}}

        initial_states = []

        def model(*a, **kw):
            result = TextOnlyClassifier(encoder=Encoder(), **kw)
            initial_states.append({k: v.detach().clone() for k, v in result.state_dict().items()})
            return result

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train = [
                dict(comment="không sạch!!!", text_label=["Room#Negative"]),
                dict(comment="rất tốt", text_label=["Service#Positive"]),
                dict(comment="không đẹp", text_label=["Room#Negative"]),
            ]
            for split in ("train", "dev", "test"):
                rows = (
                    train if split == "train" else [dict(comment="CHƯA tốt 😡???", text_label=[])]
                )
                (root / f"{split}.json").write_text(json.dumps(rows), encoding="utf-8")
            for variant in range(5):
                with self.subTest(variant=variant):
                    output = root / f"C{variant}"
                    mode = "off" if variant == 0 else "rules_v3"
                    argv = [
                        "run_text_only.py",
                        "--data_dir",
                        str(root),
                        "--pretrained_model",
                        "unused",
                        "--vncorenlp_dir",
                        "unused",
                        "--output_dir",
                        str(output),
                        "--noise_normalization",
                        mode,
                        "--no_cuda",
                        "--do_train",
                        "--do_eval",
                        "--num_train_epochs",
                        "2",
                        "--train_batch_size",
                        "4",
                        "--gradient_accumulation_steps",
                        "2",
                    ]
                    if variant >= 2:
                        argv += ["--linguistic_features"]
                    if variant >= 3:
                        argv += [
                            "--consistency_learning",
                            "--consistency_weight",
                            str(variant - 3),
                            "--noise_probability",
                            "1",
                            "--noise_severity",
                            "1",
                        ]
                    with (
                        patch("sys.argv", argv),
                        patch.object(trainer, "build_phobert_text", side_effect=build),
                        patch.object(trainer, "TextOnlyClassifier", side_effect=model),
                    ):
                        trainer.main()
                    checkpoint = torch.load(
                        output / "seed_0_text_only_model.pth", weights_only=True
                    )
                    for key in ("encoder.embedding.weight", "classifier.weight"):
                        self.assertFalse(
                            torch.equal(
                                initial_states[-1][key], checkpoint["model_state_dict"][key]
                            )
                        )
                    dev = [
                        json.loads(line)
                        for line in (output / "dev_results.jsonl").read_text().splitlines()
                    ]
                    self.assertEqual(
                        checkpoint["epoch"], max(range(2), key=lambda i: (dev[i]["f_score"], i))
                    )
                    if variant >= 2:
                        self.assertEqual(
                            checkpoint["text_metadata"]["linguistic_features"],
                            fit_config([r["comment"] for r in train]),
                        )
                        key = "enhancement.projection.0.weight"
                        self.assertFalse(
                            torch.equal(
                                initial_states[-1][key], checkpoint["model_state_dict"][key]
                            )
                        )
                    if variant >= 3:
                        self.assertGreater(checkpoint["consistency_evidence"]["pair_mask"], 0)
                    with (
                        patch("research_inference.build_phobert_text", side_effect=build),
                        patch("research_inference.TextOnlyClassifier", side_effect=model),
                    ):
                        rows = predict(output, [dict(comment="phòng không sạch")])
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(len(rows[0]["aspects"]), 6)


if __name__ == "__main__":
    unittest.main()
