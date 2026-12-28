import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


class ReportTests(unittest.TestCase):
    def test_aggregate_seed_and_drop(self):
        from TCVA_experiments import aggregate, analyze

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = []
            for seed in (0, 1):
                folder = root / str(seed)
                folder.mkdir()
                (folder / "run_config.json").write_text(
                    json.dumps(dict(seed=seed, variant="F5", text_checkpoint=f"text-{seed}.pth")),
                    encoding="utf-8",
                )
                for support, score in (("full", 0.8), ("no_visual", 0.7)):
                    path = folder / f"evaluation-{support}-none.json"
                    path.write_text(
                        json.dumps(
                            dict(
                                variant="F5",
                                label_field="text_label",
                                support=support,
                                stress="none",
                                source_sha256="test",
                                clean_source_sha256="test",
                                f_score=score,
                                seconds=1,
                                peak_memory_mb=0,
                                aspects={"Room": [0.8, 0.8, 0.8]},
                            )
                        ),
                        encoding="utf-8",
                    )
                    paths.append(path)
            aggregate(paths, root / "summary.json")
            rows = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["seeds"], [0, 1])
            self.assertAlmostEqual(
                next(r["mean_f1_drop"] for r in rows if r["support"] == "no_visual"), 0.1
            )
            with self.assertRaises(ValueError):
                aggregate(paths + paths, root / "duplicate.json")
            prediction = paths[0].with_name(paths[0].stem + "-predictions.json")
            prediction.write_text(
                json.dumps(
                    [
                        dict(
                            sample_index=0,
                            truth={"Room": 3},
                            predictions={"Room": 1},
                            text_predictions={"Room": 3},
                            gates={"Room": [0.2, 0.1]},
                        )
                    ]
                ),
                encoding="utf-8",
            )
            analyze(paths[0], root / "analysis.json")
            result = json.loads((root / "analysis.json").read_text())
            self.assertEqual(result["summary"]["Room"]["harmed"], 1)


@unittest.skipIf(torch is None, "PyTorch required")
class Content2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)

    def test_fusion_norm_mask_gradient_and_relevance(self):
        from TCVA_fusion import Content2Fusion, weak_relevance_loss

        for aspect, relevance in ((False, False), (True, False), (True, True)):
            fusion = Content2Fusion(16, aspect, relevance, dropout=0).eval()
            text = torch.randn(2, 16, requires_grad=True)
            images, roi = torch.randn(2, 2, 49, 2048), torch.randn(2, 2, 3, 2048)
            coords = torch.tensor([0.0, 0.5, 0.0, 0.5]).expand(2, 2, 3, 4)
            imask, rmask = torch.ones(2, 2, dtype=torch.bool), torch.ones(2, 2, 3, dtype=torch.bool)
            args = (text, images, roi, coords, torch.tensor([0, 1]), imask, rmask)
            output, d = fusion(*args)
            self.assertTrue((d["support_norm"] <= 0.50001 * d["text_norm"]).all())
            rel, donor = weak_relevance_loss(fusion, d)
            rel2, _ = weak_relevance_loss(fusion, d, donor)
            (output.square().mean() + rel + rel2).backward()
            self.assertTrue(torch.isfinite(text.grad).all())
            if relevance:
                self.assertGreater(fusion.relevance[0][0].weight.grad.abs().sum(), 0)
            no_visual, d = fusion(*args, support="no_visual")
            torch.testing.assert_close(no_visual, text)
            self.assertEqual(d["gates"].count_nonzero(), 0)
            fusion.modality_dropout = 1
            fusion.train()
            torch.testing.assert_close(fusion(*args)[0], text)

    def test_transfer_and_rejection(self):
        from TCVA_model import Content2Model, transfer_text_checkpoint

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=16, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 16)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        model = Content2Model(None, "F5", encoder=Encoder())
        metadata = dict(
            format="phobert-text-only-v2",
            label_field="text_label",
            config={"hidden_size": 16},
            vocab="v",
            merges="m",
            preprocessing={"v": 1},
            max_length=170,
            aspects=["a"],
        )
        state = {"encoder." + k: v for k, v in model.encoder.state_dict().items()}
        state.update({"classifier." + k: v for k, v in model.classifier.state_dict().items()})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "text.pth"
            torch.save(
                dict(
                    text_metadata=metadata,
                    model_state_dict=state,
                    epoch=1,
                    training_config={"consistency_learning": True},
                    consistency_evidence={"pair_mask": 1},
                ),
                path,
            )
            result = transfer_text_checkpoint(model, path, metadata, "text_label")
            self.assertEqual(result["epoch"], 1)
            with self.assertRaises(ValueError):
                transfer_text_checkpoint(model, path, {**metadata, "vocab": "wrong"}, "text_label")
            plain = torch.load(path, weights_only=True)
            plain["training_config"] = {"consistency_learning": False}
            plain["consistency_evidence"] = None
            torch.save(plain, path)
            with self.assertRaises(ValueError):
                transfer_text_checkpoint(model, path, metadata, "text_label")
            self.assertTrue(
                transfer_text_checkpoint(model, path, metadata, "text_label", plain_control=True)[
                    "plain_control"
                ]
            )
            clone = Content2Model(None, "F5", encoder=Encoder())
            clone.load_state_dict(model.state_dict(), strict=True)
            for a, b in zip(clone.parameters(), model.parameters()):
                torch.testing.assert_close(a, b)

    def test_training_and_evaluation_pipeline(self):
        from unittest.mock import patch
        from torch.utils.data import TensorDataset
        import run_TCVA as trainer
        from TCVA_model import Content2Model

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=16, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 16)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        class Tokenizer:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)

        def loader(*args, **kwargs):
            return torch.utils.data.DataLoader(TensorDataset(torch.zeros(2, 1)), batch_size=1)

        def features(batch, *args):
            return [
                torch.randn(1, 1, 49, 2048),
                torch.randn(1, 1, 1, 2048),
                torch.tensor([0.0, 0.5, 0.0, 0.5]).reshape(1, 1, 1, 4),
                torch.ones(1, 6, 8, dtype=torch.long),
                torch.zeros(1, 6, 8, dtype=torch.long),
                torch.ones(1, 6, 8),
                torch.ones(1, 6, 219),
                torch.zeros(1, 6, dtype=torch.long),
                torch.ones(1, 1, dtype=torch.bool),
                torch.ones(1, 1, 1, dtype=torch.bool),
            ]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "dev", "test"):
                (root / f"{split}.json").write_text(
                    json.dumps([dict(comment="x", text_label=[])]), encoding="utf-8"
                )
            torch.save({"text_metadata": {}}, root / "source.pth")
            argv = [
                "run_TCVA.py",
                "--data_dir",
                str(root),
                "--image_dir",
                "unused",
                "--pretrained_model",
                "unused",
                "--vncorenlp_dir",
                "unused",
                "--text_checkpoint",
                str(root / "source.pth"),
                "--output_dir",
                str(root / "run"),
                "--epochs",
                "1",
                "--accumulation",
                "2",
                "--no_cuda",
            ]
            with (
                patch("sys.argv", argv),
                patch.object(
                    trainer, "build_phobert_text", return_value=(Tokenizer(), lambda x: x, {})
                ),
                patch.object(trainer, "transfer_text_checkpoint", return_value={"mock": True}),
                patch.object(
                    trainer,
                    "Content2Model",
                    side_effect=lambda *a, **k: Content2Model(None, "F5", encoder=Encoder()),
                ),
                patch.object(
                    trainer,
                    "build_cnns",
                    side_effect=lambda d, **k: (torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)),
                ),
                patch.object(trainer, "make_loader", side_effect=loader),
                patch.object(trainer, "features", side_effect=features),
            ):
                trainer.main()
                self.assertTrue((root / "run/evaluation-full-none.json").exists())
                trainer.make_loader.reset_mock()
                dev_only = ["dev-only" if x == str(root / "run") else x for x in argv]
                dev_only[dev_only.index("dev-only")] = str(root / "dev-only")
                with patch("sys.argv", [*dev_only, "--skip_test"]):
                    trainer.main()
                self.assertEqual(
                    [c.args[1] for c in trainer.make_loader.call_args_list], ["train", "dev"]
                )
                self.assertFalse(list((root / "dev-only").glob("evaluation-*")))
                evaluate = ["run_TCVA.py", "--output_dir", str(root / "dev-only"), "--evaluate_only"]
                with patch("sys.argv", [*evaluate, "--no_cuda"]):
                    trainer.main()
                self.assertTrue((root / "dev-only/evaluation-full-none.json").exists())
                with patch("sys.argv", [*evaluate, "--skip_test"]), self.assertRaises(SystemExit):
                    trainer.main()
                with patch(
                    "sys.argv",
                    [
                        "run_TCVA.py",
                        "--output_dir",
                        str(root / "run"),
                        "--evaluate_only",
                        "--no_cuda",
                        "--support",
                        "no_visual",
                    ],
                ):
                    trainer.main()
            self.assertTrue((root / "run/best_model.pth").exists())
            self.assertTrue((root / "run/evaluation-no_visual-none-predictions.json").exists())


if __name__ == "__main__":
    unittest.main()
