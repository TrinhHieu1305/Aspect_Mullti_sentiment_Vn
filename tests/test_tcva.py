import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from TCVA_components import AspectAttention
from TCVA_model import Content2Model
from prepare_TCVA_data import prepare


class TCVATests(unittest.TestCase):
    def test_server_inputs_fail_before_output_creation(self):
        from run_two_contents import validate_input_paths

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(
                content1_root=root / "content1", processed_data_dir=root / "processed"
            )
            with self.assertRaisesRegex(FileNotFoundError, "content1_root"):
                validate_input_paths(args)
            suite = root / "content1/robustness_suite"
            suite.mkdir(parents=True)
            (suite / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(FileNotFoundError, "prepare_TCVA_data.py"):
                validate_input_paths(args)
            (root / "processed").mkdir()
            for name in ("manifest.json", "train.json", "dev.json", "test.json"):
                (root / "processed" / name).write_text("{}")
            validate_input_paths(args)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_combined_summary_does_not_invent_missing_content2(self):
        from run_two_contents import summarize_both
        from research_protocol import VERSION

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "source/content1/C4_enhanced/seed-0"
            run.mkdir(parents=True)
            (run / "run_config.json").write_text(
                json.dumps({"seed": 0, "label_field": "text_label"})
            )
            (run / "test_results.json").write_text(
                json.dumps(
                    dict(
                        metric_protocol=VERSION,
                        source_sha256="test",
                        clean_source_sha256="test",
                        f_score=0.5,
                        aspects={"Room": [0.5, 0.5, 0.5]},
                    )
                )
            )
            result = summarize_both(root / "source", root / "target", [0, 1, 2])
            self.assertEqual(result["content2_status"], "no_experimental_results")
            self.assertEqual(len(result["conditions"]), 1)
            self.assertEqual(result["conditions"][0]["missing_seeds"], [1, 2])

    def test_attention_initial_identity_mask_and_learning(self):
        layer = AspectAttention(16)
        text = torch.randn(2, 16)
        tokens = torch.randn(2, 5, 16)
        mask = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
        ids = torch.tensor([0, 5])
        torch.testing.assert_close(layer(text, tokens, mask, ids), text, rtol=0, atol=0)
        layer.scale.data.fill_(0.2)
        expected = layer(text, tokens, mask, ids)
        changed = tokens.clone()
        changed[:, 2:] = 999
        torch.testing.assert_close(layer(text, changed, mask, ids), expected)
        torch.testing.assert_close(expected[1], text[1])
        expected.square().mean().backward()
        self.assertGreater(layer.query.weight.grad.abs().sum(), 0)
        self.assertTrue(torch.isfinite(layer.scale.grad))

    def test_processed_export_loader_and_tampering(self):
        from run_TCVA import make_loader
        from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor

        class Segmenter:
            def word_segment(self, text):
                return [text]

        class Tokenizer:
            def __call__(self, text, **kw):
                return dict(
                    input_ids=[1] * 170,
                    attention_mask=[1] * 170,
                    token_type_ids=[0] * 170,
                )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = [
                dict(
                    comment="Phòng ko sạch 😡",
                    list_img=[],
                    text_label=["Room#Negative"],
                )
            ]
            for split in ("train", "dev", "test"):
                (root / f"{split}.json").write_text(json.dumps(original), encoding="utf-8")
            prepare(root, root / "processed")
            exported = json.loads((root / "processed/train.json").read_text(encoding="utf-8"))
            self.assertEqual(exported[0]["comment"], original[0]["comment"])
            self.assertIn("không", exported[0]["normalized_comment"])
            pp = VietnamesePreprocessor(
                root / "assets",
                root / "cache",
                Segmenter(),
                noise_normalization="rules_v3",
            )
            cfg = SimpleNamespace(
                data_dir=root,
                processed_data_dir=root / "processed",
                image_dir=root,
                label_field="text_label",
                num_imgs=1,
                num_rois=1,
                microbatch=1,
                eval_batch_size=1,
            )
            batch = next(iter(make_loader(cfg, "train", Tokenizer(), pp)))
            self.assertEqual(batch[3].shape, (1, 6, 170))
            (root / "processed/train.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity"):
                make_loader(cfg, "train", Tokenizer(), pp)
            with self.assertRaises(FileExistsError):
                prepare(root, root / "processed")

    def test_independent_roi_without_image(self):
        from TCVA_data import Content2Dataset
        from PIL import Image

        class Tokenizer:
            def __call__(self, text, **kw):
                return dict(
                    input_ids=[1] * 170,
                    attention_mask=[1] * 170,
                    token_type_ids=[0] * 170,
                )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (24, 24), (30, 40, 50)).save(root / "crop.png")
            record = dict(
                comment="phòng đẹp",
                text_label=[],
                list_img=[],
                roi_files=[dict(file="crop.png", box=[0.0, 1.0, 0.0, 1.0])],
            )
            data = Content2Dataset(
                [record], Tokenizer(), lambda t: t, root, root / "unused.csv", 1, 1
            )
            batch = data[0]
            self.assertEqual(batch[0].count_nonzero(), 0)
            self.assertGreater(batch[1].abs().sum(), 0)
            torch.testing.assert_close(batch[2][0, 0], batch[2].new_tensor([0.0, 1.0, 0.0, 1.0]))
            record["roi_files"][0]["box"] = [1.0, 0.0, 0.0, 1.0]
            with self.assertRaises(ValueError):
                data[0]

    def test_shuffled_visuals_move_independent_roi_with_image(self):
        from run_TCVA import make_loader

        records = [
            dict(
                comment="first",
                text_label=[],
                list_img=["a.png"],
                roi_files=[{"file": "a_roi.png"}],
            ),
            dict(comment="second", text_label=[], list_img=["b.png"]),
        ]
        cfg = SimpleNamespace(
            data_dir=".",
            image_dir=".",
            label_field="text_label",
            num_imgs=1,
            num_rois=1,
            microbatch=1,
            eval_batch_size=1,
        )
        with (
            patch("run_TCVA.read_split", return_value=records),
            patch("run_TCVA.Content2Dataset", return_value=[]) as dataset,
        ):
            make_loader(cfg, "test", None, None, stress="shuffled")
        shuffled = dataset.call_args.args[0]
        self.assertEqual(shuffled[0]["comment"], "first")
        self.assertEqual(shuffled[0]["list_img"], ["b.png"])
        self.assertEqual(shuffled[0]["roi_files"], [])
        self.assertEqual(shuffled[1]["roi_files"], [{"file": "a_roi.png"}])

    def test_new_trainer_roundtrip(self):
        # Reuse the existing real optimizer test, adding the new model flags.
        import run_TCVA as trainer
        from test_TCVA_core import Content2Tests
        import sys

        original_main = trainer.main
        # The parent test injects a tiny encoder. Wrap that injection to enable attention.
        real_init = Content2Model.__init__

        def init(model, *a, **kw):
            kw["aspect_attention"] = True
            real_init(model, *a, **kw)

        def run():
            with patch.object(sys, "argv", [*sys.argv, "--aspect_attention"]):
                return original_main()

        with patch.object(Content2Model, "__init__", init), patch.object(trainer, "main", run):
            Content2Tests(
                "test_training_and_evaluation_pipeline"
            ).test_training_and_evaluation_pipeline()

    def test_matrix_uses_same_seed_sources_and_single_change_profiles(self):
        from run_two_contents import plan

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in (0, 1):
                checkpoint = (
                    root
                    / "content1/C4_enhanced"
                    / f"seed-{seed}"
                    / f"seed_{seed}_text_only_model.pth"
                )
                checkpoint.parent.mkdir(parents=True)
                checkpoint.write_bytes(b"plan-only")
            suite = root / "robustness_suite"
            suite.mkdir()
            from phobert_common.config import file_hash

            (root / "test.json").write_text("[]")
            (suite / "manifest.json").write_text(
                json.dumps({"cases": [], "source_sha256": file_hash(root / "test.json")})
            )
            cfg = SimpleNamespace(
                content1_root=root,
                output_root=root / "new",
                data_dir=root,
                image_dir=root,
                model="unused",
                vncorenlp="unused",
                processed_data_dir=None,
                seeds=[0, 1],
                epochs=8,
                models=["TCVA_full"],
                config=Path(__file__).resolve().parents[1] / "configs/content2_tcva.json",
            )
            tasks = plan(cfg)
            self.assertEqual(len(tasks), 12)
            train = [t for t in tasks if t["stage"] == "train"]
            self.assertEqual(len(train), 2)
            for seed, task in enumerate(train):
                self.assertIn("--aspect_attention", task["command"])
                source = task["command"][task["command"].index("--text_checkpoint") + 1]
                self.assertIn(f"seed-{seed}", source)

            cfg.losses = ["ce", "weighted_ce", "focal"]
            cfg.focal_gamma = 0.5
            cfg.cross_label_transfer = True
            cfg.label_field = "text_img_label"
            tasks = plan(cfg)
            self.assertEqual(len({t["id"] for t in tasks}), 36)
            runs = set()
            for task in tasks:
                if task["stage"] != "train":
                    continue
                command = task["command"]
                loss = command[command.index("--sentiment_loss") + 1]
                run = Path(command[command.index("--output_dir") + 1])
                runs.add(run)
                self.assertEqual(run.parent.name, "TCVA_full_" + loss)
                self.assertIn("--cross_label_transfer", command)
                self.assertEqual(command[command.index("--label_field") + 1], "text_img_label")
                self.assertEqual(command[command.index("--focal_gamma") + 1], "0.5")
            self.assertEqual(len(runs), 6)
            cfg.losses = ["ce", "ce"]
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                plan(cfg)

    def test_transfer_rejects_incompatible_metric(self):
        from TCVA_model import transfer_text_checkpoint
        from research_protocol import VERSION

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.pth"
            torch.save({"metric_protocol": "legacy-observed"}, path)
            with self.assertRaisesRegex(ValueError, "protocol"):
                transfer_text_checkpoint(None, path, {}, "text_label", expected_protocol=VERSION)
            torch.save(
                {"metric_protocol": VERSION, "data_fingerprints": {"train": "wrong"}},
                path,
            )
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                transfer_text_checkpoint(
                    None,
                    path,
                    {},
                    "text_label",
                    expected_protocol=VERSION,
                    expected_data_fingerprints={
                        "train": "correct",
                        "dev": "dev",
                        "test": "test",
                    },
                )

    def test_inference_restores_new_attention_contract(self):
        import copy
        from baseline_data import ASPECTS
        from linguistic_features import fit_config
        from research_inference import load_run

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=16, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 16)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        fc = fit_config(["không sạch", "rất tốt"])
        model = Content2Model(
            None, "F5", encoder=Encoder(), feature_config=fc, aspect_attention=True
        ).eval()
        model.aspect_attention.scale.data.fill_(0.3)
        meta = dict(
            aspects=ASPECTS,
            config={},
            vocab="v",
            merges="m",
            max_length=170,
            preprocessing={},
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = dict(
                seed=0,
                variant="F5",
                label_field="text_label",
                pretrained_model="unused",
                vncorenlp_dir="unused",
                text_cache_dir="unused",
                noise_normalization="rules_v3",
                visual_dropout=0.2,
                num_imgs=1,
                num_rois=1,
                aspect_attention=True,
            )
            (root / "run_config.json").write_text(json.dumps(cfg))
            contract = dict(
                version="content2-v3",
                preprocessing=meta,
                variant="F5",
                label_field="text_label",
                linguistic_features=fc,
                aspect_attention=True,
            )
            torch.save(
                dict(contract=contract, model_state_dict=model.state_dict()),
                root / "best_model.pth",
            )
            with (
                patch(
                    "research_inference.build_phobert_text",
                    return_value=(None, None, copy.deepcopy(meta)),
                ),
                patch(
                    "TCVA_model.Content2Model",
                    side_effect=lambda *a, **kw: Content2Model(None, encoder=Encoder(), **kw),
                ),
            ):
                _, restored, _, _, _, _ = load_run(root, torch.device("cpu"))
            self.assertTrue(hasattr(restored, "aspect_attention"))
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key])


if __name__ == "__main__":
    unittest.main()
