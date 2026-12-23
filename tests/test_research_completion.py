import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from research_protocol import VERSION
from run_full_research import plan, execute_tasks
from summarize_research import summarize

try:
    import torch
except ModuleNotFoundError:
    torch = None


class OrchestrationTests(unittest.TestCase):
    def test_plan_and_execution_stop_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(
                output_root=temp,
                data_dir=".",
                image_dir="image/image",
                model="phobert-base-v2",
                vncorenlp="VnCoreNLP-master",
                seeds=[0, 1, 2],
                epochs=8,
            )
            tasks, runs = plan(args)
            self.assertEqual(sum(t["stage"] == "train" for t in tasks), 42)
            self.assertEqual(sum(t["stage"] == "evaluate" for t in tasks), 739)
            self.assertEqual(len({t["id"] for t in tasks}), len(tasks))
            status = dict(output_root=temp)
            calls = []

            def runner(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(returncode=7)

            self.assertFalse(execute_tasks(tasks[:2], status, lambda: None, runner=runner))
            self.assertEqual(len(calls), 1)
            self.assertEqual(status["status"], "failed")

    def test_real_artifact_summary_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = summarize(root, root / "empty.json")
            self.assertEqual(result["status"], "no_experimental_results")
            for seed in (0, 1):
                run = root / "content1" / "C4_enhanced" / f"seed-{seed}"
                run.mkdir(parents=True)
                (run / "run_config.json").write_text(
                    json.dumps(
                        dict(seed=seed, label_field="text_label", consistency_learning=True)
                    ),
                    encoding="utf-8",
                )
                report = dict(
                    metric_protocol=VERSION,
                    source_sha256="test",
                    clean_source_sha256="test",
                    f_score=0.7 + seed * 0.02,
                    aspects={"Room": [0.7, 0.7, 0.7]},
                )
                (run / "test_results.json").write_text(json.dumps(report), encoding="utf-8")
            result = summarize(root, root / "summary.json")
            self.assertEqual(result["conditions"][0]["missing_seeds"], [2])
            self.assertAlmostEqual(result["conditions"][0]["mean_f1"], 0.71)


@unittest.skipIf(torch is None, "PyTorch required")
class CompletionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)

    def encoder(self):
        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=16, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 16)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        return Encoder()

    def test_fixed_four_protocol_not_inflated_by_none(self):
        import numpy as np
        from research_reporting import metric_record

        record = metric_record({"Room": [np.array([0, 0])]}, {"Room": [np.array([0, 0])]})
        self.assertEqual(record["f_score"], 0.25)
        self.assertEqual(record["observed_macro_f1"], 1.0)
        self.assertEqual(record["class_details"]["Room"]["support"], [2, 0, 0, 0])

    def test_v3_transfer_preserves_hstar_predictions(self):
        for variant in ("F2", "F3", "F4", "F5"):
            with self.subTest(variant=variant):
                self._assert_v3_transfer(variant)

    def _assert_v3_transfer(self, variant):
        from text_only import TextOnlyClassifier
        from TCVA_model import Content2Model, transfer_text_checkpoint
        from linguistic_features import fit_config, vector

        fc = fit_config(["không tốt 😡", "rất tốt!!!"])
        source = TextOnlyClassifier(encoder=self.encoder(), feature_config=fc).eval()
        target = Content2Model(None, variant, encoder=self.encoder(), feature_config=fc).eval()
        metadata = dict(
            format="phobert-text-only-v3",
            label_field="text_label",
            config={"hidden_size": 16},
            vocab="v",
            merges="m",
            preprocessing={},
            max_length=170,
            aspects=["a"],
            linguistic_features=fc,
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "text.pth"
            torch.save(
                dict(
                    text_metadata=metadata,
                    model_state_dict=source.state_dict(),
                    training_config={"consistency_learning": True},
                    consistency_evidence={"pair_mask": 2},
                ),
                path,
            )
            transfer_text_checkpoint(target, path, metadata, "text_label")
            ids = torch.ones(1, 6, 8, dtype=torch.long)
            mask = torch.ones_like(ids)
            cues = torch.tensor([vector("không tốt", fc)])
            expected, h = source(ids, mask, linguistic_features=cues, return_representation=True)
            encoded = [
                torch.zeros(1, 1, 49, 2048),
                torch.zeros(1, 1, 1, 2048),
                torch.zeros(1, 1, 1, 4),
                ids,
                torch.zeros_like(ids),
                mask,
                torch.ones(1, 6, 219),
                torch.zeros(1, 6, dtype=torch.long),
                torch.zeros(1, 1, dtype=torch.bool),
                torch.zeros(1, 1, 1, dtype=torch.bool),
                cues,
            ]
            target.support = "no_visual"
            actual, diag = target(encoded, 0)
            torch.testing.assert_close(actual, expected[:, 0])
            torch.testing.assert_close(diag["text"], h[:, 0])
            with self.assertRaises(ValueError):
                target(encoded[:10], 0)
            # No proof of useful pairs must not be accepted merely from a flag.
            ckpt = torch.load(path, weights_only=True)
            ckpt["consistency_evidence"] = {"pair_mask": 0}
            torch.save(ckpt, path)
            with self.assertRaisesRegex(ValueError, "evidence"):
                transfer_text_checkpoint(target, path, metadata, "text_label")

    def test_v3_into_f1_legacy_enhancement(self):
        from unittest.mock import patch
        from TCVA_model import Content2Model, transfer_text_checkpoint
        from text_only import TextOnlyClassifier
        from linguistic_features import fit_config

        class Encoder768(torch.nn.Module):
            config = SimpleNamespace(hidden_size=768, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 768)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        class Wrapper(torch.nn.Module):
            def __init__(self, *a, **k):
                super().__init__()
                self.cell = Encoder768()

            def forward(self, ids, types, mask):
                output = self.cell(ids, mask).last_hidden_state
                return output, output[:, 0]

        fc = fit_config(["x", "không tốt"])
        source = TextOnlyClassifier(encoder=Encoder768(), feature_config=fc)
        meta = dict(
            format="phobert-text-only-v3",
            label_field="text_label",
            config={},
            vocab="v",
            merges="m",
            preprocessing={},
            max_length=170,
            aspects=["a"],
            linguistic_features=fc,
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("fcmf_framework.fcmf_modeling.FeatureExtractor", Wrapper),
        ):
            path = Path(temp) / "source.pth"
            torch.save(
                dict(
                    text_metadata=meta,
                    model_state_dict=source.state_dict(),
                    training_config={"consistency_learning": True},
                    consistency_evidence={"pair_mask": 1},
                ),
                path,
            )
            model = Content2Model("unused", "F1", feature_config=fc, num_imgs=1, num_rois=1)
            transfer_text_checkpoint(model, path, meta, "text_label")
            for a, b in zip(
                source.enhancement.parameters(), model.legacy.text_enhancement.parameters()
            ):
                torch.testing.assert_close(a, b)

    def test_unified_prediction_without_image_assets(self):
        from unittest.mock import patch
        from research_inference import predict
        from TCVA_model import Content2Model
        from linguistic_features import fit_config

        class Tokenizer:
            def __call__(self, text, **kwargs):
                return dict(input_ids=[1] * 170, attention_mask=[1] * 170)

        fc = fit_config(["không tốt", "rất tốt"])
        cfg = dict(label_field="text_label", num_imgs=1, num_rois=1, variant="F5")
        model = Content2Model(None, "F5", encoder=self.encoder(), feature_config=fc).eval()
        with patch(
            "research_inference.load_run",
            return_value=(cfg, model, Tokenizer(), lambda t: t, fc, True),
        ):
            rows = predict("unused", [dict(comment="không tốt")], support="no_visual")
        self.assertFalse(rows[0]["visual_support"])
        self.assertEqual(rows[0]["aspects"]["Room"]["gates"], [0.0, 0.0])
        for aspect in rows[0]["aspects"].values():
            self.assertAlmostEqual(sum(aspect["probabilities"].values()), 1.0, places=5)

    def test_actual_v3_serialization_inference_loader(self):
        from unittest.mock import patch
        from research_inference import load_run
        from text_only import TextOnlyClassifier
        from linguistic_features import fit_config
        from baseline_data import ASPECTS, POLARITIES

        fc = fit_config(["không tốt", "rất tốt"])
        source = TextOnlyClassifier(encoder=self.encoder(), feature_config=fc).eval()
        base = dict(config={}, vocab="v", merges="m", max_length=170, preprocessing={})
        meta = dict(
            **base,
            format="phobert-text-only-v3",
            aspects=ASPECTS,
            polarities=POLARITIES,
            label_field="text_label",
            linguistic_features=fc,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "run_config.json").write_text(
                json.dumps(
                    dict(
                        seed=0,
                        pretrained_model="unused",
                        vncorenlp_dir="unused",
                        text_cache_dir="unused",
                        noise_normalization="rules_v3",
                        label_field="text_label",
                    )
                ),
                encoding="utf-8",
            )
            torch.save(
                dict(text_metadata=meta, model_state_dict=source.state_dict()),
                root / "seed_0_text_only_model.pth",
            )
            with (
                patch(
                    "research_inference.build_phobert_text",
                    side_effect=lambda *a, **k: (None, None, dict(base)),
                ),
                patch(
                    "research_inference.TextOnlyClassifier",
                    side_effect=lambda *a, **k: TextOnlyClassifier(encoder=self.encoder(), **k),
                ),
            ):
                _, restored, _, _, restored_fc, multi = load_run(root, torch.device("cpu"))
            self.assertFalse(multi)
            self.assertEqual(restored_fc, fc)
            for a, b in zip(source.parameters(), restored.parameters()):
                torch.testing.assert_close(a, b)

    def test_prediction_with_physical_image_roi_and_features(self):
        from unittest.mock import patch
        from PIL import Image
        from research_inference import predict
        from TCVA_model import Content2Model
        from linguistic_features import fit_config

        class Tokenizer:
            def __call__(self, text, **kwargs):
                return dict(input_ids=[1] * 170, attention_mask=[1] * 170, token_type_ids=[0] * 170)

        class CNN(torch.nn.Module):
            def __init__(self, image):
                super().__init__()
                self.image = image

            def forward(self, pixels):
                mean = pixels.mean((1, 2, 3))
                return (
                    mean[:, None, None, None].expand(-1, 2048, 7, 7)
                    if self.image
                    else mean[:, None].expand(-1, 2048)
                )

        fc = fit_config(["không tốt", "rất tốt"])
        cfg = dict(label_field="text_label", num_imgs=1, num_rois=1, variant="F5")
        model = Content2Model(None, "F5", encoder=self.encoder(), feature_config=fc).eval()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (32, 32), (100, 120, 150)).save(root / "image.png")
            (root / "roi_data.csv").write_text(
                "file_name,x1,x2,y1,y2\nimage,2,25,2,25\n", encoding="utf-8"
            )
            torch.save([{}, {}], root / "cnn_states.pth")
            with (
                patch(
                    "research_inference.load_run",
                    return_value=(cfg, model, Tokenizer(), lambda t: t, fc, True),
                ),
                patch("run_TCVA.build_cnns", side_effect=lambda *a, **k: (CNN(True), CNN(False))),
            ):
                rows = predict(
                    root,
                    [dict(comment="không tốt", list_img=["image.png"])],
                    image_dir=root,
                    roi_csv=root / "roi_data.csv",
                )
            self.assertTrue(rows[0]["visual_support"])
            self.assertTrue(all(g > 0 for g in rows[0]["aspects"]["Room"]["gates"]))
