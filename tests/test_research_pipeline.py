import json
from pathlib import Path
import tempfile
import unittest

from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3, safe_text
from phobert_common.preprocessing.augmentation import KINDS, NoiseAugmenter
from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor
from robustness_benchmark import build, summarize

try:
    import torch
except ModuleNotFoundError:
    torch = None


class PreprocessingTests(unittest.TestCase):
    def test_unicode_html_and_encoding(self):
        normalize = VietnameseNormalizerV3()
        self.assertEqual(
            normalize(" a\u0301\t<b>ko</b>\u200b 😡!!! 👩\u200d💻 "), "á không 😡!!! 👩\u200d💻"
        )
        original = "khách sạn"
        self.assertEqual(normalize(original.encode("utf-8").decode("latin1")), original)
        self.assertEqual(normalize("ko &amp; khum"), "không & không")
        self.assertTrue(normalize.inspect("lỗi �")["unrecoverable_unicode"])

    def test_negation_boundaries_and_ambiguity(self):
        normalize = VietnameseNormalizerV3()
        self.assertEqual(
            normalize("Ko sạch sẻ, nv thân thiện!"), "Không sạch sẽ, nhân viên thân thiện!"
        )
        text = (
            "không chưa chẳng dc nv ks kg kh hong koala Nikon abc_ko ko123 https://ko.vn/ko 😡!!!"
        )
        self.assertEqual(normalize(text), text.replace(" ks ", " khách sạn "))
        self.assertEqual(normalize(normalize("khum sạch sẻ")), normalize("khum sạch sẻ"))
        self.assertEqual(safe_text(None), "")
        self.assertEqual(safe_text(float("nan")), "")
        with self.assertRaises(TypeError):
            normalize({"comment": "wrong type"})

    def test_v3_preprocessing_order_and_identity(self):
        class Segmenter:
            def word_segment(self, text):
                self.last = text
                return [text.replace("khách sạn", "khách_sạn")]

        with tempfile.TemporaryDirectory() as temp:
            segmenter = Segmenter()
            root = Path(temp)
            preprocess = VietnamesePreprocessor(
                root / "assets", root / "cache", segmenter, noise_normalization="rules_v3"
            )
            self.assertEqual(preprocess("khach san ko sạch"), "khách_sạn không sạch")
            self.assertEqual(segmenter.last, "khách sạn không sạch")
            self.assertEqual(preprocess.metadata["noise_normalization"]["mode"], "rules_v3")

    def test_supplementary_unicode_protected_from_java_transport(self):
        class TruncatingSegmenter:
            def word_segment(self, text):
                return ["".join(chr(ord(c) & 0xFFFF) for c in text)]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            preprocess = VietnamesePreprocessor(
                root / "assets",
                root / "cache",
                TruncatingSegmenter(),
                noise_normalization="rules_v3",
            )
            text = "ko 😡 👩\u200d💻 zzxunicode"
            result = preprocess(text)
            self.assertIn("😡", result)
            self.assertIn("👩\u200d💻", result)
            self.assertIn("zzxunicode", result)
            self.assertEqual(preprocess(text), result)

    def test_augmentation_seed_epoch_and_noop(self):
        text = ("phòng đẹp khách sạn nhân viên không chưa chẳng rất tốt! " * 20).strip()
        for kind in KINDS:
            augmenter = NoiseAugmenter((kind,), 1, 0.5, 11)
            self.assertEqual(augmenter(text, 2, 3), augmenter(text, 2, 3))
            self.assertEqual(NoiseAugmenter((kind,), 0, 1)(text), text)
            self.assertEqual(NoiseAugmenter((kind,), 1, 0)(text), text)
        augmenter = NoiseAugmenter(("typo",), 1, 0.6, 11)
        self.assertNotEqual(augmenter(text, 2, 3), augmenter(text, 2, 4))
        self.assertIn("không chưa chẳng", augmenter(text))
        with self.assertRaises(ValueError):
            NoiseAugmenter(("unknown",))

    def test_paired_suite_preserves_labels_and_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "test.json"
            records = [
                {
                    "comment": "khách sạn ko sạch 😡",
                    "list_img": ["one.png"],
                    "text_img_label": ["Room#Negative"],
                }
            ]
            source.write_text(json.dumps(records), encoding="utf-8")
            manifest = build(source, root / "suite", [0.5], 5)
            self.assertEqual(len(manifest["cases"]), 6)
            for case in manifest["cases"]:
                noisy = json.loads((root / "suite" / case["file"]).read_text(encoding="utf-8"))
                self.assertEqual(noisy[0]["list_img"], records[0]["list_img"])
                self.assertEqual(noisy[0]["text_img_label"], records[0]["text_img_label"])
            with self.assertRaises(FileExistsError):
                build(source, root / "suite", [0.5], 5)

    def test_seed_summary_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = dict(
                config={},
                seed=0,
                suite_sha256="a",
                modality="full",
                cases=[dict(name="clean", macro_f1=0.8, f1_drop=0)],
            )
            path = root / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            summarize([path], root / "summary.json")
            result = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertIsNone(result[0]["std_f1"])
            with self.assertRaises(ValueError):
                summarize([path, path], root / "summary.json")


@unittest.skipIf(torch is None, "PyTorch unavailable in this interpreter")
class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def roi_cases(self):
        cases = [("cpu", torch.float32)]
        if torch.cuda.is_available():
            cases.extend([("cuda", torch.float32), ("cuda", torch.float16)])
        return cases

    def test_gate_shapes_gradients_and_missing_visual(self):
        from fcmf_framework.text_centric import TextCentricFusion

        fusion = TextCentricFusion(hidden_size=16)
        text = torch.randn(2, 16, requires_grad=True)
        image, roi = torch.randn(2, 3, 16), torch.randn(2, 3, 16)
        present = torch.ones(2, 3, dtype=torch.bool)
        output, gates = fusion(text, image, roi, torch.tensor([0, 1]), present, present)
        self.assertEqual(output.shape, (2, 16))
        self.assertTrue(((gates >= 0) & (gates <= 0.5)).all())
        output.square().mean().backward()
        for name, parameter in fusion.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
        absent = torch.zeros_like(present)
        output, gates = fusion(text, image, roi, torch.tensor([0, 1]), absent, absent)
        torch.testing.assert_close(output, text)
        self.assertEqual(gates.count_nonzero(), 0)
        image[:, 1:] = 1e5
        roi[:, 1:] = -1e5
        only_first = present.clone()
        only_first[:, 1:] = False
        first, _ = fusion(text, image, roi, torch.tensor([0, 1]), only_first, only_first)
        image[:, 1:] = 0
        roi[:, 1:] = 0
        second, _ = fusion(text, image, roi, torch.tensor([0, 1]), only_first, only_first)
        torch.testing.assert_close(first, second)

    def test_empty_roi_attention_float_and_half(self):
        from fcmf_framework.roi_modeling import box_attention

        for device, dtype in self.roi_cases():
            with self.subTest(device=device, dtype=dtype):
                values = torch.randn(1, 2, 2, 4, device=device, dtype=dtype)
                geometry = torch.ones(1, 2, 2, 2, device=device, dtype=dtype)
                mask = torch.zeros(1, 1, 2, 2, device=device, dtype=torch.bool)
                output, weights = box_attention(values, values, values, geometry, mask)
                self.assertEqual(output.device, values.device)
                self.assertEqual(output.dtype, dtype)
                self.assertEqual(weights.dtype, dtype)
                self.assertTrue(torch.isfinite(output).all())
                self.assertEqual(output.count_nonzero(), 0)
                self.assertEqual(weights.count_nonzero(), 0)

    def test_roi_attention_matches_float_reference_and_preserves_gradients(self):
        from contextlib import nullcontext
        from fcmf_framework.roi_modeling import box_attention

        for device, dtype in self.roi_cases():
            with self.subTest(device=device, dtype=dtype):
                values = torch.randn(1, 2, 3, 4, device=device, dtype=dtype, requires_grad=True)
                geometry = torch.ones(1, 2, 3, 3, device=device, dtype=dtype)
                mask = torch.tensor([True, True, False], device=device).view(1, 1, 1, 3)
                # Match ztx2: FP16 is a CUDA train/autocast path, not CPU evaluation.
                context = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if dtype == torch.float16
                    else nullcontext()
                )
                with context:
                    output, weights = box_attention(values, values, values, geometry, mask)
                reference, reference_weights = box_attention(
                    values.detach().float(),
                    values.detach().float(),
                    values.detach().float(),
                    geometry.float(),
                    mask,
                )
                self.assertEqual(output.device, values.device)
                self.assertEqual(output.dtype, dtype)
                self.assertEqual(weights.dtype, dtype)
                torch.testing.assert_close(output.float(), reference, atol=2e-3, rtol=2e-3)
                torch.testing.assert_close(weights.float(), reference_weights, atol=2e-3, rtol=2e-3)
                self.assertEqual(weights[..., 2].count_nonzero(), 0)
                output.float().square().mean().backward()
                self.assertTrue(torch.isfinite(values.grad).all())
                self.assertGreater(values.grad.abs().sum(), 0)

    def test_fcmf_forward_backward_and_checkpoint(self):
        from unittest.mock import patch
        from fcmf_framework.fcmf_modeling import FCMF

        class TextEncoder(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.embedding = torch.nn.Embedding(32, 768)

            def forward(self, ids, types, mask):
                output = self.embedding(ids)
                return output, output[:, 0]

        with patch("fcmf_framework.fcmf_modeling.FeatureExtractor", TextEncoder):
            for batch in (1, 2):
                for mode in ("baseline", "text_centric"):
                    model = FCMF("unused", num_imgs=2, num_roi=2, fusion_mode=mode)
                    ids = torch.randint(0, 32, (batch, 8))
                    kwargs = dict(
                        input_ids=ids,
                        visual_embeds_att=torch.randn(batch, 2, 49, 2048),
                        roi_embeds_att=torch.randn(batch, 2, 2, 2048),
                        roi_coors=torch.tensor([0.0, 0.5, 0.0, 0.5]).expand(batch, 2, 2, 4),
                        attention_mask=torch.ones(batch, 8),
                        added_attention_mask=torch.ones(batch, 219),
                        aspect_ids=torch.zeros(batch, dtype=torch.long),
                        image_mask=torch.ones(batch, 2, dtype=torch.bool),
                        roi_mask=torch.ones(batch, 2, 2, dtype=torch.bool),
                    )
                    logits = model(**kwargs)
                    self.assertEqual(logits.shape, (batch, 4))
                    loss = torch.nn.functional.cross_entropy(
                        logits, torch.ones(batch, dtype=torch.long)
                    )
                    loss.backward()
                    self.assertTrue(torch.isfinite(model.bert.embedding.weight.grad).all())
                    if mode == "text_centric":
                        grad = model.text_centric.gate[-1].weight.grad
                        self.assertGreater(grad.abs().sum(), 0)
                    else:
                        self.assertFalse(
                            any(k.startswith("text_centric") for k in model.state_dict())
                        )
                    model.eval()
                    with torch.no_grad():
                        expected = model(**kwargs)
                        restored = FCMF("unused", num_imgs=2, num_roi=2, fusion_mode=mode).eval()
                        restored.load_state_dict(model.state_dict(), strict=True)
                        torch.testing.assert_close(restored(**kwargs), expected)
                        if mode == "text_centric":
                            kwargs["roi_mask"][:, 0, 1] = False
                            reference = model(**kwargs)
                            kwargs["roi_embeds_att"][:, 0, 1] = 1e4
                            torch.testing.assert_close(model(**kwargs), reference)
                            kwargs["image_mask"].zero_()
                            kwargs["roi_mask"].zero_()
                            missing = model(**kwargs)
                            kwargs["visual_embeds_att"].fill_(1e4)
                            kwargs["roi_embeds_att"].fill_(-1e4)
                            torch.testing.assert_close(model(**kwargs), missing)

    def test_dataset_applies_augmentation_before_segmentation(self):
        import pandas as pd
        from vimacsa_dataset import MACSADataset

        class Tokenizer:
            def __call__(self, context, auxiliary, **kwargs):
                return dict(input_ids=[0] * 170, token_type_ids=[0] * 170, attention_mask=[1] * 170)

        seen = []

        def preprocess(text):
            seen.append(text)
            return text

        text = "khách sạn nhân viên phục vụ rất tốt " * 20
        frame = pd.DataFrame(
            [[text, [], [], ["Room#Positive"]]],
            columns=["comment", "list_img", "text_label", "text_img_label"],
        )
        augmenter = NoiseAugmenter(("typo",), 1, 0.5, 17)
        data = MACSADataset(
            frame,
            Tokenizer(),
            ".",
            pd.DataFrame(),
            {},
            {},
            2,
            2,
            text_encoder="phobert",
            text_transform=preprocess,
            augmenter=augmenter,
        )
        data.set_epoch(2)
        tensors = data[0]
        self.assertEqual(seen[-1], augmenter(text, 0, 2))
        self.assertEqual(tensors[3].shape, (6, 170))
        data.set_epoch(3)
        data[0]
        self.assertEqual(seen[-1], augmenter(text, 0, 3))
        self.assertNotEqual(seen[-1], seen[-2])

    def test_benchmark_evaluation_wiring(self):
        from unittest.mock import patch
        from torch.utils.data import TensorDataset
        from robustness_benchmark import evaluate
        import phobert_resnet_runtime as runtime

        class Model(torch.nn.Module):
            def forward(self, ids, *args, **kwargs):
                logits = torch.zeros(ids.shape[0], 4)
                logits[:, 3] = 1
                return logits, {"gates": torch.ones(ids.shape[0], 2) * 0.1}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "test.json"
            source.write_text(
                json.dumps(
                    [dict(comment="khách sạn đẹp", list_img=[], text_img_label=["Room#Positive"])]
                ),
                encoding="utf-8",
            )
            build(source, root / "suite", [0.2], 4)
            run = root / "run"
            run.mkdir()
            (run / "seed_0_fcmf_model.pth").write_bytes(b"identity-test")
            cfg = dict(
                seed=0,
                data_dir="unused",
                image_dir="unused",
                num_imgs=1,
                num_rois=1,
                list_aspect=["Room"],
                fusion_mode="text_centric",
            )
            dataset = TensorDataset(
                torch.zeros(1, 1, 3, 2, 2),
                torch.zeros(1, 1, 1, 3, 2, 2),
                torch.zeros(1, 1, 1, 4),
                torch.zeros(1, 1, 8, dtype=torch.long),
                torch.zeros(1, 1, 8, dtype=torch.long),
                torch.ones(1, 1, 8),
                torch.ones(1, 1, 219),
                torch.tensor([[3]]),
            )

            def features(batch, *args):
                pixels, crops, coords, ids, types, mask, added, labels = batch
                return [
                    torch.zeros(1, 1, 49, 2048),
                    torch.zeros(1, 1, 1, 2048),
                    coords,
                    ids,
                    types,
                    mask,
                    added,
                    labels,
                    torch.ones(1, 1, dtype=torch.bool),
                    torch.ones(1, 1, 1, dtype=torch.bool),
                ]

            with (
                patch.object(
                    runtime, "load_run", return_value=(cfg, None, None, (Model(), None, None))
                ),
                patch.object(runtime, "dataset", return_value=dataset),
                patch.object(runtime, "features", side_effect=features),
            ):
                report = evaluate(run, root / "suite", root / "report.json", device="cpu")
            self.assertEqual(len(report["cases"]), 6)
            self.assertTrue(
                all(case["macro_f1"] == 1 and case["f1_drop"] == 0 for case in report["cases"])
            )


if __name__ == "__main__":
    unittest.main()
