"""CPU-only regression checks for the deployed v3 training entrypoints."""

import ast
import inspect
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from fcmf_text import build_phobert_text
from phobert_common.preprocessing.normalization_v3 import clean_surface, validate_mode
from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor
from run_full_research import plan

ROOT = Path(__file__).resolve().parents[1]


class V3LauncherTests(unittest.TestCase):
    def test_runtime_entrypoints_do_not_reference_retired_modes(self):
        names = (
            "text_only.py",
            "linguistic_features.py",
            "run_text_only.py",
            "run_TCVA.py",
            "TCVA_experiments.py",
            "run_full_research.py",
            "run_ztx1.py",
            "run_research_ablation.py",
            "audit_consistency_pairs.py",
            "normalization_review.py",
            "smoke_train_research.py",
            "train_consistency_p40.sh",
        )
        for name in names:
            with self.subTest(name=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                self.assertNotIn("rules_v2", source)
                self.assertNotIn("normalization_v2", source)
                if name.endswith(".py"):
                    ast.parse(source)

    def test_planned_arguments_match_deployed_parsers(self):
        args = SimpleNamespace(
            output_root="unused",
            data_dir=".",
            image_dir="image/image",
            model="phobert-base-v2",
            vncorenlp="VnCoreNLP-master",
            seeds=[0, 1, 2],
            epochs=8,
        )
        tasks, _ = plan(args)
        self.assertEqual(sum(t["stage"] == "train" for t in tasks), 42)
        self.assertEqual(sum(t["stage"] == "evaluate" for t in tasks), 739)
        supported = {}
        for name in ("run_text_only.py", "run_TCVA.py"):
            tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
            supported[name] = {
                a.value
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
                for a in node.args
                if isinstance(a, ast.Constant)
                and isinstance(a.value, str)
                and a.value.startswith("--")
            }
        # Text-only declares its required paths in a loop.
        supported["run_text_only.py"].update(
            "--" + name for name in ("data_dir", "pretrained_model", "vncorenlp_dir", "output_dir")
        )
        supported["run_TCVA.py"].update(
            "--" + name
            for name in (
                "data_dir",
                "image_dir",
                "pretrained_model",
                "vncorenlp_dir",
                "text_checkpoint",
                "disable_aspect",
                "disable_reliability",
                "disable_modality_dropout",
            )
        )
        for task in tasks:
            cmd = task["command"]
            self.assertNotIn("rules_v2", cmd)
            name = Path(cmd[1]).name
            if name in supported:
                for arg in cmd[2:]:
                    if arg.startswith("--"):
                        self.assertIn(arg, supported[name], (task["id"], arg))

    def test_retired_modes_remain_rejected(self):
        for mode in ("rules_v1", "rules_v2"):
            with self.assertRaisesRegex(ValueError, "retired"):
                validate_mode(mode)

    def test_noisy_surface_keeps_lexical_noise_and_emoji(self):
        class Segmenter:
            calls = 0

            def word_segment(self, text):
                self.calls += 1
                return [text]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            segmenter = Segmenter()
            pre = VietnamesePreprocessor(
                root / "assets",
                root / "cache",
                segmenter,
                noise_normalization="rules_v3",
                protect_unicode=True,
            )
            raw = "phòng ko sạch 😡 👩\u200d💻"
            self.assertIn("không", pre.normalize_text(raw))
            noisy = pre.segment_surface(raw)
            self.assertIn("ko", noisy)
            self.assertIn("😡", noisy)
            self.assertIn("👩\u200d💻", noisy)
            self.assertNotEqual(pre(raw), noisy)
            count = segmenter.calls
            self.assertEqual(pre.segment_surface(raw), noisy)
            self.assertEqual(segmenter.calls, count)
            self.assertEqual(clean_surface(" <b>ko</b>\t😡 "), "ko 😡")

    def test_unicode_transport_preserves_checkpoint_choice(self):
        class Segmenter:
            def word_segment(self, text):
                return ["".join(chr(ord(c) & 0xFFFF) for c in text)]

        self.assertIn("protect_unicode", inspect.signature(build_phobert_text).parameters)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            default = VietnamesePreprocessor(root, root / "default", Segmenter())
            protected = VietnamesePreprocessor(
                root, root / "protected", Segmenter(), protect_unicode=True
            )
            disabled = VietnamesePreprocessor(
                root,
                root / "disabled",
                Segmenter(),
                noise_normalization="rules_v3",
                protect_unicode=False,
            )
            self.assertNotIn("segmentation_transport", default.metadata)
            self.assertNotIn("segmentation_transport", disabled.metadata)
            self.assertIn("😡", protected("😡"))


if __name__ == "__main__":
    unittest.main()
