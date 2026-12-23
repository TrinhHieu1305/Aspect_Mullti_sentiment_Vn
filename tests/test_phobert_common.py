import ast
import tempfile
import unittest
from pathlib import Path

from fcmf_text import validate_checkpoint
from noise_reporting import noise_mask, noise_metrics
from phobert_common.config import digest
from phobert_common.local_assets import validate_model_folder
from phobert_common.preprocessing.normalization_v3 import (
    VietnameseNormalizerV3,
    RESOURCE_DIR,
    validate_mode,
)
from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor, normalize


ROOT = Path(__file__).resolve().parents[1]


class Segmenter:
    def __init__(self):
        self.inputs = []

    def word_segment(self, text):
        self.inputs.append(text)
        return [text]


class StandaloneTextTests(unittest.TestCase):
    def test_imports_are_standalone(self):
        paths = list(ROOT.glob("*.py"))
        for folder in ("fcmf_framework", "phobert_common", "image_processing", "scripts", "tests"):
            paths.extend((ROOT / folder).rglob("*.py"))
        for path in paths:
            if any(
                part.startswith(".venv") or part in ("__pycache__", ".cache", "wheelhouse")
                for part in path.relative_to(ROOT).parts
            ):
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                modules = (
                    [node.module or ""]
                    if isinstance(node, ast.ImportFrom)
                    else [a.name for a in node.names] if isinstance(node, ast.Import) else []
                )
                self.assertFalse(any("siglip" in name.lower() for name in modules), str(path))

    def test_frozen_v3_identity_and_retired_modes(self):
        metadata = VietnameseNormalizerV3().metadata
        from phobert_common.config import file_hash

        self.assertEqual(
            metadata["resources"]["rules_v3.json"], file_hash(RESOURCE_DIR / "rules_v3.json")
        )
        self.assertEqual(metadata["version"], "rules-v3.1")
        for mode in ("rules_v1", "rules_v2"):
            with self.assertRaisesRegex(ValueError, "retired"):
                validate_mode(mode)

    def test_normalization_and_noise_metrics(self):
        self.assertEqual(normalize(" a\u0301\t b "), "\u00e1 b")
        normalizer = VietnameseNormalizerV3()
        self.assertEqual(normalizer("ko"), "kh\u00f4ng")
        self.assertEqual(normalizer("koala Nikon abc_ko ko123"), "koala Nikon abc_ko ko123")
        mask = noise_mask(["ko", "plain", " a\u0301 "])
        self.assertEqual(mask, [True, False, False])
        truth = {"Room": [[1, 3, 3]]}
        predictions = {"Room": [[1, 1, 3]]}
        self.assertEqual(noise_metrics(mask, truth, predictions)["macro_f1"], 1.0)
        self.assertIsNone(noise_metrics([False] * 3, truth, predictions)["macro_f1"])
        with self.assertRaises(ValueError):
            noise_metrics([True], truth, predictions)

    def test_segmentation_cache_and_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segmenter = Segmenter()
            off = VietnamesePreprocessor(root / "assets", root / "cache", segmenter)
            on = VietnamesePreprocessor(
                root / "assets", root / "cache", segmenter, noise_normalization="rules_v3"
            )
            self.assertNotIn("noise_normalization", off.metadata)
            self.assertEqual(off(" ko "), "ko")
            self.assertEqual(off("ko"), "ko")
            self.assertEqual(on("ko"), "kh\u00f4ng")
            self.assertEqual(on("kh\u00f4ng"), "kh\u00f4ng")
            self.assertEqual(segmenter.inputs, ["ko", "kh\u00f4ng"])
            self.assertEqual(off.identity, digest(off.metadata))
            validate_checkpoint({"text_metadata": off.metadata}, off.metadata)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                validate_checkpoint({"text_metadata": off.metadata}, on.metadata)

    def test_missing_assets_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for kind in ("text", "vncorenlp"):
                with self.assertRaises(ValueError):
                    validate_model_folder(temp, kind)


if __name__ == "__main__":
    unittest.main()
