import tempfile
from pathlib import Path
import unittest
from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor
from phobert_common.preprocessing.normalization_v3 import clean_surface
from phobert_common.preprocessing.augmentation import NoiseAugmenter


class Step1SurfaceTests(unittest.TestCase):
    def test_normalized_surface_survives_and_cache_is_separate(self):
        class Segmenter:
            def __init__(self):
                self.calls = []

            def word_segment(self, text):
                self.calls.append(text)
                return [text]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seg = Segmenter()
            preprocess = VietnamesePreprocessor(
                root / "assets",
                root / "cache",
                seg,
                noise_normalization="rules_v3",
                protect_unicode=True,
            )
            raw = "Phòng ko sạch 😡!!! 👩\u200d💻"
            source = preprocess.normalize_text(raw)
            self.assertIn("không", source)
            noisy = NoiseAugmenter(("teencode",), 1, 1, 0)(source)
            self.assertNotEqual(source, clean_surface(noisy))
            self.assertEqual(preprocess(raw), preprocess(noisy))
            result = preprocess.segment_surface(noisy)
            self.assertNotEqual(preprocess(raw), result)
            self.assertIn("😡", result)
            self.assertIn("👩\u200d💻", result)
            self.assertIn("!!!", result)
            count = len(seg.calls)
            self.assertEqual(preprocess.segment_surface(noisy), result)
            self.assertEqual(len(seg.calls), count)

    def test_teencode_does_not_touch_urls_or_email(self):
        aug = NoiseAugmenter(("teencode",), 1, 1, 2)
        text = "không https://không.vn/không a@không.vn 👩\u200d💻!!!"
        output = aug(text)
        self.assertIn("https://không.vn/không", output)
        self.assertIn("a@không.vn", output)
        self.assertIn("👩\u200d💻!!!", output)
        self.assertNotEqual(text, output)


if __name__ == "__main__":
    unittest.main()
