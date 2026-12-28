import json
from pathlib import Path
import tempfile
import unittest

from phobert_common.config import file_hash
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3
from phobert_common.preprocessing.restoration import RESOURCE, ContextRestorer, fit, is_syllable
from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor, profile_normalizer


class RobustProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normalize = staticmethod(profile_normalizer(VietnameseNormalizerV3(), "robust_v2"))

    def test_negation_from_both_older_profiles(self):
        for raw, expected in {
            "phòng k sạch": "phòng không sạch",
            "kh thích": "không thích",
            "phòng khong sạch": "phòng không sạch",
            "hok ngon": "không ngon",
            "ko tệ": "không tệ",
            "nv khg nhiệt tình": "nhân viên không nhiệt tình",
        }.items():
            self.assertEqual(self.normalize(raw), expected)

    def test_diacritics_typos_and_elongation(self):
        for raw, expected in {
            "nhan vien nhiet tinh": "nhân viên nhiệt tình",
            "view dep, gan bien": "view đẹp, gần biển",
            "cách âm chua tốt": "cách âm chưa tốt",
            "nhân viên nhiệt tình, phòng tháong mát": "nhân viên nhiệt tình, phòng thoáng mát",
            "quáaaa đẹppp 😍": "quá đẹp 😍",
        }.items():
            fixed = self.normalize(raw)
            self.assertEqual(fixed, expected)
            self.assertEqual(self.normalize(fixed), fixed)

    def test_one_letter_typos_only_in_impossible_syllables(self):
        for raw, expected in {
            "khôbg sạch": "không sạch",
            "phònv đẹp": "phòng đẹp",
            "nhân vuên nhiêt tình": "nhân viên nhiệt tình",
        }.items():
            self.assertEqual(self.normalize(raw), expected)
        for raw in ("cơm chiên", "khạc nhổ", "khang trang", "thuế phí", "tiếng thét", "king size"):
            self.assertEqual(self.normalize(raw), raw)
        for word in ("nghiêng", "quyển", "giường", "khuya", "được", "gì", "thoải"):
            self.assertTrue(is_syllable(word), word)
        for word in ("khôbg", "phònv", "nhiêt", "xuóng", "đc"):
            self.assertFalse(is_syllable(word), word)

    def test_teencode_and_context(self):
        for raw, expected in {
            "mn nên ở ks này": "mọi người nên ở khách sạn này",
            "phòng cũng đc": "phòng cũng được",
            "gđ mình rất thích": "gia đình mình rất thích",
            "wf yếu": "wifi yếu",
            "đẹp lunnnnn": "đẹp luôn",
        }.items():
            self.assertEqual(self.normalize(raw), expected)
        self.assertEqual(self.normalize("gđ khách sạn"), "gđ khách sạn")

    def test_meaning_is_left_alone_when_uncertain(self):
        for raw in (
            "500 k một đêm",
            "kh đến đông",
            "k kh nv",
            "kkk vui",
            "bên hông khách sạn",
            "trong hẻm nhỏ",
            "xoài chua",
            "Phong thích phong cảnh",
            "phòng bẩn, đồ ăn dở, ồn 😡",
            "https://site.vn/khong?nv=ko",
            "khong@hotel.vn",
            "Mã NV 301",
            "the room is good",
        ):
            self.assertEqual(self.normalize(raw), raw)

    def test_ambiguous_slang_is_unchanged(self):
        for raw in ("trong hem nhỏ", "bông hong đẹp", "khách sạn hong đẹp"):
            self.assertEqual(self.normalize(raw), raw)

    def test_ambiguous_sentiment_word_is_unchanged(self):
        unigrams, bigrams = fit(["phòng bẩn", "phòng bàn"] * 5)
        self.assertEqual(ContextRestorer(unigrams, bigrams).inspect("phòng ban")[0], "phòng ban")

    def test_edits_metadata_and_older_profiles(self):
        report = self.normalize.inspect("phong dep")
        self.assertTrue(report["changed"])
        self.assertTrue(all(e["group"] == "restoration" for e in report["edits"]))
        self.assertEqual(
            self.normalize.metadata["restoration"]["resource_sha256"], file_hash(RESOURCE)
        )
        self.assertEqual(
            profile_normalizer(VietnameseNormalizerV3(), "extended")("phong dep"), "phong dep"
        )

    def test_preprocessor_uses_the_wrapper(self):
        class Segmenter:
            def word_segment(self, text):
                return [text]

        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "model"
            model.mkdir()
            pre = VietnamesePreprocessor(
                model,
                Path(folder) / "cache",
                segmenter=Segmenter(),
                noise_normalization="rules_v3",
                normalization_profile="robust_v2",
            )
            self.assertEqual(pre("phòng k sach"), "phòng không sạch")
            self.assertEqual(pre.metadata["noise_normalization"]["profile"], "robust_v2")


if __name__ == "__main__":
    unittest.main()
