import unittest

from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3
from phobert_common.preprocessing.restoration import fit
from phobert_common.preprocessing.restoration_v3 import RateRestorer
from phobert_common.preprocessing.vietnamese import profile_normalizer
from run_vnscl_c0_c4 import BASE, candidates
from tests.test_restoration import RobustProfile


class RateProfile(RobustProfile):
    """robust_v3 must also satisfy every robust_v2 case."""

    @classmethod
    def setUpClass(cls):
        cls.normalizer = profile_normalizer(VietnameseNormalizerV3(), "robust_v3")
        cls.normalize = staticmethod(cls.normalizer)

    def test_unmarked_comments(self):
        for raw, expected in {
            "phong rat dep va sach se": "phòng rất đẹp và sạch sẽ",
            "Vi tri thuan tien": "Vị trí thuận tiện",
            "phong o day rat rong rai": "phòng ở đây rất rộng rãi",
        }.items():
            fixed = self.normalize(raw)
            self.assertEqual(fixed, expected)
            self.assertEqual(self.normalize(fixed), fixed)

    def test_ambiguous_slang_is_unchanged(self):
        """Here "hong" means "không" unless its neighbours say otherwise."""
        for raw, expected in {
            "khách sạn hong đẹp": "khách sạn không đẹp",
            "phong hong sach": "phòng không sạch",
            "Hong sạch sẽ": "Không sạch sẽ",
            "PHÒNG HONG SẠCH": "PHÒNG KHÔNG SẠCH",
            "phục vụ quá chán hong muốn nói": "phục vụ quá chán không muốn nói",
        }.items():
            fixed = self.normalize(raw)
            self.assertEqual(fixed, expected)
            self.assertEqual(self.normalize(fixed), fixed)
        for raw in (
            "trong hem nhỏ",
            "bông hong đẹp",
            "hoa  hong đẹp",
            "phòng màu hong xinh",
            "vòi sen bị hong nhiều",
            "máy lạnh hong",
            "chị Hong nhiệt tình",
            "Hong Kong đẹp",
            "https://site.vn/hong",
        ):
            self.assertEqual(self.normalize(raw), " ".join(raw.split()))

    def test_loss_rate_separates_clean_and_unmarked_text(self):
        rate = self.normalizer.restorer.loss_rate
        clean = "phòng rất đẹp và sạch sẽ, nhân viên nhiệt tình"
        self.assertLess(rate(clean), 0.05)
        self.assertGreater(rate("phong rat dep va sach se, nhan vien nhiet tinh"), 0.2)
        self.assertEqual(self.normalize(clean), clean)
        for empty in ("", "123 !!! 😍", "https://site.vn"):
            self.assertEqual(self.normalize(empty), empty)

    def test_cost_follows_the_rest_of_the_comment(self):
        restorer = RateRestorer(*fit(["phòng đẹp", "phong cách đẹp", "phòng rộng"] * 5))
        readings = [
            restorer.analyse([(words.split(), False)])[1][0][0]["phòng"]
            for words in ("phong đẹp", "phong dep")
        ]
        self.assertLess(*readings)

    def test_ambiguous_sentiment_word_is_unchanged(self):
        restorer = RateRestorer(*fit(["phòng bẩn", "phòng bàn"] * 5))
        self.assertEqual(restorer.inspect("phong ban")[0], "phòng ban")

    def test_metadata_and_runner(self):
        old = profile_normalizer(VietnameseNormalizerV3(), "robust_v2")
        self.assertEqual(old.metadata["profile"], "robust_v2")
        self.assertEqual(self.normalizer.metadata["profile"], "robust_v3")
        self.assertNotEqual(old.metadata, self.normalizer.metadata)
        self.assertEqual(candidates("C1", BASE)[-1]["normalization_profile"], "robust_v3")


del RobustProfile

if __name__ == "__main__":
    unittest.main()
