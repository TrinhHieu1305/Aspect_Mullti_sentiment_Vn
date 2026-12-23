"""CPU checks for the optional FCMF research objectives."""

import math
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch required")
class ResearchObjectiveTests(unittest.TestCase):
    def setUp(self):
        from research_objectives import drop_visual_modalities, symmetric_js_divergence

        self.drop = drop_visual_modalities
        self.js = symmetric_js_divergence

    def test_dropout_endpoints_preserve_input_masks(self):
        image = torch.tensor([[True, False], [True, True]])
        roi = image[:, :, None].expand(-1, -1, 3).clone()
        before_image, before_roi = image.clone(), roi.clone()
        kept_image, kept_roi = self.drop(image, roi, 0)
        torch.testing.assert_close(kept_image, image)
        torch.testing.assert_close(kept_roi, roi)
        dropped_image, dropped_roi = self.drop(image, roi, 1)
        self.assertFalse(dropped_image.any())
        self.assertFalse(dropped_roi.any())
        torch.testing.assert_close(image, before_image)
        torch.testing.assert_close(roi, before_roi)

    def test_dropout_is_per_sample_and_modality(self):
        image = torch.ones(128, 7, dtype=torch.bool)
        roi = torch.ones(128, 7, 4, dtype=torch.bool)
        image[:, -1] = False
        roi[:, -1] = False
        torch.manual_seed(7)
        i, r = self.drop(image, roi, 0.5)
        self.assertTrue((i[:, :6] == i[:, :1]).all())
        self.assertTrue((r[:, :6] == r[:, :1, :1]).all())
        self.assertFalse(i[:, -1].any())
        self.assertFalse(r[:, -1].any())
        self.assertTrue((i[:, 0] != r[:, 0, 0]).any())
        torch.manual_seed(7)
        i2, r2 = self.drop(image, roi, 0.5)
        torch.testing.assert_close(i, i2)
        torch.testing.assert_close(r, r2)

    def test_js_identity_symmetry_and_gradients(self):
        p = torch.tensor([[2.0, -1.0, 0.0, 1.0]], requires_grad=True)
        q = torch.tensor([[-1.0, 2.0, 1.0, 0.0]], requires_grad=True)
        self.assertAlmostEqual(self.js(p, p).item(), 0.0, places=6)
        loss = self.js(p, q)
        torch.testing.assert_close(loss, self.js(q, p))
        self.assertGreater(loss.item(), 0.0)
        self.assertLessEqual(loss.item(), math.log(2) + 1e-6)
        loss.backward()
        for logits in (p, q):
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_confident_half_precision_logits_are_finite(self):
        p = torch.tensor([[10000.0, -10000.0]], dtype=torch.float16, requires_grad=True)
        q = -p.detach().clone().requires_grad_(True)
        loss = self.js(p, q)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_invalid_parameters_are_rejected(self):
        image = torch.ones(1, 2, dtype=torch.bool)
        roi = torch.ones(1, 2, 3, dtype=torch.bool)
        for probability in (-1, 2, float("nan")):
            with self.assertRaises(ValueError):
                self.drop(image, roi, probability)
        with self.assertRaises(ValueError):
            self.drop(image, roi[:, :1], 0.5)
        for temperature in (0, -1, float("inf")):
            with self.assertRaises(ValueError):
                self.js(torch.ones(1, 4), torch.ones(1, 4), temperature)
        with self.assertRaises(ValueError):
            self.js(torch.ones(1, 4), torch.ones(2, 4))


if __name__ == "__main__":
    unittest.main()
