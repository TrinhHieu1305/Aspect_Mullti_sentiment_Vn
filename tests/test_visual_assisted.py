import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch required")
class AssistedTests(unittest.TestCase):
    def test_shape_gradient_missing_and_dropout(self):
        from fcmf_framework.text_visual_assisted import TextVisualAssistedHead

        torch.set_num_threads(1)
        head = TextVisualAssistedHead(16, visual_dropout=0).eval()
        for batch in (1, 2):
            text = torch.randn(batch, 16, requires_grad=True)
            images = torch.randn(batch, 2, 49, 2048)
            regions = torch.randn(batch, 2, 3, 2048)
            coords = torch.tensor([0.0, 0.5, 0.0, 0.5]).expand(batch, 2, 3, 4)
            aspects = torch.zeros(batch, dtype=torch.long)
            imask, rmask = torch.ones(batch, 2, dtype=torch.bool), torch.ones(
                batch, 2, 3, dtype=torch.bool
            )
            full, gates = head(text, images, regions, coords, aspects, imask, rmask)
            self.assertEqual(full.shape, text.shape)
            full.square().mean().backward()
            self.assertTrue(torch.isfinite(text.grad).all())
            self.assertGreater(head.fusion.gate[-1].weight.grad.abs().sum(), 0)
            missing, g = head(text, images, regions, coords, aspects, imask, rmask, "text_only")
            torch.testing.assert_close(missing, text)
            self.assertEqual(g.count_nonzero(), 0)
            no_image, g = head(text, images, regions, coords, aspects, imask, rmask, "no_image")
            self.assertEqual(g[:, 0].count_nonzero(), 0)
            torch.testing.assert_close(head(text, None, None, None, aspects, None, None)[0], text)
            head.visual_dropout = 1
            head.train()
            torch.testing.assert_close(
                head(text, images, regions, coords, aspects, imask, rmask)[0], text
            )
            head.eval()

    def test_pure_text_input_and_fcmf_diagnostics(self):
        from unittest.mock import patch
        import pandas as pd
        from vimacsa_dataset import MACSADataset
        from fcmf_framework.fcmf_modeling import FCMF

        class Tokenizer:
            def __call__(self, context, *args, **kwargs):
                assert "visual-secret" not in context and not args
                return dict(input_ids=[1] * 170, attention_mask=[1] * 170, token_type_ids=[0] * 170)

        frame = pd.DataFrame(
            [["review", [], [], ["Room#Positive"]]],
            columns=["comment", "list_img", "text_label", "text_img_label"],
        )
        data = MACSADataset(
            frame,
            Tokenizer(),
            ".",
            pd.DataFrame(),
            {},
            {},
            1,
            1,
            text_encoder="phobert",
            visual_text_aux=False,
        )
        item = data[0]
        self.assertEqual(item[3].shape, (6, 170))

        class Encoder(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.embedding = torch.nn.Embedding(4, 768)

            def forward(self, ids, *args):
                return self.embedding(ids), None

        with patch("fcmf_framework.fcmf_modeling.FeatureExtractor", Encoder):
            model = FCMF("unused", num_imgs=1, num_roi=1, fusion_mode="text_assisted").eval()
            kwargs = dict(
                input_ids=torch.ones(1, 8, dtype=torch.long),
                visual_embeds_att=None,
                roi_embeds_att=None,
                aspect_ids=torch.zeros(1, dtype=torch.long),
                return_diagnostics=True,
            )
            logits, diagnostics = model(**kwargs)
            torch.testing.assert_close(logits, diagnostics["text_logits"])
            clone = FCMF("unused", num_imgs=1, num_roi=1, fusion_mode="text_assisted").eval()
            clone.load_state_dict(model.state_dict())
            torch.testing.assert_close(logits, clone(**kwargs)[0])


if __name__ == "__main__":
    unittest.main()
