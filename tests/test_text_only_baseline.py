import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "Requires PyTorch environment")
class TextOnlyBaselineTests(unittest.TestCase):
    def test_forward_backward_and_label_field(self):
        from text_only import TextOnlyClassifier, TextOnlyDataset

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=12, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(32, 12)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        class Tokenizer:
            def __call__(self, text, **kwargs):
                assert "visual-secret" not in text
                return dict(input_ids=[1] * 170, attention_mask=[1] * 170)

        records = [
            dict(
                comment="review",
                text_label=["Food#Negative"],
                text_img_label=["Room#Positive"],
                list_img=["visual-secret"],
            )
        ]
        item = TextOnlyDataset(records, Tokenizer(), lambda t: t)[0]
        self.assertEqual(item["labels"].tolist(), [0, 1, 0, 0, 0, 0])
        model = TextOnlyClassifier(encoder=Encoder())
        logits = model(item["input_ids"][None], item["attention_mask"][None])
        self.assertEqual(logits.shape, (1, 6, 4))
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), item["labels"])
        loss.backward()
        self.assertGreater(model.encoder.embedding.weight.grad.abs().sum(), 0)
        restored = TextOnlyClassifier(encoder=Encoder()).eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(
            restored(item["input_ids"][None], item["attention_mask"][None]), logits
        )


if __name__ == "__main__":
    unittest.main()
