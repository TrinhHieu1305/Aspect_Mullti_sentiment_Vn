import unittest
from types import SimpleNamespace

from scripts.confirm_noise import select, variant, moments, LEVELS


class ConfirmationTests(unittest.TestCase):
    def test_dev_only_selection(self):
        histories = {
            str(n): {
                s: [dict(epoch=0, f_score=0.4), dict(epoch=1, f_score=f)]
                for s in range(3)
            }
            for n, f in zip(LEVELS, [0.9, 0.5, 0.7, 0.7, 0.6])
        }
        self.assertEqual(select(histories)["selected"], 30)
        histories["30"][2][1]["f_score"] = 0.2
        self.assertEqual(select(histories)["selected"], 50)
        self.assertEqual(moments([1, 2, 3]), (2, 1))
        self.assertEqual(moments([1]), (1, None))

    def test_matched_controls(self):
        args = SimpleNamespace(
            output_root="out",
            data_dir="data",
            model="model",
            vncorenlp="vn",
            seeds=[0, 1, 2],
            epochs=8,
        )
        for name in ("C0", "C1", "C3", "weighted_ce", "focal"):
            tasks = variant(args, name, 50)
            self.assertEqual(len(tasks), 18)
            trains = [t for t in tasks if t["stage"] == "train"]
            self.assertEqual([t["seed"] for t in trains], args.seeds)
            for task in trains:
                cmd = task["command"]
                self.assertEqual(
                    cmd[cmd.index("--noise_normalization") + 1],
                    "off" if name == "C0" else "rules_v3",
                )
                paired = name not in ("C0", "C1")
                self.assertEqual("--linguistic_features" in cmd, paired)
                self.assertEqual("--consistency_learning" in cmd, paired)
                if paired:
                    self.assertEqual(cmd[cmd.index("--noise_severity") + 1], "0.5")
                    self.assertEqual(
                        cmd[cmd.index("--consistency_weight") + 1],
                        "0" if name == "C3" else "1",
                    )
                if name in ("weighted_ce", "focal"):
                    self.assertEqual(cmd[-2:], ["--sentiment_loss", name])

    def test_focal_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires PyTorch")
        from consistency_learning import clean_noisy_loss

        logits = torch.zeros(2, 1, 4, requires_grad=True)
        noisy = torch.zeros_like(logits, requires_grad=True)
        labels = torch.zeros(2, 1, dtype=torch.long)
        mask = torch.tensor([True, False])
        ce, _ = clean_noisy_loss(logits, noisy, labels, mask)
        loss, _ = clean_noisy_loss(logits, noisy, labels, mask, focal_gamma=2.0)
        torch.testing.assert_close(loss, ce * 0.75**2)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(noisy.grad[0].abs().sum().item(), 0)
        self.assertEqual(noisy.grad[1].abs().sum().item(), 0)
