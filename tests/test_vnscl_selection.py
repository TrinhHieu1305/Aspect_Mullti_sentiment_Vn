import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from baseline_data import ASPECTS
from phobert_common.preprocessing.augmentation import BenchmarkNoise, NoiseAugmenter
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3
from phobert_common.preprocessing.vietnamese import profile_normalizer
from run_vnscl_c0_c4 import BASE, Experiment, candidates, choose
from phobert_common.config import digest, file_hash
from vnscl_metrics import locked_c4, read, save, validate_suite, verify_selection
from robustness_benchmark import build

try:
    import torch
except ImportError:
    torch = None


class Selection(unittest.TestCase):
    def test_profiles_and_guards(self):
        conservative, extended = [
            profile_normalizer(VietnameseNormalizerV3(), profile)
            for profile in ("conservative", "extended")
        ]
        self.assertEqual(conservative("ko thích nhan vien"), "không thích nhan vien")
        self.assertEqual(extended("ko thích nhan vien"), "không thích nhân viên")
        self.assertEqual(extended("k kh mn"), "k kh mn")
        source = "mọi người"
        self.assertEqual(NoiseAugmenter(["teencode"], 1, 1)(source), "mn")
        self.assertIn(BenchmarkNoise(["teencode"], 1, 1)(source), ["m", "n"])
        cues = NoiseAugmenter.cues
        self.assertEqual(cues("phòng không tốt 😡"), cues("phong ko tot 😡"))
        for altered in ["phòng tốt 😡", "phòng không tốt", "không tốt 😡", "phòng không đẹp 😡"]:
            self.assertNotEqual(cues("phòng không tốt 😡"), cues(altered))

    def test_candidates_and_fallback(self):
        cfg = BASE
        for name, n in zip(("C1", "C2", "C3_noise", "C3", "C4_js", "C4"), (4, 5, 5, 3, 4, 2)):
            options = candidates(name, cfg)
            self.assertEqual(len(options), n)
            cfg = options[-1]
        self.assertEqual(cfg["noise_kinds"], ["diacritics", "typo", "teencode"])
        self.assertEqual(cfg["clean_ce_weight"], 0.7)
        self.assertEqual(BASE["noise_normalization"], "off")

        def mock(k):
            return dict(clean=k, score=k, flip=0.0, missing=0.003 * k)

        result = choose([1, 2, 3], 0, mock)
        self.assertEqual(result["selected"], 1)
        self.assertFalse(result["fallback"])
        self.assertTrue(choose([2, 3], 0, mock)["fallback"])

    def test_dev_suite_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "dev.json"
            save(source, [dict(comment="phòng", text_label=[])])
            suite = root / "suite"
            build(source, suite, seed=1730, label_field="text_label")
            self.assertEqual(len(validate_suite(suite, source, "dev")), 15)
            (suite / "typo-0.3.json").write_text("[]")
            with self.assertRaises(ValueError):
                validate_suite(suite, source, "dev")

    def test_lock_copied_from_another_machine(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "vnscl"
            run = root / "runs" / "abc-seed-2" / "attempt-0000"
            run.mkdir(parents=True)
            checkpoint = run / "seed_2_text_only_model.pth"
            checkpoint.write_bytes(b"weights")
            path = root / "locked.json"

            def lock(recorded):
                item = dict(seed=2, run=recorded, config={}, checkpoint=file_hash(checkpoint))
                value = dict(experiment={}, models=dict(C4=[item]))
                save(path, dict(lock=value, sha256=digest(value)))
                return path.read_bytes()

            suffix = "runs/abc-seed-2/attempt-0000"
            for recorded in (
                "/no-such-server/out/seed-2/vnscl/" + suffix,
                "Q:\\no-such-pc\\vnscl\\" + suffix.replace("/", "\\"),
                str(run),
            ):
                with self.subTest(recorded):
                    original = lock(recorded)
                    self.assertEqual(locked_c4(path, 2)[0], checkpoint)
                    verify_selection(path, run, 2, {})
                    self.assertEqual(path.read_bytes(), original)
            # A path that does not end in this lock's own runs folder is never guessed.
            for recorded in ("/no-such-server/other/abc-seed-2/attempt-0000", "/x/runs/../vnscl"):
                lock(recorded)
                self.assertFalse(locked_c4(path, 2)[0].is_file())
            lock("/no-such-server/vnscl/" + suffix)
            checkpoint.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_selection(path, run, 2, {})

    def test_full_selection_without_test_and_locked_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            root = data / "out" / "seed-2" / "vnscl"
            args = SimpleNamespace(output_root=data / "out", seed=2, model=data, vncorenlp=data, data_dir=data)
            for split in ("train", "dev"):
                save(data / f"{split}.json", [dict(comment="phòng tốt", text_label=[])])
            exp = Experiment(args)

            def execute(cfg, seed, run, split, suite):
                self.assertEqual(seed, 2)
                if split == "dev":
                    self.assertFalse((data / "test.json").exists())
                    save(run / "run_config.json", dict(cfg, seed=seed, dev_only=True))
                    (run / f"seed_{seed}_text_only_model.pth").write_bytes(b"test")
                    pred = dict.fromkeys(ASPECTS, 0)
                    (run / "dev_predictions.jsonl").write_text(
                        json.dumps(dict(sample_index=0, truth=pred, predictions=pred))
                    )
                save(
                    run / f"{split}_suite.json",
                    dict(
                        summary=dict(
                            clean=0.7, noisy=0.6, drop=0.1, score=0.65, missing=0.02, flip=0.01
                        ),
                        split=split,
                        source_sha256=exp.identity["data"]["dev"],
                        metric_protocol=exp.identity["metric"],
                    ),
                )

            with patch.object(exp, "execute", side_effect=execute):
                with self.assertRaises(FileNotFoundError):
                    exp.test()
                exp.select()
                with self.assertRaises(FileExistsError):
                    exp.select()
                self.assertEqual(len(read(root / "locked.json")["lock"]["models"]), 5)
                (data / "test.json").write_bytes((data / "dev.json").read_bytes())
                with patch.object(exp, "suite", return_value=root):
                    exp.test()
                    with (root / "seeds.csv").open() as f:
                        self.assertEqual(len(list(csv.DictReader(f))), 5)
                    with (root / "summary.csv").open() as f:
                        summary = list(csv.DictReader(f))
                        self.assertEqual(len(summary), 5)
                        self.assertTrue(all(r["clean_std"] == "" for r in summary))
                    doc = read(root / "locked.json")
                    item = doc["lock"]["models"]["C0"][0]
                    verify_selection(root / "locked.json", Path(item["run"]), 2, item["config"])
                    with self.assertRaises(ValueError):
                        verify_selection(root / "locked.json", Path(item["run"]), 1, item["config"])
                    self.assertFalse(read(root / "comparison.json")["clean_above_c0"])
                    doc["lock"]["models"]["C0"][0]["config"]["noise_normalization"] = "rules_v3"
                    save(root / "locked.json", doc)
                    with self.assertRaises(ValueError):
                        exp.test()


@unittest.skipIf(torch is None, "PyTorch required")
class Objectives(unittest.TestCase):
    def test_rates(self):
        import numpy as np
        from vnscl_metrics import retention

        y = np.array([0, 1, 3, 2, 3, 3])
        p = retention(y, np.array([3, 1, 3, 2, 0, 1]), np.array([1, 3, 0, 2, 3, 3]))
        self.assertEqual(p["missing"]["rate"], 1 / 4)
        self.assertEqual(p["flip"]["rate"], 1 / 2)
        self.assertEqual(p["preserved"]["rate"], 1 / 3)
        self.assertIsNone(retention(y, y * 0, y)["flip"]["rate"])

    def test_gradient_and_zero_js(self):
        from consistency_learning import clean_noisy_loss, consistency_weight_at_step
        from torch.nn.functional import cross_entropy

        torch.manual_seed(0)
        a, b = [torch.randn(3, 6, 4, requires_grad=True) for _ in range(2)]
        labels = torch.randint(4, (3, 6))
        m = torch.tensor([1, 1, 0])

        def loss(s, w):
            return clean_noisy_loss(a[s], b[s], labels[s], m[s], weight=w, clean_ce_weight=0.7)[0]

        ce = lambda x: cross_entropy(x.flatten(0, 1), labels.flatten(), reduction="none").view(3, 6)
        expected = torch.where(m[:, None].bool(), 0.7 * ce(a) + 0.3 * ce(b), ce(a)).sum() / 3
        torch.testing.assert_close(loss(slice(None), 0), expected)
        full = torch.autograd.grad(loss(slice(None), 0.5), (a, b))
        partial = torch.autograd.grad(
            (loss(slice(0, 2), 0.5) * 2 + loss(slice(2, 3), 0.5)) / 3, (a, b)
        )
        torch.testing.assert_close(full, partial)
        self.assertEqual(full[1][-1].abs().sum(), 0)
        self.assertEqual([consistency_weight_at_step(1, i, 3) for i in range(4)], [0, 0.5, 1, 1])

    def test_zero_init_and_saturation(self):
        from linguistic_enhancement import LinguisticEnhancement
        from text_only import TextOnlyDataset

        layer = LinguisticEnhancement(3, 8, 0.2, True)
        x = torch.randn(2, 8)
        out = layer(x, torch.randn(2, 3))
        torch.testing.assert_close(x, out)
        out.sum().backward()
        self.assertGreater(layer.projection[-1].bias.grad.abs().sum(), 0)

        def encode(text, **kwargs):
            size = 170 if "không" not in text else 50
            mask = [1] * size + [0] * (170 - size)
            return dict(input_ids=mask, attention_mask=mask)

        data = TextOnlyDataset(
            [dict(comment="không tốt", text_label=[])],
            encode,
            lambda s: s,
            augmenter=NoiseAugmenter(["teencode"], 1, 1, guard=True),
        )
        self.assertTrue(data[0]["token_changed"])
        self.assertTrue(data[0]["rejected_length"])
        self.assertFalse(data[0]["pair_mask"])
