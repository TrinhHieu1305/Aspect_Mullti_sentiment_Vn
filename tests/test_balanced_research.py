"""Exercise the two label spaces, weighted gradients and locked transfer on CPU."""

import csv
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.nn import functional as F

from baseline_data import ASPECTS, POLARITIES
from consistency_learning import aspect_ce, clean_noisy_loss
from phobert_common.config import digest, file_hash
from research_protocol import VERSION
from run_balanced_research import tcva_command, write_metrics
from run_vnscl_c0_c4 import BASE, candidates, flags
from TCVA_losses import loss_policy
from TCVA_model import Content2Model, transfer_text_checkpoint
from text_only import TextOnlyClassifier
from vnscl_metrics import read, save


class BalancedTests(unittest.TestCase):
    def test_official_runner_only_schedules_full_and_separates_reports(self):
        import run_balanced_research as runner

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "out"
            for split in ("train", "dev", "test"):
                save(root / f"{split}.json", [])
            sha = file_hash(root / "test.json")
            detail = dict.fromkeys(("precision", "recall", "f1"), [0.25] * 4)
            record = dict(
                split="test",
                source_sha256=sha,
                metric_protocol=VERSION,
                precision_score=0.25,
                recall_score=0.25,
                f_score=0.25,
                aspects=dict.fromkeys(ASPECTS, [0.25] * 3),
                class_details=dict.fromkeys(ASPECTS, detail),
            )

            def execute(cmd, check):
                self.assertTrue(check)
                dst = Path(
                    cmd[
                        cmd.index("--output_root" if "--output_root" in cmd else "--output_dir") + 1
                    ]
                )
                seed = int(cmd[cmd.index("--seed") + 1])
                if "--output_root" in cmd:
                    dst = dst / f"seed-{seed}" / "vnscl"
                    if (dst / "locked.json").is_file():
                        return
                    dst.mkdir(parents=True)
                    exp = dict(seed=seed, metric=VERSION, data=dict(train=sha, dev=sha))
                    save(dst / "experiment.json", exp)
                    lock = dict(experiment=exp, models={})
                    for stage in range(5):
                        run = dst / f"C{stage}-{seed}"
                        run.mkdir()
                        save(
                            run / "test_suite.json",
                            dict(record, label_field="text_label", clean=record,
                                 summary=dict(clean=0.25, noisy=0.2, drop=0.05, missing=0, flip=0)),
                        )
                        checkpoint = run / f"seed_{seed}_text_only_model.pth"
                        checkpoint.write_bytes(bytes([seed]))
                        loss = "weighted_ce" if stage >= 3 else "ce"
                        lock["models"][f"C{stage}"] = [
                            dict(seed=seed, run=str(run), checkpoint=file_hash(checkpoint),
                                 config=dict(sentiment_loss=loss))
                        ]
                    save(dst / "locked.json", dict(lock=lock, sha256=digest(lock)))
                    return
                self.assertTrue(cmd[1].endswith("run_TCVA.py"))
                self.assertEqual(dst.name, "TCVA_full")
                for flag in ("--stress", "--support", "--disable_image", "--disable_roi"):
                    self.assertNotIn(flag, cmd)
                self.assertEqual(dst.parent.name, f"seed-{seed}")
                dst.mkdir(parents=True)
                item = runner.locked_c4(Path(cmd[cmd.index("--c4_lock") + 1]), seed)[1]
                save(
                    dst / "text_transfer.json",
                    dict(sha256=item["checkpoint"], classifier_transfer="fresh_target_head"),
                )
                save(
                    dst / "run_config.json",
                    dict(
                        seed=seed,
                        variant="F5",
                        aspect_attention=True,
                        sentiment_loss="weighted_ce",
                        cross_label_transfer=True,
                        label_field="text_img_label",
                        epochs=8,
                    ),
                )
                save(
                    dst / "evaluation-full-none.json",
                    dict(
                        record,
                        label_field="text_img_label",
                        support="full",
                        stress="none",
                        f_score=0.1 * seed,
                    ),
                )

            argv = [
                "run_balanced_research.py",
                "--data_dir",
                folder,
                "--image_dir",
                folder,
                "--vncorenlp",
                folder,
                "--model",
                folder,
                "--output_root",
                str(out),
            ]
            with (
                patch("sys.argv", argv),
                patch.object(runner, "preflight", return_value=dict(errors=[])),
                patch.object(runner.subprocess, "run", side_effect=execute) as launch,
            ):
                with self.assertRaises(SystemExit):
                    runner.main()
                with patch("sys.argv", argv + ["--stage", "tcva", "--seed", "2"]):
                    with self.assertRaises(FileNotFoundError):
                        runner.main()
                launch.assert_not_called()
                for index, seed in enumerate((3, 2, 0, 1)):
                    with patch("sys.argv", argv + ["--stage", "all", "--seed", str(seed)]):
                        runner.main()
                    self.assertEqual(launch.call_count, 2 * (index + 1))
                    self.assertEqual(
                        [Path(c.args[0][1]).name for c in launch.call_args_list[-2:]],
                        ["run_vnscl_c0_c4.py", "run_TCVA.py"],
                    )
                    for call in launch.call_args_list[-2:]:
                        cmd = call.args[0]
                        self.assertEqual(cmd[cmd.index("--seed") + 1], str(seed))
                    run = out / f"seed-{seed}"
                    with (run / "TCVA_full" / "clean_metrics.csv").open() as stream:
                        metrics = list(csv.DictReader(stream))
                    self.assertEqual(len(metrics), 35)
                    self.assertEqual(
                        {(r["aspect"], r["sentiment"]) for r in metrics},
                        {(a, s) for a in [*ASPECTS, "all"] for s in [*POLARITIES, "all"]},
                    )
                    with (run / "vnscl" / "clean_metrics.csv").open() as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), 175)
                    row = metrics[0]
                    self.assertEqual(row["f1_std"], "")
                    self.assertAlmostEqual(float(row[f"f1_seed_{seed}"]), 0.1 * seed)
                    if index == 0:
                        self.assertFalse((out / "seed-0").exists())
                        with patch("sys.argv", argv + ["--stage", "summarize"]):
                            with self.assertRaises(FileNotFoundError):
                                runner.main()
                        self.assertFalse((out / "summary").exists())
                # Rerunning both stages rechecks VN_SCL and reuses the completed TCVA.
                with patch("sys.argv", argv + ["--seed", "3"]):
                    runner.main()
                self.assertEqual(launch.call_count, 9)
                self.assertTrue(launch.call_args.args[0][1].endswith("run_vnscl_c0_c4.py"))
                with patch("sys.argv", argv + ["--stage", "tcva", "--seed", "3"]):
                    runner.main()
                argv.extend(["--stage", "summarize"])
                runner.main()
                self.assertEqual(launch.call_count, 9)
                with self.assertRaises(ValueError):
                    runner.validate_selection(out / "seed-0", root, 1)
            out = out / "summary"
            self.assertEqual(set(read(out / "selected_configs.json")), {"0", "1", "2"})
            for subdir, label, count in (
                ("vnscl", "text_label", 175),
                ("TCVA_full", "text_img_label", 35),
            ):
                with (out / subdir / "clean_metrics.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), count)
                self.assertEqual({r["label_field"] for r in rows}, {label})
            self.assertAlmostEqual(float(rows[0]["f1_mean"]), 0.1)
            self.assertAlmostEqual(float(rows[0]["f1_std"]), 0.1)

    def test_seed_3_stops_on_failure_and_preserves_incomplete_tcva(self):
        import run_balanced_research as runner

        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            root = data / "seed-3"
            text = root / "vnscl"
            text.mkdir(parents=True)
            for split in ("train", "dev", "test"):
                save(data / f"{split}.json", [])
            sha = file_hash(data / "train.json")
            checkpoint = text / "seed_3_text_only_model.pth"
            checkpoint.write_bytes(b"selected C4")
            item = dict(seed=3, run=str(text), checkpoint=file_hash(checkpoint))
            exp = dict(seed=3, metric=VERSION, data=dict(train=sha, dev=sha))
            lock = dict(experiment=exp, models=dict(C4=[item]))
            save(text / "locked.json", dict(lock=lock, sha256=digest(lock)))
            argv = ["run_balanced_research.py", "--seed", "3"]
            for flag in ("data_dir", "image_dir", "model", "vncorenlp", "output_root"):
                argv.extend(["--" + flag, folder])
            with (
                patch("sys.argv", argv),
                patch.object(
                    runner.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "vnscl")
                ) as launch,
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    runner.main()
                launch.assert_called_once()

            with (
                patch("sys.argv", argv + ["--stage", "tcva"]),
                patch.object(runner.subprocess, "run") as launch,
                patch.object(runner, "preflight") as preflight,
            ):
                checkpoint.unlink()
                with self.assertRaisesRegex(ValueError, "Missing or changed C4"):
                    runner.main()
                checkpoint.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Missing or changed C4"):
                    runner.main()
                checkpoint.write_bytes(b"selected C4")
                run = root / "TCVA_full"
                run.mkdir()
                partial = run / "train.log"
                partial.write_text("unfinished")
                with (
                    patch.object(runner, "text_results", return_value=({}, [])),
                    patch.object(runner, "write_metrics"),
                    self.assertRaisesRegex(FileExistsError, "Incomplete TCVA_full"),
                ):
                    runner.main()
                self.assertEqual(partial.read_text(), "unfinished")
                launch.assert_not_called()
                preflight.assert_not_called()

    def test_weight_table_and_microbatch_gradients(self):
        counts = {a: {0: 12 - i, 1: 1 + i, 2: 2, 3: 5} for i, a in enumerate(ASPECTS)}
        counts["Location"] = {0: 13, 2: 2, 3: 5}
        policy = loss_policy(dict(class_counts=counts), "weighted_ce")
        weights = torch.tensor(policy["class_weights"])
        self.assertEqual(weights.shape, (6, 4))
        self.assertEqual(weights[0, 1], 0)
        for row, counts in zip(weights, policy["train_counts"]):
            mass = row * torch.tensor(counts)
            self.assertAlmostEqual(mass.sum().item(), 20, places=5)
            self.assertAlmostEqual(mass[mass > 0].std().item(), 0, places=5)
        torch.manual_seed(6)
        a, b = [torch.randn(3, 6, 4, requires_grad=True) for _ in range(2)]
        y = torch.randint(4, (3, 6))
        y[:, 0] = 2
        mask = torch.tensor([True, True, False])
        scale = weights[torch.arange(6), y]
        clean, noisy = [F.cross_entropy(z.transpose(1, 2), y, reduction="none") for z in (a, b)]
        torch.testing.assert_close(aspect_ce(a, y), clean)
        torch.testing.assert_close(aspect_ce(a, y, weights), clean * scale)

        def loss(s):
            return clean_noisy_loss(
                a[s], b[s], y[s], mask[s], clean_ce_weight=0.6, class_weights=weights
            )

        value, terms = loss(slice(None))
        expected = torch.where(mask[:, None], 0.6 * clean + 0.4 * noisy, clean)
        torch.testing.assert_close(terms["classification"], (expected * scale).sum() / 3)
        torch.testing.assert_close(
            terms["consistency"], clean_noisy_loss(a, b, y, mask)[1]["consistency"]
        )
        gradients = torch.autograd.grad(value, (a, b))
        split = (2 * loss(slice(2))[0] + loss(slice(2, 3))[0]) / 3
        torch.testing.assert_close(gradients, torch.autograd.grad(split, (a, b)))
        self.assertEqual(gradients[1][-1].abs().sum(), 0)

    def test_official_selection(self):
        cfg = BASE
        for stage in ("C1", "C2", "C3_noise", "C3", "C4_js", "C4"):
            options = candidates(stage, cfg)
            for opt in options:
                self.assertEqual(opt["label_field"], "text_label")
                self.assertEqual(
                    opt["sentiment_loss"], "ce" if stage in ("C1", "C2") else "weighted_ce"
                )
            cfg = options[0]
        self.assertGreater(cfg["consistency_weight"], 0)
        self.assertEqual(BASE["sentiment_loss"], "ce")

    def test_locked_transfer_train_and_reload(self):
        for seed in (0, 1, 2, 3):
            with self.subTest(seed=seed):
                self._train_and_reload(seed)

    def _train_and_reload(self, seed):
        import run_text_only as text
        import run_TCVA as tcva

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=16, hidden_dropout_prob=0.0)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(64, 16)

            def forward(self, input_ids, attention_mask):
                hidden = self.embedding(input_ids)
                return SimpleNamespace(last_hidden_state=hidden + hidden.mean(1, keepdim=True))

        class Tokenizer:
            def __call__(self, text, **kwargs):
                ids = [ord(c) % 64 for c in text]
                return dict(
                    input_ids=ids + [0] * (170 - len(ids)),
                    attention_mask=[1] * len(ids) + [0] * (170 - len(ids)),
                )

            def save_pretrained(self, path):
                Path(path).mkdir()

        class Processor:
            def __call__(self, text):
                return text

            normalize_text = segment_surface = __call__

        class CNN(torch.nn.Module):
            def forward(self, x):
                return x.new_ones(len(x), 2048)

        class ImageCNN(CNN):
            def forward(self, x):
                return super().forward(x)[:, :, None, None].expand(-1, -1, 7, 7)

        def build(*args, **kwargs):
            self.assertEqual(kwargs["normalization_profile"], "extended")
            meta = dict(
                noise_normalization=dict(profile="extended"),
                segmentation_transport="protect-nonbmp-v1",
            )
            return Tokenizer(), Processor(), dict(preprocessing=meta)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(
                output_root=root, model=root, vncorenlp=root, image_dir=root, data_dir=root
            )
            source = root / f"seed-{seed}" / "vnscl" / "run"
            target = root / f"seed-{seed}" / "TCVA_full"
            Image.new("RGB", (24, 24), "red").save(root / "photo.png")
            (root / "roi_data.csv").write_text("file_name,x1,x2,y1,y2\nphoto,1,15,1,15\n")
            rows = [
                dict(
                    comment="không đẹp",
                    text_label=["Room#Negative"],
                    text_img_label=["Room#Positive"],
                    list_img=["photo.png"],
                ),
                dict(
                    comment="phòng tốt",
                    text_label=[],
                    text_img_label=["Room#Positive"],
                    list_img=["photo.png"],
                ),
            ]
            for split in ("train", "dev", "test"):
                save(root / f"{split}.json", rows)
            cfg = dict(
                BASE,
                noise_normalization="rules_v3",
                normalization_profile="extended",
                linguistic_features=True,
                feature_residual_limit=0.1,
                zero_init_feature_residual=True,
                consistency_learning=True,
                consistency_weight=1.0,
                noise_probability=1.0,
                noise_severity=1.0,
                noise_kinds=["diacritics"],
                sentiment_loss="weighted_ce",
                train_batch_size=2,
                gradient_accumulation_steps=2,
                num_train_epochs=1,
            )
            argv = [
                "run_text_only.py",
                "--no_cuda",
                "--do_train",
                "--dev_only",
                "--seed", str(seed),
                "--data_dir",
                folder,
                "--output_dir",
                str(source),
                "--vncorenlp_dir",
                folder,
                "--pretrained_model",
                folder,
                *flags(cfg),
            ]
            with (
                patch("sys.argv", argv),
                patch.object(text, "build_phobert_text", side_effect=build),
                patch.object(
                    text,
                    "TextOnlyClassifier",
                    side_effect=lambda *a, **kw: TextOnlyClassifier(encoder=Encoder(), **kw),
                ),
            ):
                text.main()
            self.assertFalse((source / "test_results.json").exists())
            self.assertNotIn("TEST", (source / "train.log").read_text(encoding="utf-8"))
            path = source / f"seed_{seed}_text_only_model.pth"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(
                ckpt["training_config"]["sentiment_objective"]["train_counts"][2], [1, 1, 0, 0]
            )
            item = dict(seed=seed, config=cfg, checkpoint=file_hash(path), run=str(source))
            fingerprints = ckpt["data_fingerprints"]
            lock = dict(models=dict(C4=[item]), experiment=dict(data=fingerprints, metric=VERSION))
            lockfile = source.parent / "locked.json"
            save(lockfile, dict(lock=lock, sha256=digest(lock)))
            meta = ckpt["text_metadata"]
            model = Content2Model(
                None, encoder=Encoder(), feature_config=meta["linguistic_features"]
            )
            before = model.classifier.weight.detach().clone()
            params = dict(
                expected_protocol=VERSION,
                expected_data_fingerprints=dict(fingerprints, test="unused"),
                cross_label_transfer=True,
                c4_lock=lockfile,
                expected_seed=seed,
            )
            for invalid in [
                dict(expected_seed=(seed + 1) % 4),
                dict(c4_lock=None),
                dict(expected_data_fingerprints=dict(fingerprints, dev="wrong")),
            ]:
                with self.assertRaises(ValueError):
                    transfer_text_checkpoint(
                        model, path, meta, "text_img_label", **{**params, **invalid}
                    )
            transfer_text_checkpoint(model, path, meta, "text_img_label", **params)
            torch.testing.assert_close(model.classifier.weight, before)
            self.assertEqual(model.enhancement.residual_limit, 0.1)
            for key, value in ckpt["model_state_dict"].items():
                if not key.startswith("classifier."):
                    torch.testing.assert_close(model.state_dict()[key], value)

            command = tcva_command(args, seed)[1:]
            self.assertEqual(command[command.index("--epochs") + 1], "8")
            command[command.index("--epochs") + 1] = "1"
            command.extend(["--no_cuda", "--num_imgs", "1", "--num_rois", "1"])
            with (
                patch.object(tcva, "build_phobert_text", side_effect=build),
                patch.object(
                    tcva,
                    "Content2Model",
                    side_effect=lambda *a, **kw: Content2Model(*a, encoder=Encoder(), **kw),
                ),
                patch.object(tcva, "build_cnns", return_value=(ImageCNN(), CNN())),
            ):
                with patch("sys.argv", command):
                    tcva.main()
                with patch(
                    "sys.argv",
                    ["run_TCVA.py", "--output_dir", str(target), "--evaluate_only", "--no_cuda"],
                ):
                    tcva.main()
            contract = read(target / "text_metadata.json")
            self.assertEqual(contract["sentiment_objective"]["train_counts"][2], [0, 0, 0, 2])
            for name in ("dev_predictions.json", "evaluation-full-none-predictions.json"):
                self.assertEqual([r["truth"]["Room"] for r in read(target / name)], [3, 3])
            result = read(target / "evaluation-full-none.json")
            self.assertEqual(read(target / "test_results.json")["f_score"], result["f_score"])
            for folder in (source, target):
                log = (folder / "train.log").read_text(encoding="utf-8")
                dev = read(folder / "dev_results.jsonl")
                self.assertEqual(dev["best_epoch"], 0)
                self.assertIn(f"Best dev F1 = {dev['f_score']:.6f}", log)
                self.assertNotIn(b"\r", (folder / "train.log").read_bytes())
                aspects = ["Location", "Facilities", "Service", "Public_area", "Room", "Food"]
                offsets = [log.index("\n" + name + " ") for name in aspects]
                self.assertEqual(offsets, sorted(offsets))
                with (folder / "epoch_metrics.csv").open(encoding="utf-8") as stream:
                    row = next(csv.DictReader(stream))
                for key in ("train_loss", "eval_loss", "precision_score", "recall_score", "f_score"):
                    self.assertEqual(float(row[key]), dev[key])
                    self.assertIn(f"{dev[key]:.6f}", log)
            self.assertEqual(result["label_field"], "text_img_label")
            output = root / "metrics.csv"
            write_metrics(output, {"TCVA_full": dict.fromkeys(range(3), result)}, "text_img_label")
            with output.open() as stream:
                metrics = list(csv.DictReader(stream))
            self.assertEqual(len(metrics), 35)
            self.assertAlmostEqual(float(metrics[0]["f1_mean"]), result["f_score"])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                transfer_text_checkpoint(model, path, meta, "text_img_label", **params)
