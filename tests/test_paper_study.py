import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import run_paper_study as study
from paper_report import paired, score, validate_eval
from baseline_data import ASPECTS
from research_protocol import VERSION
from run_vnscl_c0_c4 import BASE
from phobert_common.config import digest
from vnscl_metrics import read, save


class PaperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.args = SimpleNamespace(
            **dict.fromkeys(
                ("paper", "data_dir", "model", "xlmr", "image_dir", "output_root", "vncorenlp"),
                root,
            )
        )

    def test_matrix(self):
        self.assertEqual(study.SEEDS, (0, 1, 2))
        self.assertEqual(3 * (len(study.models(False)) + len(study.CONTROLS)), 36)
        self.assertEqual(len(study.STRESS), 5)
        for name in [*study.models(True), *study.CANDIDATES]:
            cmd = study.command(self.args, name, 2, self.args.paper / name)
            self.assertIn("text_img_label", cmd)
            if name in study.FCMF:
                self.assertIn("--fixed_four", cmd)
                continue
            self.assertEqual("--c4_lock" in cmd, name != "F0")
            self.assertEqual("--cross_label_transfer" in cmd, name != "F0")
            if name != "F0":
                self.assertIn(str(self.args.paper / "seed-2/vnscl/locked.json"), cmd)
            if name in ("F0", "F1"):
                self.assertNotIn("--aspect_attention", cmd)
            if name == "TCVA_text_only":
                self.assertTrue({"--disable_roi", "--disable_image"}.issubset(cmd))

    def test_chosen_loss_reaches_every_tcva_model(self):
        for loss in study.LOSSES:
            names = study.models(True, loss)
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(study.candidate("F5", loss), f"TCVA_full_{loss}")
            self.assertEqual(study.candidate("TCVA_text_only", loss), f"TCVA_text_only_{loss}")
            self.assertNotIn(f"TCVA_full_{loss}", names)
            for name in names:
                cmd = study.command(self.args, name, 0, self.args.paper / name, loss)
                if name not in study.FCMF and name not in study.CANDIDATES:
                    self.assertEqual(cmd[cmd.index("--sentiment_loss") + 1], loss)
                self.assertEqual("--skip_test" in cmd, name in study.CANDIDATES)

    def test_only_loss_changes(self):
        clean = dict(BASE, linguistic_features=True)
        pairs = dict(
            clean, consistency_learning=True, guard_pairs=True, sentiment_loss="weighted_ce"
        )
        lock = dict(models=dict(C2=[dict(config=clean)], C3=[dict(config=pairs)]))
        extra = study.controls(lock)
        self.assertEqual(extra["paired_ce"], dict(pairs, sentiment_loss="ce"))
        self.assertEqual(extra["clean_weighted"], dict(clean, sentiment_loss="weighted_ce"))
        pairs["consistency_weight"] = 1
        with self.assertRaises(ValueError):
            study.controls(lock)

    def test_fixed_four_and_alignment(self):
        gold = dict.fromkeys(ASPECTS, 0)
        row = dict(sample_index=0, truth=gold, predictions=gold)
        self.assertEqual(score([row], [gold])["f_score"], 0.25)
        with self.assertRaises(ValueError):
            score([dict(row, sample_index=1)], [gold])

    def test_paired_missing_seed(self):
        rows = [
            dict(comparison="a", aspect="all", metric="F1_drop", seed=s, value=s - 1)
            for s in study.SEEDS
        ]
        self.assertEqual(list(paired(rows, study.SEEDS))[0]["std"], 1)
        for bad in [rows[:2], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                list(paired(bad, study.SEEDS))

    def test_stress_must_match_checkpoint_epoch(self):
        root = self.args.paper
        save(root / "run_config.json", dict(seed=1, variant="F5", label_field="text_img_label"))
        save(
            root / "data_audit.json",
            dict(splits={"test": {"sha256": "abc"}}, label_field="text_img_label"),
        )
        save(root / "evaluation-full-none.json", dict(epoch=3))
        save(
            root / "evaluation-full-zero.json",
            dict(
                epoch=1,
                label_field="text_img_label",
                variant="F5",
                split="test",
                checkpoint_selection="best_dev",
                source_sha256="abc",
                support="full",
                stress="zero",
                metric_protocol=VERSION,
            ),
        )
        with self.assertRaises(ValueError):
            validate_eval(root, {"test": "abc"}, 1, "full", "zero")

    def test_reuse_and_reject_changed_data(self):
        def process(cmd, **kwargs):
            root = Path(cmd[cmd.index("--output_dir") + 1])
            root.mkdir()
            for name in (
                "test_predictions.jsonl",
                "run_config.json",
                "seed_0_fcmf_model.pth",
                "seed_0_resimg_model.pth",
                "seed_0_resroi_model.pth",
            ):
                (root / name).write_text("fixture")

        with patch.object(study.subprocess, "run", side_effect=process) as runner:
            study.train(self.args, "XLMR_FCMF", 0, {"train": "a"})
            study.train(self.args, "XLMR_FCMF", 0, {"train": "a"})
            self.assertEqual(runner.call_count, 1)
            with self.assertRaises(ValueError):
                study.train(self.args, "XLMR_FCMF", 0, {"train": "b"})

    def test_stress_reuse_requires_same_checkpoint(self):
        run = self.args.paper / "seed-0/TCVA_full"
        run.mkdir(parents=True)
        for name in (
            "best_model.pth",
            "cnn_states.pth",
            "run_config.json",
            "evaluation-full-none.json",
        ):
            (run / name).write_text("fixture")

        def evaluate(cmd, **kwargs):
            support = cmd[cmd.index("--support") + 1]
            stress = cmd[cmd.index("--stress") + 1]
            self.assertIn("--evaluate_only", cmd)
            for suffix in (".json", "-predictions.json"):
                (run / f"evaluation-{support}-{stress}{suffix}").write_text("fixture")

        with patch.object(study, "tcva_result"), patch.object(study, "validate_eval"), patch.object(
            study.subprocess, "run", side_effect=evaluate
        ) as runner:
            study.evaluate(self.args, 0, {"test": "test"})
            study.evaluate(self.args, 0, {"test": "test"})
            self.assertEqual(runner.call_count, 5)
            (run / "best_model.pth").write_text("new")
            study.evaluate(self.args, 0, {"test": "test"})
            self.assertEqual(runner.call_count, 10)


class LossSelectionTests(unittest.TestCase):
    """Run the real stages with a fake trainer that records when test is scored."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for split in ("train", "dev", "test"):
            (self.root / f"{split}.json").write_text(split)
        self.hashes = {k: study.file_hash(self.root / f"{k}.json") for k in ("train", "dev", "test")}
        self.f1 = dict(ce=0.7, weighted_ce=0.72, focal=0.75)
        self.calls = []
        self.commands = []
        for seed in study.SEEDS:
            base = self.root / f"balanced/seed-{seed}"
            lock = dict(models=dict(C4=[dict(seed=seed, checkpoint=f"c4-{seed}")]))
            (base / "vnscl").mkdir(parents=True)
            save(base / "vnscl/locked.json", dict(lock=lock, sha256=digest(lock)))
            self.write_run(base / "TCVA_full", seed, "weighted_ce", False)
            self.write_test(base / "TCVA_full")
        for target, kwargs in (
            ("validate_selection", {}),
            ("text_results", {}),
            ("tcva_result", {}),
            ("validate_eval", {}),
        ):
            patcher = patch.object(study, target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(study.subprocess, "run", side_effect=self.process)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_run(self, run, seed, loss, text_only, **changes):
        run.mkdir(parents=True)
        cfg = dict(
            seed=seed,
            label_field="text_img_label",
            sentiment_loss=loss,
            variant="F5",
            epochs=8,
            aspect_attention=True,
            disable_image=text_only,
            disable_roi=text_only,
            learning_rate=3e-5,
            output_dir=str(run),
        )
        save(run / "run_config.json", {**cfg, **changes})
        splits = {k: dict(sha256=v) for k, v in self.hashes.items()}
        save(run / "data_audit.json", dict(label_field="text_img_label", splits=splits))
        save(run / "text_transfer.json", dict(sha256=f"c4-{seed}"))
        rows = [
            dict(split="dev", metric_protocol=VERSION, epoch=i, f_score=self.f1[loss] - (i != 4) / 10)
            for i in range(8)
        ]
        (run / "dev_results.jsonl").write_text("\n".join(map(json.dumps, rows)))
        for name in ("best_model.pth", "cnn_states.pth", "dev_predictions.json"):
            (run / name).write_text(f"{run}")

    def write_test(self, run, support="full", stress="none"):
        for name in study.evaluation(support, stress):
            (run / name).write_text("{}")

    def process(self, cmd, **kwargs):
        self.commands.append(cmd)
        run = Path(cmd[cmd.index("--output_dir") + 1])
        testing = "--skip_test" not in cmd
        if testing:
            self.assertTrue((self.root / "paper/loss_selection.json").exists() or self.fixed)
        self.calls.append(("test" if testing else "train", run))
        if "--evaluate_only" in cmd:
            option = lambda k, d: cmd[cmd.index(k) + 1] if k in cmd else d
            self.write_test(run, option("--support", "full"), option("--stress", "none"))
            return
        if "--sentiment_loss" not in cmd:  # FCMF baselines
            run.mkdir(parents=True)
            seed = cmd[cmd.index("--seed") + 1]
            models = [f"seed_{seed}_{x}_model.pth" for x in ("fcmf", "resimg", "resroi")]
            for name in ("run_config.json", "test_predictions.jsonl", *models):
                (run / name).write_text("fixture")
            return
        loss = cmd[cmd.index("--sentiment_loss") + 1]
        self.write_run(run, int(cmd[cmd.index("--seed") + 1]), loss, "--disable_image" in cmd)
        if testing:
            self.write_test(run)

    fixed = False

    def main(self, *args):
        paths = dict(data_dir=".", output_root="balanced", paper="paper")
        flags = [x for k, v in paths.items() for x in (f"--{k}", str(self.root / v))]
        output = StringIO()
        with patch.object(sys, "argv", ["run_paper_study.py", *args, *flags]), redirect_stdout(output):
            study.main()
        return output.getvalue()

    def test_selects_on_dev_then_scores_test(self):
        with self.assertRaisesRegex(FileNotFoundError, "select first"):
            self.main("train", "--only", "TCVA_text_only")
        self.assertIn("Loss not chosen yet", self.main("select", "--seed", "0"))
        self.assertFalse((self.root / "paper/loss_selection.json").exists())
        self.main("select")
        self.assertEqual([kind for kind, _ in self.calls], ["train"] * 15)
        lock = read(self.root / "paper/loss_selection.json")["lock"]
        self.assertEqual(lock["loss"], "focal")
        self.assertEqual(len(lock["runs"]), 18)
        self.assertEqual({r["epoch"] for r in lock["runs"]}, {4})
        self.assertEqual(lock["test_already_scored"], ["TCVA_full_weighted_ce"])

        self.main("select")
        self.assertEqual(len(self.calls), 15)
        self.main("train", "--only", "TCVA_text_only")
        self.main("train", "--only", "TCVA_text_only")
        scored = self.calls[15:]
        self.assertEqual(len(scored), 3)
        self.assertTrue(all(k == "test" and "TCVA_text_only_focal" in str(r) for k, r in scored))
        self.main("train", "--only", "F4", "--seed", "1")
        cfg = read(self.calls[-1][1] / "run_config.json")
        self.assertEqual(cfg["sentiment_loss"], "focal")
        self.main("evaluate", "--seed", "0")
        self.assertTrue(all("TCVA_full_focal" in str(r) for _, r in self.calls[-6:]))
        self.main("evaluate", "--seed", "0")
        self.assertEqual(len(self.calls), 15 + 3 + 1 + 6)

    def test_full_pipeline_reports_verified_runs(self):
        found = {}

        def report(a, hashes, seeds, names, controls, stress, locate, encoders):
            for name in [*names, "F5"]:
                for seed in seeds:
                    found[name, seed] = locate(name, seed)[0]
            changed = found["TCVA_text_only", 1] / study.evaluation()[0]
            changed.write_text("changed")
            with self.assertRaises(ValueError):
                locate("TCVA_text_only", 1)

        with patch.multiple(
            study,
            audit=lambda *args: {"noise": "ok"},
            aggregate=lambda a: None,
            controls=lambda lock: {},
            train_controls=lambda *args: None,
            report=report,
        ):
            self.main("all", "--extended")
        self.assertEqual(sum("--evaluate_only" not in cmd for cmd in self.commands), 63 - 6)
        self.assertEqual(len(found), 3 * (len(study.models(True, "focal")) + 1))
        self.assertIn("TCVA_full_focal", str(found["F5", 0]))
        self.assertIn("TCVA_text_only_focal", str(found["TCVA_text_only", 0]))
        self.assertIn("balanced", str(found["TCVA_full_weighted_ce", 0]))

    def test_plan_counts_match_training(self):
        self.assertEqual(json.loads(self.main("plan"))["train_count"], 48)
        self.assertEqual(json.loads(self.main("plan", "--fixed_loss"))["train_count"], 36)
        for flags in (["--extended"], ["--extended", "--fixed_loss"]):
            self.assertEqual(json.loads(self.main("plan", *flags))["train_count"], 63)
        self.main("select")
        plan = json.loads(self.main("plan", "--extended"))
        self.assertEqual((plan["loss"], plan["train_count"]), ("focal", 63))

    def test_fixed_loss_reuses_balanced_f5(self):
        self.fixed = True
        self.main("train", "--fixed_loss", "--only", "TCVA_text_only", "--seed", "0")
        self.assertEqual([k for k, _ in self.calls], ["train", "test"])
        self.main("evaluate", "--fixed_loss", "--seed", "0")
        self.assertEqual({r.name for _, r in self.calls[2:]}, {"TCVA_full"})
        # Its test score is already known, so this folder can no longer choose a loss.
        with self.assertRaisesRegex(ValueError, "before selection"):
            self.main("select")

    def test_rejects_changes_after_selection(self):
        self.main("select")
        with self.assertRaisesRegex(ValueError, "already chose"):
            self.main("train", "--fixed_loss", "--only", "F4")
        run = study.candidate_run(SimpleNamespace(paper=self.root / "paper"), "TCVA_full_ce", 2)
        (run / "best_model.pth").write_text("changed")
        for stage in ("select", "train", "evaluate"):
            with self.assertRaises(ValueError):
                self.main(stage)

    def test_rejects_unmatched_candidate(self):
        original = self.write_run

        def changed(run, seed, loss, text_only):
            original(run, seed, loss, text_only, learning_rate=1e-5 if loss == "ce" else 3e-5)

        with patch.object(self, "write_run", side_effect=changed):
            with self.assertRaises(ValueError):
                self.main("select")
        self.assertFalse((self.root / "paper/loss_selection.json").exists())
