"""CPU checks for severity sweep planning, frozen data and task lifecycle."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_VN_SCL_noise_sweep as sweep
from phobert_common.config import file_hash


class SweepTests(unittest.TestCase):
    def args(self, root):
        return SimpleNamespace(
            data_dir=str(root),
            model="model",
            vncorenlp="java",
            output_root=str(root / "output"),
            seeds=[0, 1, 2],
            epochs=8,
            resume=False,
        )

    def test_full_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            args = self.args(Path(folder))
            tasks = sweep.plan(args)
            trains = [t for t in tasks if t["stage"] == "train"]
            self.assertEqual(sweep.LEVELS, (0, 10, 30, 50, 100))
            self.assertEqual(len(trains), 15)
            self.assertEqual(
                {(t["level"], t["seed"]) for t in trains},
                {(level, seed) for level in sweep.LEVELS for seed in args.seeds},
            )
            self.assertEqual(len(tasks), 90)
            self.assertEqual(len({t["run"] for t in trains}), 15)
            for task in trains:
                command = task["command"]
                self.assertEqual(command[command.index("--noise_probability") + 1], "1.0")
                self.assertEqual(
                    float(command[command.index("--noise_severity") + 1]), task["level"] / 100
                )
                self.assertIn("--linguistic_features", command)
                self.assertEqual("--consistency_learning" in command, task["level"] > 0)
                self.assertEqual(
                    command[
                        command.index("--noise_kinds") + 1 : command.index("--num_train_epochs")
                    ],
                    list(sweep.KINDS),
                )
            self.assertFalse(Path(args.output_root).exists())

    def test_profile_is_opt_in(self):
        args = self.args(Path("unused"))
        default = sweep.plan(args)
        self.assertFalse(any("--normalization_profile" in t["command"] for t in default))
        args.normalization_profile = "full"
        self.assertEqual(sweep.plan(args), default)
        args.normalization_profile = "robust_v3"
        for task in sweep.plan(args):
            command = task["command"]
            self.assertEqual(command[command.index("--normalization_profile") + 1], "robust_v3")

    def test_suite_reproducible_and_labels_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "test.json"
            records = [
                dict(comment="Khách sạn rất đẹp, nhân viên cũng được!", text_label=[1, 2], extra=i)
                for i in range(20)
            ]
            sweep.write_json(source, records)
            first = sweep.build_suite(source, root / "a")
            second = sweep.build_suite(source, root / "b")
            self.assertEqual(first, second)
            self.assertEqual([c["level"] for c in first["cases"]], [0, 10, 30, 50, 100])
            self.assertEqual(first["cases"][0]["changed_count"], 0)
            self.assertEqual(
                json.loads((root / "a/mixed-000.json").read_text(encoding="utf-8")), records
            )
            for case in first["cases"]:
                rows = json.loads((root / "a" / case["file"]).read_text(encoding="utf-8"))
                self.assertEqual(len(rows), len(records))
                for old, new in zip(records, rows):
                    self.assertEqual(
                        {k: v for k, v in old.items() if k != "comment"},
                        {k: v for k, v in new.items() if k != "comment"},
                    )

    def test_summary_mean_std_and_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tasks = []
            for seed, score in ((0, 0.6), (1, 0.8)):
                run = root / str(seed)
                run.mkdir()
                record = dict(
                    precision_score=score,
                    recall_score=score,
                    f_score=score,
                    aspects={"Food": [score] * 3},
                )
                path = run / "test_results.json"
                sweep.write_json(path, record)
                tasks.append(
                    dict(
                        id=str(seed),
                        status="complete",
                        stage="train",
                        run=str(run),
                        condition="clean",
                        level=10,
                        seed=seed,
                        artifacts={str(path): file_hash(path)},
                    )
                )
                noisy = run / "test-noisy-abcdef123456.json"
                sweep.write_json(
                    noisy,
                    dict(
                        precision_score=score - 0.1,
                        recall_score=score - 0.1,
                        f_score=score - 0.1,
                        aspects={"Food": [score - 0.1] * 3},
                    ),
                )
                tasks.append(
                    dict(
                        id="noisy-" + str(seed),
                        status="complete",
                        stage="evaluate",
                        test_level=10,
                        run=str(run),
                        condition="noise-010",
                        level=10,
                        seed=seed,
                        artifacts={str(noisy): file_hash(noisy)},
                    )
                )
            tasks.append(dict(id="missing", status="failed", error="test failure"))
            suite = {"cases": [{"level": 10, "sha256": "abcdef1234560000"}]}
            report = sweep.summarize(root, tasks, suite, [0, 1, 2])
            row = report["aggregates"][0]
            self.assertAlmostEqual(row["macro_f1_mean"], 0.7)
            self.assertAlmostEqual(row["macro_f1_std"], 0.2 / 2**0.5)
            self.assertEqual(row["missing_seeds"], [2])
            self.assertEqual(len(report["incomplete_tasks"]), 1)
            noisy = next(r for r in report["aggregates"] if r["test_condition"] == "noise-010")
            self.assertAlmostEqual(noisy["f1_drop_mean"], 0.1)
            reversed_report = sweep.summarize(root, list(reversed(tasks)), suite, [0, 1, 2])
            reversed_noisy = next(
                r for r in reversed_report["aggregates"] if r["test_condition"] == "noise-010"
            )
            self.assertAlmostEqual(reversed_noisy["f1_drop_mean"], 0.1)
            self.assertTrue((root / "noise_results.csv").read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_preflight_failure_has_readable_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "dev", "test"):
                sweep.write_json(root / (split + ".json"), [dict(comment="test")])
            args = self.args(root)
            with (
                patch(
                    "research_preflight.preflight",
                    return_value={"status": "blocked", "errors": ["CUDA missing"]},
                ),
                patch("run_full_research.stream_task") as child,
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA missing"):
                    sweep.execute(args, sweep.plan(args))
                child.assert_not_called()
            report = json.loads((Path(args.output_root) / "noise_summary.json").read_text())
            self.assertEqual(len(report["incomplete_tasks"]), 90)
            self.assertEqual(report["rows"], [])

    def test_failure_restart_resume_and_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "dev", "test"):
                sweep.write_json(root / (split + ".json"), [dict(comment="khách sạn rất đẹp")])
            args = self.args(root)
            args.seeds = [0]
            tasks = sweep.plan(args)[:2]
            attempts = []

            def child(command, stream):
                run = Path(command[command.index("--output_dir") + 1])
                run.mkdir(parents=True, exist_ok=True)
                attempts.append(command)
                if len(attempts) == 1:
                    (run / "partial").write_text("preserve")
                    return SimpleNamespace(returncode=1)
                if "--eval_file" in command:
                    source = command[command.index("--eval_file") + 1]
                    path = run / ("test-noisy-" + file_hash(source)[:12] + ".json")
                else:
                    path = run / "test_results.json"
                    (run / "seed_0_text_only_model.pth").write_bytes(b"checkpoint")
                    sweep.write_json(run / "run_config.json", {})
                sweep.write_json(
                    path, dict(precision_score=0.7, recall_score=0.7, f_score=0.7, aspects={})
                )
                return SimpleNamespace(returncode=0)

            with (
                patch("research_preflight.preflight", return_value={"status": "ready"}),
                patch("run_full_research.stream_task", side_effect=child),
            ):
                with self.assertRaisesRegex(RuntimeError, "Child exited"):
                    sweep.execute(args, tasks)
                self.assertEqual(
                    json.loads((Path(args.output_root) / "pipeline_status.json").read_text())[
                        "tasks"
                    ][0]["status"],
                    "failed",
                )
                args.resume = True
                sweep.execute(args, tasks)
                self.assertEqual(
                    len(list(Path(tasks[0]["run"]).parent.glob("seed-0-interrupted-*/partial"))), 1
                )
                count = len(attempts)
                sweep.execute(args, tasks)
                self.assertEqual(len(attempts), count)
                args.resume = False
                with self.assertRaises(FileExistsError):
                    sweep.execute(args, tasks)
                args.resume = True
                args.epochs = 2
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    sweep.execute(args, sweep.plan(args)[:2])
                args.epochs = 8
                (Path(args.output_root) / "suite/mixed-000.json").write_text("tampered")
                with self.assertRaisesRegex(ValueError, "modified"):
                    sweep.execute(args, tasks)


if __name__ == "__main__":
    unittest.main()
