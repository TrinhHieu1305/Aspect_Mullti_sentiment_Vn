"""Exercise pure label/parser code without importing CUDA or image libraries."""

import argparse
import ast
import contextlib
import io
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MultimodalLabelFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = ast.parse((ROOT / "vimacsa_dataset.py").read_text(encoding="utf-8"))
        nodes = [
            n
            for n in dataset.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "labels_for"
            or isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id in ("ASPECTS", "POLARITIES") for t in n.targets
            )
        ]
        scope = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "vimacsa_dataset.py", "exec"), scope)
        cls.labels = staticmethod(scope["labels_for"])
        cls.runner = ast.parse((ROOT / "run_multimodal_fcmf.py").read_text(encoding="utf-8"))
        main = next(
            n for n in cls.runner.body if isinstance(n, ast.FunctionDef) and n.name == "main"
        )
        parser_nodes = []
        for node in main.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "args" for t in node.targets
            ):
                break
            parser_nodes.append(node)
        scope = {"argparse": argparse}
        exec(
            compile(
                ast.Module(body=parser_nodes, type_ignores=[]), "run_multimodal_fcmf.py", "exec"
            ),
            scope,
        )
        cls.parser = scope["parser"]

    def test_selected_labels_differ_and_default_is_preserved(self):
        row = {"text_label": ["Room#Negative"], "text_img_label": ["Room#Positive"]}
        self.assertEqual(self.labels(row)[2], 3)
        self.assertEqual(self.labels(row, label_field="text_label")[2], 1)
        self.assertEqual(self.labels({"text_label": []}, label_field="text_label"), [0] * 6)

    def test_missing_or_invalid_field_is_rejected(self):
        with self.assertRaises(KeyError):
            self.labels({"text_img_label": []}, label_field="text_label")
        with self.assertRaises(ValueError):
            self.labels({}, label_field="wrong")
        with self.assertRaises(TypeError):
            self.labels({"text_label": "Room#Negative"}, label_field="text_label")

    def test_cli_accepts_both_label_fields(self):
        for field in ("text_label", "text_img_label"):
            args = self.parser.parse_args(["--data_dir", ".", "--label_field", field])
            self.assertEqual(args.label_field, field)
        self.assertEqual(self.parser.parse_args(["--data_dir", "."]).label_field, "text_img_label")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(["--data_dir", ".", "--label_field", "wrong"])

    def test_all_three_splits_receive_selected_field(self):
        calls = [
            n
            for n in ast.walk(self.runner)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "MACSADataset"
        ]
        self.assertEqual(len(calls), 3)
        for call in calls:
            field = next(k.value for k in call.keywords if k.arg == "label_field")
            self.assertEqual(ast.unparse(field), "args.label_field")


if __name__ == "__main__":
    unittest.main()
