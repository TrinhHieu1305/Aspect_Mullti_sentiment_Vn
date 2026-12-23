"""A server update includes runtime dependencies, without local datasets/models."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "source_package", ROOT / "scripts/package_server_code.py"
)
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)


class SourcePackageTests(unittest.TestCase):
    def test_server_without_handoff_notes_can_be_packaged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "README.md").write_text("Server source", encoding="utf-8")
            (root / "run_TCVA.py").write_text("# runtime", encoding="utf-8")
            with patch.object(PACKAGE, "ROOT", root):
                destination = root / "dist/source.zip"
                PACKAGE.build(destination)
                with zipfile.ZipFile(destination) as archive:
                    self.assertIn("run_TCVA.py", archive.namelist())
                    self.assertNotIn("WORK_SUMMARY.md", archive.namelist())
                (root / "README.md").unlink()
                with self.assertRaises(FileNotFoundError):
                    PACKAGE.selected_files()

    def test_package_contains_both_contents_and_their_dependencies(self):
        paths = {p.relative_to(ROOT).as_posix() for p in PACKAGE.selected_files()}
        required = {
            "run_text_only.py",
            "run_TCVA.py",
            "run_full_research.py",
            "research_preflight.py",
            "research_protocol.py",
            "consistency_learning.py",
            "linguistic_features.py",
            "linguistic_enhancement.py",
            "baseline_data.py",
            "TCVA_model.py",
            "TCVA_data.py",
            "TCVA_fusion.py",
            "scripts/verify_VN_SCL.py",
            "tests/test_VN_SCL_readiness.py",
            "phobert_common/preprocessing/resources/rules_v3.json",
            "docs/VN_SCL_IMPLEMENTATION.md",
            "requirements-p40.txt",
        }
        self.assertFalse(required - paths)
        self.assertTrue(
            paths.isdisjoint({"train.json", "dev.json", "test.json", "run_full_research1.py"})
        )
        self.assertFalse(
            any(
                p.startswith(
                    (
                        "archive/",
                        "output/",
                        ".worktrees/",
                        "pretrained/",
                        "docs/history/",
                    )
                )
                for p in paths
            )
        )
        self.assertFalse(
            any(Path(p).suffix in (".pth", ".pt", ".whl", ".log", ".zip") for p in paths)
        )

    def test_zip_manifest_matches_content_and_existing_artifact_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.zip"
            result = PACKAGE.build(path)
            before = path.read_bytes()
            self.assertEqual(result["sha256"], hashlib.sha256(before).hexdigest())
            with zipfile.ZipFile(path) as archive:
                manifest = json.loads(archive.read("SERVER_CODE_MANIFEST.json"))
                self.assertEqual(len(manifest), result["files"])
                for name, digest in manifest.items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)
                self.assertNotIn(b"\r\n", archive.read("train_research_p40.sh"))
            with self.assertRaises(FileExistsError):
                PACKAGE.build(path)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
