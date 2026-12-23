"""Build a code-only server archive; never bundle data, models, logs or caches."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_PATTERNS = ("*.py", "*.sh", "requirements*.txt")
ROOT_DOCUMENTS = ("README.md",)
OPTIONAL_DOCUMENTS = ("PLAN.md", "PROJECT_WORKTREE.md", "WORK_SUMMARY.md")
SOURCE_FOLDERS = (
    "fcmf_framework",
    "phobert_common",
    "image_processing",
    "scripts",
    "tests",
    "docs",
    "configs",
)
SOURCE_SUFFIXES = {".py", ".sh", ".json", ".md", ".yaml", ".yml"}


def selected_files():
    paths = {
        path
        for pattern in ROOT_PATTERNS
        for path in ROOT.glob(pattern)
        if path.is_file()
    }
    paths.update(ROOT / name for name in ROOT_DOCUMENTS)
    # Deployment can omit local planning/handoff notes; they are not runtime dependencies.
    paths.update(ROOT / name for name in OPTIONAL_DOCUMENTS if (ROOT / name).is_file())
    paths.update(
        ROOT / name
        for name in (".gitattributes", ".gitignore")
        if (ROOT / name).is_file()
    )
    for folder in SOURCE_FOLDERS:
        paths.update(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix in SOURCE_SUFFIXES
            and not p.relative_to(ROOT).as_posix().startswith("docs/history/")
        )
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return sorted(paths)


def build(output):
    output = Path(output)
    paths = selected_files()
    checksum_path = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or checksum_path.exists():
        raise FileExistsError(f"Upload artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite any existing upload artifact.
    manifest = {}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            if path.suffix == ".sh":
                data = data.replace(b"\r\n", b"\n")
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
            manifest[name] = hashlib.sha256(data).hexdigest()
        archive.writestr(
            "SERVER_CODE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n"
        )
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    checksum_path.write_bytes(f"{checksum}  {output.name}\n".encode("ascii"))
    return {
        "archive": str(output),
        "files": len(manifest),
        "bytes": output.stat().st_size,
        "sha256": checksum,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(build(parser.parse_args().output), indent=2))


if __name__ == "__main__":
    main()
