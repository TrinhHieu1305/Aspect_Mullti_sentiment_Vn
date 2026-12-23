import importlib.metadata
import json
import unicodedata
import re
from pathlib import Path

from phobert_common.config import digest, file_hash


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def profile_normalizer(normalizer, profile):
    """Restrict the frozen rules-v3.1 matcher without changing legacy hashes."""
    if profile == "full":
        return normalizer
    if profile not in ("conservative", "extended"):
        raise ValueError("Unknown normalization profile")
    # Reviewed hotel abbreviations, joined tokens and explicit negations.
    allowed = {0, 1, 6, 10, 11, 12, 13, 14, 83, 84}
    if profile == "extended":
        allowed.update(set(range(20, 44)) - {22, 24, 34})
    ids = {f"v3_{i:03d}" for i in allowed}
    sources = [r["source"] for r in normalizer.rules if r["id"] in ids and r.get("evidence")]
    if len(sources) != len(ids) or normalizer.resource["version"] != "rules-v3.1":
        raise ValueError("Expected train-evidenced rules-v3.1")
    pattern = "|".join(map(re.escape, sorted(sources, key=len, reverse=True)))
    normalizer.pattern = re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)", re.I)
    normalizer.metadata.update(profile=profile, profile_version=1, enabled_rules=sorted(ids))
    return normalizer


class VietnamesePreprocessor:
    """Persistent segmentation cache keyed by text and actual VnCoreNLP assets."""

    def __init__(
        self,
        model_dir,
        cache_dir,
        segmenter=None,
        noise_normalization="off",
        resource_dir=None,
        protect_unicode=None,
        normalization_profile="full",
    ):
        from .normalization_v3 import validate_mode, VietnameseNormalizerV3

        validate_mode(noise_normalization)
        self.noise_normalizer = None
        if noise_normalization == "rules_v3":
            self.noise_normalizer = VietnameseNormalizerV3(
                **({"resource_dir": resource_dir} if resource_dir is not None else {})
            )
            profile_normalizer(self.noise_normalizer, normalization_profile)
        elif normalization_profile != "full":
            raise ValueError("Normalization profiles require rules_v3")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        model_dir = Path(model_dir).resolve()
        assets = {
            str(p.relative_to(model_dir)): file_hash(p)
            for p in sorted(model_dir.rglob("*"))
            if p.is_file()
        }
        if segmenter is None:
            if not assets:
                raise FileNotFoundError(
                    f"VnCoreNLP assets missing: {model_dir}; run preparation with --download-models"
                )
            import py_vncorenlp

            segmenter = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(model_dir))
        self.segmenter = segmenter
        try:
            version = importlib.metadata.version("py-vncorenlp")
        except importlib.metadata.PackageNotFoundError:
            version = "injected-test-segmenter"
        self.metadata = {
            "normalization": "NFC-whitespace-v1",
            "segmenter": "VnCoreNLP",
            "package_version": version,
            "assets": assets,
        }
        # Keep legacy off-mode metadata byte-for-byte compatible.
        if self.noise_normalizer is not None:
            self.metadata["noise_normalization"] = self.noise_normalizer.metadata
        if protect_unicode is True or (
            protect_unicode is None and noise_normalization == "rules_v3"
        ):
            self.metadata["segmentation_transport"] = "protect-nonbmp-v1"
        self.identity = digest(self.metadata)
        (self.cache_dir / "manifest.json").write_text(
            json.dumps(self.metadata, indent=2), encoding="utf-8"
        )

    def __call__(self, text):
        return self._segment(self.normalize_text(text))

    def normalize_text(self, text):
        from .normalization_v3 import safe_text

        text = safe_text(text)
        text = normalize(text)
        if self.noise_normalizer is not None:
            text = self.noise_normalizer(text)
        return text

    def segment_surface(self, text):
        from .normalization_v3 import clean_surface

        return self._segment(clean_surface(text), surface=True)

    def segment_normalized(self, text):
        """Segment an identity-checked exported clean surface without normalizing twice."""
        from .normalization_v3 import safe_text

        return self._segment(safe_text(text))

    def _segment(self, text, surface=False):
        key = digest([self.identity, "surface", text] if surface else [self.identity, text])
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["key"] != key:
                raise ValueError(f"Invalid segmentation cache: {path}")
            return record["text"]
        if self.metadata.get("segmentation_transport") == "protect-nonbmp-v1":
            # Some pyjnius builds truncate supplementary Unicode in Java String.
            # Protect emoji/ZWJ sequences during transport, restore exact bytes.
            protected = {}
            prefix = "zzxunicode"
            while prefix in text.lower():
                prefix += "x"

            def protect(match):
                marker = prefix + "a" * (len(protected) + 1) + "zz"
                protected[marker] = match.group()
                return " " + marker + " "

            transported = re.sub(
                r"[\U00010000-\U0010ffff][\U00010000-\U0010ffff\u200d\ufe0e\ufe0f]*", protect, text
            )
            segmented = " ".join(self.segmenter.word_segment(transported)) if text else ""
            for marker, original in protected.items():
                if segmented.count(marker) != 1:
                    raise ValueError("Segmenter modified protected Unicode marker")
                segmented = segmented.replace(marker, original)
        else:
            segmented = " ".join(self.segmenter.word_segment(text)) if text else ""
        path.write_text(
            json.dumps({"key": key, "text": segmented}, ensure_ascii=False), encoding="utf-8"
        )
        return segmented
