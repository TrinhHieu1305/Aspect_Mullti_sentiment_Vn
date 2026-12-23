"""Seeded surface perturbations; no polarity-word deletion or label changes."""

import random
import re
import unicodedata

from phobert_common.config import digest


KINDS = ("diacritics", "typo", "teencode", "whitespace", "unicode")
TEENCODE = {
    "không": ("ko", "khum", "kh"),
    "cũng": ("cubgx",),
    "được": ("đươc",),
    "nhân viên": ("nhan vien",),
    "khách sạn": ("khach san",),
    "mọi người": ("mn",),
}
PROTECTED = {"không", "chưa", "chẳng", "đừng", "chả", "mọi người"}


class BenchmarkNoise:
    """Replay the historical generator, including its single-character mn sampling."""

    teencode = {**TEENCODE, "mọi người": ("m", "n")}

    def __init__(self, kinds=KINDS, probability=0.3, severity=0.15, seed=0):
        if not kinds or set(kinds) - set(KINDS):
            raise ValueError(f"Noise kinds must be a nonempty subset of {KINDS}")
        if not 0 <= probability <= 1 or not 0 <= severity <= 1:
            raise ValueError("Noise probability and severity must be in [0, 1]")
        self.kinds = tuple(kinds)
        self.probability, self.severity, self.seed = probability, severity, seed
        self.metadata = dict(
            version="surface-noise-v2-urlprotected",
            kinds=self.kinds,
            probability=probability,
            severity=severity,
            seed=seed,
        )

    def draw(self, sample_id, epoch):
        rng = random.Random(int(digest([self.seed, str(sample_id), epoch])[:16], 16))
        kind = rng.choice(self.kinds) if rng.random() < self.probability else None
        return rng, kind

    def __call__(self, text, sample_id=0, epoch=0):
        rng, kind = self.draw(sample_id, epoch)
        if not kind or not text or self.severity == 0:
            return text
        if kind == "unicode":
            # Vary the fraction of decomposed characters, preserving meaning.
            return "".join(
                unicodedata.normalize("NFD", c) if rng.random() < self.severity else c for c in text
            )
        if kind == "teencode":
            pattern = re.compile(
                r"(?<!\w)(?:"
                + "|".join(re.escape(k) for k in sorted(self.teencode, key=len, reverse=True))
                + r")(?!\w)",
                re.I,
            )

            def replace(match):
                if rng.random() >= self.severity:
                    return match.group()
                value = rng.choice(self.teencode[match.group().lower()])
                return (
                    value.upper()
                    if match.group().isupper()
                    else value.capitalize() if match.group()[0].isupper() else value
                )

            parts = re.split(r"(https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+)", text)
            for i in range(0, len(parts), 2):
                parts[i] = pattern.sub(replace, parts[i])
            return "".join(parts)
        if kind == "whitespace":
            return re.sub(
                r" ",
                lambda m: (
                    rng.choice(("  ", "\t", "\u00a0"))
                    if rng.random() < self.severity
                    else m.group()
                ),
                text,
            )

        def perturb(match):
            word = match.group()
            if word.lower() in PROTECTED or rng.random() >= self.severity:
                return word
            if kind == "diacritics":
                return (
                    "".join(
                        c
                        for c in unicodedata.normalize("NFD", word)
                        if unicodedata.category(c) != "Mn"
                    )
                    .replace("đ", "d")
                    .replace("Đ", "D")
                )
            # Swap internal letters only, preserving boundaries and short words.
            if len(word) < 5:
                return word
            position = rng.randrange(1, len(word) - 2)
            return word[:position] + word[position + 1] + word[position] + word[position + 2 :]

        # Avoid editing URLs and email addresses.
        return re.sub(
            r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+|[^\W\d_]+",
            lambda m: (
                m.group()
                if "@" in m.group() or "://" in m.group() or m.group().startswith("www.")
                else perturb(m)
            ),
            text,
        )


class NoiseAugmenter(BenchmarkNoise):
    """Training variants use complete replacements and opt-in cue checks."""

    teencode = TEENCODE

    def __init__(self, *args, guard=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.guard = guard
        self.metadata.update(version="surface-noise-v3", guard=guard)

    @staticmethod
    def cues(text):
        # Treat audited spelling/diacritic variants as equivalent, but reject
        # changed cue order, polarity words, aspect phrases or emoji.
        text = " ".join(unicodedata.normalize("NFC", text.lower()).split())
        text = re.sub(r"\b(?:ko|khum|kh|khong|khg|hok)\b", "không", text)
        text = "".join(
            c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
        ).replace("đ", "d")
        return re.findall(
            r"\b(?:khong|chua|chang|dung|cha|nhung|tuy nhien|rat|qua|hoi|cuc ky|lam|"
            r"phong|vi tri|thuc an|do an|bua sang|tien nghi|co so vat chat|nhan vien|"
            r"dich vu|phuc vu|khu vuc chung|sanh|ho boi|khach san|tot|dep|sach|"
            r"than thien|nhiet tinh|hai long|ngon|te|ban|that vong|kho chiu|cham|on)\b"
            r"|[\U0001F000-\U0001FAFF\u2600-\u27BF\u200d]",
            text,
        )
