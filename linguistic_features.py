"""Versioned lexical/surface cues; not sentiment labels or a scope parser."""

import math
import re
import unicodedata
from phobert_common.config import digest
from phobert_common.preprocessing.normalization_v3 import safe_text, repair_encoding

LEXICONS = {
    "negation": ["không", "chưa", "chẳng", "chả", "đừng", "ko", "khum", "khong", "hok", "khg"],
    "intensifier": ["rất", "quá", "cực kỳ", "vô cùng", "siêu", "lắm"],
    "diminisher": ["hơi", "khá", "tạm", "một chút"],
    "positive": ["tốt", "đẹp", "sạch", "thân thiện", "nhiệt tình", "hài lòng"],
    "negative": ["tệ", "bẩn", "thất vọng", "khó chịu", "chậm", "ồn"],
}
POS_EMOJI = set("😀😃😄😁😊😍🥰👍❤♥💯")
NEG_EMOJI = set("😡😠😞😢😭👎🤬😤💔")
GROUPS = {
    "negation": [
        "negation_count",
        "negation_present",
        "multiple_negation",
        "negation_variant_count",
    ],
    "intensity": [
        "intensifier_count",
        "diminisher_count",
        "positive_cue_count",
        "negative_cue_count",
    ],
    "emoji": ["positive_emoji_cue", "negative_emoji_cue", "unknown_emoji", "emoticon_count"],
    "punctuation": [
        "exclamation_count",
        "question_count",
        "repeated_punctuation",
        "ellipsis_count",
    ],
    "surface": ["uppercase_ratio", "uppercase_words", "elongated_words", "max_repeated_letter"],
    "length": ["word_count", "char_count", "url_count", "replacement_char_count"],
}


def count_phrases(text, entries):
    return len(
        re.findall(
            r"(?<!\w)(?:"
            + "|".join(re.escape(s) for s in sorted(entries, key=len, reverse=True))
            + r")(?!\w)",
            text,
            re.I,
        )
    )


def extract(value, groups=None):
    original = unicodedata.normalize("NFC", repair_encoding(safe_text(value)))
    urls = re.findall(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+", original)
    text = re.sub(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+", " ", original)
    words = re.findall(r"[^\W\d_]+", text)
    letters = [c for c in text if c.isalpha()]
    emoji = re.findall(
        r"[\U0001F300-\U0001FAFF\u2600-\u27BF](?:[\ufe0e\ufe0f\U0001F3FB-\U0001F3FF]|\u200d[\U0001F300-\U0001FAFF\u2600-\u27BF])*",
        text,
    )
    neg = count_phrases(text, LEXICONS["negation"])
    repeated = re.findall(r"([^\W\d_])\1{2,}", text, re.I)
    runs = [len(m.group()) for m in re.finditer(r"([^\W\d_])\1+", text, re.I)]
    values = [
        neg,
        int(neg > 0),
        int(neg > 1),
        count_phrases(text, ["ko", "khum", "khong", "hok", "khg"]),
        count_phrases(text, LEXICONS["intensifier"]),
        count_phrases(text, LEXICONS["diminisher"]),
        count_phrases(text, LEXICONS["positive"]),
        count_phrases(text, LEXICONS["negative"]),
        sum(e[0] in POS_EMOJI for e in emoji),
        sum(e[0] in NEG_EMOJI for e in emoji),
        sum(e[0] not in POS_EMOJI | NEG_EMOJI for e in emoji),
        len(re.findall(r"(?::|;|=)[-^]?[)(DPp/]|<3", text)),
        text.count("!"),
        text.count("?"),
        len(re.findall(r"[!?]{2,}", text)),
        len(re.findall(r"\.{3,}|…", text)),
        sum(c.isupper() for c in letters) / max(len(letters), 1),
        sum(w.isupper() and len(w) > 1 for w in words),
        len(repeated),
        max(runs, default=0),
        len(words),
        len(original),
        len(urls),
        original.count("\ufffd"),
    ]
    names = [name for group in GROUPS.values() for name in group]
    selected = tuple(GROUPS) if groups is None else tuple(groups)
    if not selected or set(selected) - set(GROUPS) or len(set(selected)) != len(selected):
        raise ValueError("Feature groups must be unique, nonempty and known")
    mapping = dict(zip(names, values))
    return {name: float(mapping[name]) for group in selected for name in GROUPS[group]}


def extractor_identity(groups):
    return digest(
        dict(
            version="linguistic-v1",
            lexicons=LEXICONS,
            positive_emoji=sorted(POS_EMOJI),
            negative_emoji=sorted(NEG_EMOJI),
            groups=list(groups),
            schema=GROUPS,
        )
    )


def fit_config(texts, groups=None):
    groups = list(GROUPS) if groups is None else list(groups)
    rows = [extract(text, groups) for text in texts]
    if not rows:
        raise ValueError("Cannot fit features on empty train")
    names = list(rows[0])
    transformed = [[math.log1p(min(row[n], 10000)) for n in names] for row in rows]
    means = [sum(row[i] for row in transformed) / len(rows) for i in range(len(names))]
    deviations = [
        (sum((row[i] - means[i]) ** 2 for row in transformed) / len(rows)) ** 0.5
        for i in range(len(names))
    ]
    scales = [v if v > 1e-6 else 1.0 for v in deviations]
    return dict(
        version="linguistic-v1",
        groups=groups,
        names=names,
        means=means,
        scales=scales,
        extractor_sha256=extractor_identity(groups),
        fitted_samples=len(rows),
        transform="log1p-cap10000-standardize-clip5",
        feature_observations={n: sum(row[n] > 0 for row in rows) for n in names},
    )


def vector(text, config):
    if config["extractor_sha256"] != extractor_identity(config["groups"]):
        raise ValueError("Feature extractor fingerprint mismatch")
    if (
        len(config["names"]) != len(config["means"])
        or len(config["names"]) != len(config["scales"])
        or any(v <= 0 or not math.isfinite(v) for v in config["scales"])
    ):
        raise ValueError("Invalid feature scaler")
    row = extract(text, config["groups"])
    if list(row) != config["names"]:
        raise ValueError("Feature order mismatch")
    return [
        max(-5.0, min(5.0, (math.log1p(min(row[n], 10000)) - mu) / scale))
        for n, mu, scale in zip(config["names"], config["means"], config["scales"])
    ]
