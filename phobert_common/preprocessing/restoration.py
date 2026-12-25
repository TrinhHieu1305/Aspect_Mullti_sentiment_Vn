"""Context-aware restoration of diacritics, typing errors and shorthand.

Counts come from train comments only. A word changes only when its posterior,
given both neighbours, passes a threshold. Ambiguous words stay as written.
"""

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from phobert_common.config import file_hash

from .normalization_v3 import PROTECTED

VERSION = "context-restoration-v2"
RESOURCE = Path(__file__).with_name("resources") / "restoration_v2.json"
WORD = re.compile(r"[^\W\d_]+")
EDGE = "<s>"
# These can mean "không", but also hẻm, hồng or hỏng. Never guess.
KEEP = {"hem", "hong"}
# Slang that the rules expand; kept so lunnnn and okeeee can be shortened first.
SLANG = {"lun", "oke", "oki", "siu"}
SHORTHAND = {
    "k": ("không",),
    "kh": ("không", "khách"),
    "hk": ("không",),
    "hok": ("không",),
    "hông": ("không",),
    "khong": ("không",),
    "khg": ("không",),
    "khoong": ("không",),
    "dc": ("được",),
}
# Words whose accidental insertion or removal could change the sentiment label.
SENSITIVE = set(
    "không chưa chẳng chả đừng nhưng tốt đẹp sạch ngon tuyệt êm thích hài lòng thoải mái "
    "tệ bẩn dở ồn hôi chán kém cũ chậm thất vọng khó chịu hỏng lỗi dơ mốc đắt buồn sợ".split()
)
DEFAULTS = dict(
    smoothing=5.0,
    diacritic_cost=2.5,
    swap_cost=4.0,
    typo_cost=5.0,
    shorthand_cost=1.0,
    threshold=0.9,
    sensitive_threshold=0.97,
    min_count=3,
)

TONES = set("\u0300\u0301\u0303\u0309\u0323")
ONSETS = "ngh ng nh ch gh gi kh ph qu th tr b c d đ g h k l m n p r s t v x".split() + [""]
RHYMES = set(
    "a ac ach ai am an ang anh ao ap at au ay ăc ăm ăn ăng ăp ăt âc âm ân âng âp ât âu ây "
    "e ec em en eng eo ep et ê êch êm ên êng ênh êp êt êu i ich im in inh ip it iu "
    "ia iêc iêm iên iêng iêp iêt iêu o oc oi om on ong op ot oong ooc oa oac oach oai oam oan "
    "oang oanh oao oap oat oay oăc oăm oăn oăng oăt oe oen oeo oet ô ôc ôi ôm ôn ông ôp ôt "
    "ơ ơi ơm ơn ơp ơt u uc ui um un ung up ut ua uôc uôi uôm uôn uông uôt uân uâng uât uây "
    "uê uêch uênh uơ uy uya uych uyên uyêt uyn uynh uyp uyt uyu ư ưc ưi ưm ưng ưt ưu ưa ươc "
    "ươi ươm ươn ương ươp ươt ươu y yêm yên yêng yêt yêu yn ynh yt".split()
)


def is_syllable(word):
    """Whether a lowercase word is spelled like one Vietnamese syllable."""
    decomposed = unicodedata.normalize("NFD", word)
    tones = [c for c in decomposed if c in TONES]
    if len(tones) > 1:
        return False
    base = unicodedata.normalize("NFC", "".join(c for c in decomposed if c not in TONES))
    for onset in ONSETS:
        rhyme = base[len(onset) :]
        if base.startswith(onset) and rhyme in RHYMES:
            # Stop finals only take the acute or dot-below tone.
            if not rhyme.endswith(("c", "ch", "p", "t")) or tones in (["\u0301"], ["\u0323"]):
                return True
    return base == "gi"


def fold(text):
    decomposed = unicodedata.normalize("NFD", text)
    return (
        "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
        .replace("đ", "d")
        .replace("Đ", "D")
    )


def sequences(text):
    """Word runs separated only by spaces; punctuation, digits and URLs break context."""
    cursor = 0
    pieces = []
    for match in PROTECTED.finditer(text):
        pieces.append((cursor, match.start()))
        cursor = match.end()
    pieces.append((cursor, len(text)))
    for start, end in pieces:
        run = []
        for match in WORD.finditer(text, start, end):
            if run and text[run[-1].end() : match.start()].strip():
                yield run
                run = []
            run.append(match)
        if run:
            yield run


def fit(texts):
    unigrams, bigrams = Counter(), Counter()
    for text in texts:
        for run in sequences(text):
            words = [EDGE, *(m.group().lower() for m in run), EDGE]
            unigrams.update(words[:-1])
            bigrams.update(zip(words, words[1:]))
    return unigrams, bigrams


class ContextRestorer:
    def __init__(self, unigrams, bigrams, **options):
        if set(options) - set(DEFAULTS):
            raise ValueError("Unknown restoration option")
        self.options = {**DEFAULTS, **options}
        self.unigrams, self.bigrams = Counter(unigrams), Counter(bigrams)
        self.total = sum(self.unigrams.values())
        self.vocabulary = {
            w for w, n in self.unigrams.items() if w != EDGE and n >= self.options["min_count"]
        }
        self.by_fold = defaultdict(list)
        for word in sorted(self.vocabulary):
            if fold(word) != word:
                self.by_fold[fold(word)].append(word)
        # Typo targets: longer Vietnamese words, indexed by every one-letter deletion.
        self.targets = {w for w in self.vocabulary if len(w) >= 4 and fold(w) != w}
        self.by_deletion = defaultdict(set)
        for word in self.targets:
            for i in range(len(word)):
                self.by_deletion[word[:i] + word[i + 1 :]].add(word)

    @classmethod
    def load(cls, path=RESOURCE):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["version"] != VERSION:
            raise ValueError("Unexpected restoration resource")
        bigrams = {(a, b): n for a, row in data["bigrams"].items() for b, n in row.items()}
        restorer = cls(data["unigrams"], bigrams, **data["options"])
        restorer.metadata = dict(
            version=VERSION,
            resource_sha256=file_hash(path),
            algorithm_sha256=file_hash(__file__),
            train_sha256=data["train_sha256"],
        )
        return restorer

    def shorten(self, word):
        """đẹppp -> đẹp and quáaaa -> quá, only when the short form is a known word."""
        short = word
        while len(short) > 1 and fold(short[-1]) == fold(short[-2]):
            short = short[:-1]
        repeated = len(short) > 1 and len(word) - len(short) >= 2
        known = short in self.vocabulary or short in SLANG
        return short if repeated and known else word

    def neighbours(self, word):
        """Known words that differ by one missing, extra or wrong letter."""
        found = set(self.by_deletion.get(word, ()))
        for i in range(len(word)):
            shorter = word[:i] + word[i + 1 :]
            if shorter in self.targets:
                found.add(shorter)
            found.update(w for w in self.by_deletion.get(shorter, ()) if len(w) == len(word))
        return sorted(found - {word})

    def candidates(self, word, after_number):
        o = self.options
        result = {word: 0.0}
        if word in KEEP or (after_number and word == "k"):
            return result
        for target in SHORTHAND.get(word, ()):
            result[target] = o["shorthand_cost"]
        if len(word) > 1 and fold(word) == word:
            for target in self.by_fold.get(word, ()):
                result.setdefault(target, o["diacritic_cost"])
        if len(word) >= 4 and word not in self.vocabulary:
            for i in range(1, len(word) - 2):
                swapped = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
                if swapped in self.vocabulary:
                    result.setdefault(swapped, o["swap_cost"])
            # A valid syllable may be a rare word (chiên, khạc) and ASCII may be English.
            if len(result) == 1 and not word.isascii() and not is_syllable(word):
                for target in self.neighbours(word):
                    result[target] = o["typo_cost"]
        return result

    def transition(self, left, right):
        mu = self.options["smoothing"]
        prior = (self.unigrams[right] + 0.1) / self.total
        return math.log(
            (self.bigrams[left, right] + mu * prior) / (self.unigrams[left] + mu)
        )

    def restore_words(self, words, after_number=False):
        lowered = [self.shorten(w) for w in words]
        states = [self.candidates(w, after_number and i == 0) for i, w in enumerate(lowered)]
        if all(len(s) == 1 for s in states):
            return lowered

        def logsum(values):
            top = max(values)
            return top + math.log(sum(math.exp(v - top) for v in values))

        forward, previous = [], {EDGE: 0.0}
        for state in states:
            previous = {
                w: logsum([v + self.transition(p, w) for p, v in previous.items()]) - cost
                for w, cost in state.items()
            }
            forward.append(previous)
        backward, following = [], {EDGE: 0.0}
        costs = {EDGE: 0.0}
        for state in reversed(states):
            following = {
                w: logsum([self.transition(w, n) + v - costs[n] for n, v in following.items()])
                for w in state
            }
            costs = state
            backward.append(following)
        backward.reverse()
        result = []
        for word, left, right in zip(lowered, forward, backward):
            scores = {w: left[w] + right[w] for w in left}
            best = max(scores, key=scores.get)
            posterior = math.exp(scores[best] - logsum(list(scores.values())))
            # Be stricter if any plausible reading of this word carries sentiment.
            sensitive = SENSITIVE.intersection(scores)
            limit = self.options["sensitive_threshold" if sensitive else "threshold"]
            result.append(best if best != word and posterior >= limit else word)
        return result

    def inspect(self, text):
        edits, pieces, cursor = [], [], 0
        for run in sequences(text):
            originals = [m.group() for m in run]
            after_number = bool(re.search(r"\d\s*$", text[: run[0].start()]))
            restored = self.restore_words([w.lower() for w in originals], after_number)
            for match, source, target in zip(run, originals, restored):
                if target == source.lower():
                    continue
                if source.isupper() and len(source) > 1:
                    target = target.upper()
                elif source[0].isupper():
                    target = target[0].upper() + target[1:]
                pieces.extend((text[cursor : match.start()], target))
                cursor = match.end()
                edits.append(
                    dict(
                        rule_id="restoration", group="restoration", before=source, after=target
                    )
                )
        pieces.append(text[cursor:])
        return "".join(pieces), edits


class RestoringNormalizer:
    """Apply audited rules and contextual restoration until the text is stable."""

    def __init__(self, rules, restorer):
        self.rules_normalizer, self.restorer = rules, restorer
        self.metadata = {**rules.metadata, "profile": "robust_v2", "restoration": restorer.metadata}

    def __call__(self, value):
        return self.inspect(value)["after"]

    def inspect(self, value):
        report = self.rules_normalizer.inspect(value)
        edits, text = list(report["edits"]), report["after"]
        for _ in range(4):
            restored, changes = self.restorer.inspect(text)
            if not changes:
                break
            report = self.rules_normalizer.inspect(restored)
            edits += changes + report["edits"]
            text = report["after"]
        return {
            **report,
            "before": value if isinstance(value, str) else "",
            "after": text,
            "changed": value != text,
            "edits": edits,
        }
