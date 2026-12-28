"""Diacritic restoration that first estimates how much of a comment lost its marks.

robust_v2 charges every restoration the same cost. Here the cost follows the
share of unmarked words in the comment, so "phong rat dep" is restored freely
while one odd word in a fully marked comment needs strong context.
Word counts are shared with robust_v2 and come from train comments only.
"""

import math
import re

from phobert_common.config import file_hash

from .restoration import (
    EDGE,
    KEEP,
    RESOURCE,
    SENSITIVE,
    SHORTHAND,
    ContextRestorer,
    fold,
    sequences,
)

VERSION = "rate-restoration-v3"
# Tuned on held-out train comments. The prior expects about 2% lost marks.
LOST, KEPT = 0.5, 20.0
THRESHOLD = 0.8
MAX_RATE = 0.98
ROUNDS = 4
# "hong" is "không" in all train comments that use it, but these neighbours
# (compared without marks) point to hồng, hỏng, bên hông or a name instead.
NOT_NEGATION_AFTER = set("hoa bong mau sac trai bi hu ben".split())
NOT_NEGATION_BEFORE = set("kong mon ngoai ngoc hao".split())


def logsum(values):
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def is_negation(words, i):
    """Whether the "hong" at position i of a word run, in its original case, means "không"."""
    if words[i].lower() != "hong":
        return False
    before = words[i - 1] if i else ""
    after = words[i + 1] if i + 1 < len(words) else ""
    if before and not after:
        return False  # "máy lạnh hong" is more likely hỏng.
    if words[i] == "Hong" and (before or after[:1].isupper()):
        return False  # A name, such as Hong Phat.
    return (
        fold(before.lower()) not in NOT_NEGATION_AFTER
        and fold(after.lower()) not in NOT_NEGATION_BEFORE
    )


class RateRestorer(ContextRestorer):
    def __init__(self, unigrams, bigrams, **options):
        super().__init__(unigrams, bigrams, **{**options, "threshold": THRESHOLD})
        self.transitions = {}

    @classmethod
    def load(cls, path=RESOURCE):
        restorer = super().load(path)
        restorer.metadata.update(
            version=VERSION,
            base_algorithm_sha256=restorer.metadata["algorithm_sha256"],
            algorithm_sha256=file_hash(__file__),
        )
        return restorer

    def transition(self, left, right):
        key = left, right
        if key not in self.transitions:
            self.transitions[key] = super().transition(left, right)
        return self.transitions[key]

    def readings(self, word, after_number, cost):
        """Candidate words, with restored marks priced by the comment's loss rate."""
        result = self.candidates(word, after_number)
        if word not in KEEP and fold(word) == word:
            for target in self.by_fold.get(word, ()):
                if target not in SHORTHAND.get(word, ()):
                    result[target] = cost
        return result

    def posteriors(self, states):
        """Probability of each reading given the whole word run."""
        if all(len(s) == 1 for s in states):
            return [dict.fromkeys(s, 1.0) for s in states]
        forward, previous = [], {EDGE: 0.0}
        for state in states:
            previous = {
                w: logsum([v + self.transition(p, w) for p, v in previous.items()]) - cost
                for w, cost in state.items()
            }
            forward.append(previous)
        backward, following, costs = [], {EDGE: 0.0}, {EDGE: 0.0}
        for state in reversed(states):
            following = {
                w: logsum([self.transition(w, n) + v - costs[n] for n, v in following.items()])
                for w in state
            }
            costs = state
            backward.append(following)
        result = []
        for left, right in zip(forward, reversed(backward)):
            scores = {w: left[w] + right[w] for w in left}
            total = logsum(list(scores.values()))
            result.append({w: math.exp(v - total) for w, v in scores.items()})
        return result

    def analyse(self, runs):
        """Return (loss rate, posteriors per run); runs are (words, after_number)."""
        kept = sum(fold(w) != w for words, _ in runs for w in words)
        rate = LOST / (LOST + KEPT)
        for _ in range(ROUNDS):
            cost = -math.log(rate)
            found = [
                self.posteriors(
                    [self.readings(w, n and i == 0, cost) for i, w in enumerate(words)]
                )
                for words, n in runs
            ]
            lost = sum(
                p
                for (words, _), scores in zip(runs, found)
                for word, row in zip(words, scores)
                for target, p in row.items()
                if target != word and fold(target) == word
            )
            previous = rate
            rate = min(MAX_RATE, (lost + LOST) / (lost + kept + LOST + KEPT))
            if abs(rate - previous) < 0.005:
                break
        return rate, found

    def decide(self, word, scores):
        best = max(scores, key=scores.get)
        # Be stricter if any plausible reading of this word carries sentiment.
        sensitive = SENSITIVE.intersection(scores)
        limit = self.options["sensitive_threshold" if sensitive else "threshold"]
        return best if best != word and scores[best] >= limit else word

    def prepare(self, text):
        matches = list(sequences(text))
        runs = []
        for run in matches:
            sources = [m.group() for m in run]
            words = [
                "không" if is_negation(sources, i) else self.shorten(w.lower())
                for i, w in enumerate(sources)
            ]
            runs.append((words, bool(re.search(r"\d\s*$", text[: run[0].start()]))))
        return matches, runs

    def loss_rate(self, text):
        """Estimated share of marked words typed without marks, from 0 to 1."""
        return self.analyse(self.prepare(text)[1])[0]

    def restore_words(self, words, after_number=False):
        words = [self.shorten(w) for w in words]
        _, (scores,) = self.analyse([(words, after_number)])
        return [self.decide(w, s) for w, s in zip(words, scores)]

    def inspect(self, text):
        matches, runs = self.prepare(text)
        _, found = self.analyse(runs)
        edits, pieces, cursor = [], [], 0
        for run, (words, _), scores in zip(matches, runs, found):
            for match, word, row in zip(run, words, scores):
                source, target = match.group(), self.decide(word, row)
                if target == source.lower():
                    continue
                if source.isupper() and len(source) > 1:
                    target = target.upper()
                elif source[0].isupper():
                    target = target[0].upper() + target[1:]
                pieces.extend((text[cursor : match.start()], target))
                cursor = match.end()
                edits.append(
                    dict(rule_id="restoration", group="restoration", before=source, after=target)
                )
        pieces.append(text[cursor:])
        return "".join(pieces), edits
