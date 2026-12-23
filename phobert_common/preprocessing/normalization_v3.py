"""Frozen, train-evidenced normalization with an auditable edit trace."""
import html
import json
import math
import re
import unicodedata
from pathlib import Path

from phobert_common.config import file_hash

RESOURCE_DIR = Path(__file__).with_name('resources')
VERSION = 'rules-v3.1'
PROTECTED = re.compile(r'https?://[^\s]+|www\.[^\s]+|[\w.+-]+@[\w.-]+|\b[\w.-]*\d[\w./%-]*', re.I)


def validate_mode(mode):
    if mode in ('rules_v1', 'rules_v2'):
        raise ValueError(f'{mode} was retired; select rules_v3 and retrain. Old checkpoints are not automatically compatible.')
    if mode not in ('off', 'rules_v3'):
        raise ValueError(f'Unknown noise normalization mode: {mode}')


def safe_text(value):
    if value is None or isinstance(value, float) and math.isnan(value):
        return ''
    if not isinstance(value, str):
        raise TypeError(f'Expected comment string or null, got {type(value).__name__}')
    return value


def repair_encoding(text):
    """Only reversible mojibake repairs; valid Vietnamese such as Âu survives."""
    def repair(match):
        value = match.group()
        for _ in range(2):
            candidates = []
            for encoding in ('cp1252', 'latin1'):
                try:
                    candidate = value.encode(encoding).decode('utf-8')
                    if candidate != value:
                        candidates.append(candidate)
                except UnicodeError:
                    pass
            if not candidates:
                break
            value = min(candidates, key=len)
        return value
    return re.sub(r'\S+', repair, text)


def clean_surface(value):
    """Clean paired noisy text without applying lexical normalization rules."""
    text = unicodedata.normalize('NFC', repair_encoding(safe_text(value)))
    text = ''.join(' ' if c.isspace() else c for c in text
                   if c.isspace() or unicodedata.category(c) not in ('Cc', 'Cf') or c == '\u200d')
    while True:
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    text = re.sub(r'<(?:/?[A-Za-z][^>]*|!--.*?--)>', ' ', text)
    return ' '.join(text.split())


class VietnameseNormalizerV3:
    def __init__(self, resource_dir=RESOURCE_DIR):
        path = Path(resource_dir) / 'rules_v3.json'
        self.resource = json.loads(path.read_text(encoding='utf-8'))
        self.rules = self.resource['rules']
        self.by_source = {}
        self.compiled = {}
        ids = set()
        for rule in self.rules:
            if rule['id'] in ids or rule['source'] in self.by_source:
                raise ValueError('Duplicate rule ID/source')
            ids.add(rule['id'])
            if not rule['source'] or not rule['target']:
                raise ValueError('Empty rule')
            self.by_source[rule['source']] = rule
            self.compiled[rule['id']] = re.compile(rule.get('context', r'.*'), re.I)
        self.pattern = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(s) for s in sorted(self.by_source, key=len, reverse=True)) + r')(?!\w)', re.I)
        unresolved = self.resource.get('unresolved', [])
        self.unresolved_pattern = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(s) for s in unresolved) + r')(?!\w)', re.I) if unresolved else None
        self.metadata = {
            'mode': 'rules_v3', 'version': VERSION,
            'resources': {'rules_v3.json': file_hash(path)},
            'algorithm_sha256': file_hash(__file__),
            'policy': 'train-only; contextual; preserve-emoji-negation-numbers; no-global-diacritics',
        }

    def __call__(self, value):
        return self.inspect(value)['after']

    def inspect(self, value):
        original = safe_text(value)
        edits = []

        def record(rule_id, group, before, after):
            if before != after:
                edits.append(dict(rule_id=rule_id, group=group, before=before, after=after))
            return after

        def segment(text):
            # Work only outside protected URL/email/numeric spans.
            before = text
            text = unicodedata.normalize('NFC', repair_encoding(text))
            text = ''.join(' ' if c.isspace() else c for c in text
                           if c.isspace() or unicodedata.category(c) not in ('Cc', 'Cf') or c == '\u200d')
            while True:
                decoded = re.sub(r'&(?:amp|lt|gt|quot|apos|#\d+|#x[\da-fA-F]+);', lambda m: html.unescape(m.group()), text)
                if decoded == text:
                    break
                text = decoded
            text = re.sub(r'<(?:/?[A-Za-z][^>]*|!--.*?--)>', ' ', text)
            record('unicode_structure', 'structure', before, text)

            def replace(match):
                source = match.group()
                rule = self.by_source[source.lower()]
                # Context is an explicit local phrase containing the candidate.
                if 'context' in rule:
                    if not any(m.start() <= match.start() and m.end() >= match.end()
                               for m in self.compiled[rule['id']].finditer(text)):
                        return source
                target = rule['target']
                if source.isupper() and len(source) > 1:
                    target = target.upper()
                elif source[0].isupper():
                    target = target[0].upper() + target[1:]
                return record(rule['id'], rule['group'], source, target)

            text = self.pattern.sub(replace, text)
            # Only commas and sentence punctuation before letters; never periods
            # inside domains, room IDs, decimal numbers, or abbreviations.
            spaced = re.sub(r'([,!?:;])(?=[^\W\d_])', r'\1 ', text)
            return record('punct_spacing', 'punctuation', text, spaced)

        pieces = []
        cursor = 0
        for match in PROTECTED.finditer(original):
            pieces.extend((segment(original[cursor:match.start()]), match.group()))
            cursor = match.end()
        pieces.append(segment(original[cursor:]))
        text = ''.join(pieces)
        text = record('whitespace', 'structure', text, ' '.join(text.split()))
        # Surface uncertain cases rather than inventing a correction. Long ASCII
        # spans can also be English/proper names, so they are never error labels.
        review = []
        available = PROTECTED.sub(' ', text)
        if self.unresolved_pattern:
            review.extend(dict(text=m.group(), reason='ambiguous abbreviation; no safe matching context')
                          for m in self.unresolved_pattern.finditer(available))
        review.extend(dict(text=m.group(), reason='possible missing diacritics, foreign text or proper name')
                      for m in re.finditer(r'(?<!\w)(?:[A-Za-z]+[ ,]+){5,}[A-Za-z]+', available))
        return dict(before=original, after=text, changed=original != text, edits=edits,
                    review_candidates=review,
                    unrecoverable_unicode='\ufffd' in text)
