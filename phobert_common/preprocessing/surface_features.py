"""Versioned linguistic and paralinguistic features for Vietnamese reviews."""
import math
import re
import unicodedata


SURFACE_FEATURE_NAMES = (
    'negation_count',
    'intensifier_count',
    'emoji_count',
    'exclamation_count',
    'question_count',
    'ellipsis_count',
    'repeated_character_count',
    'uppercase_ratio',
    'token_count',
    'character_count',
)

SURFACE_FEATURE_METADATA = {
    'version': 'surface-features-v1',
    'names': SURFACE_FEATURE_NAMES,
    'count_scaling': 'min(log1p(count)/log1p(32), 1)',
    'source': 'raw review text before normalization and segmentation',
}

_NEGATIONS = {'không', 'chưa', 'chẳng', 'đừng', 'chả', 'khum', 'ko', 'hok'}
_INTENSIFIERS = {'rất', 'quá', 'cực', 'hơi', 'khá', 'siêu', 'lắm', 'vô_cùng'}
_EMOJI_CODEPOINT = re.compile(r'[\U0001F000-\U0001FAFF\u2600-\u27BF]')
_REPEATED_CHARACTERS = re.compile(r'(.)\1{2,}', re.DOTALL)
_ELLIPSIS = re.compile(r'(?:\.{3,}|…+)')


def _scaled_count(value):
    return min(math.log1p(value) / math.log1p(32), 1.0)


def extract_surface_features(text):
    if text is None:
        text = ''
    if not isinstance(text, str):
        raise TypeError(f'Expected review string or None, got {type(text).__name__}')

    normalized = unicodedata.normalize('NFC', text)
    tokens = re.findall(r'\w+', normalized.lower(), flags=re.UNICODE)
    letters = [character for character in normalized if character.isalpha()]
    uppercase_ratio = (
        sum(character.isupper() for character in letters) / len(letters)
        if letters else 0.0
    )
    counts = (
        sum(token in _NEGATIONS for token in tokens),
        sum(token in _INTENSIFIERS for token in tokens),
        len(_EMOJI_CODEPOINT.findall(normalized)),
        normalized.count('!'),
        normalized.count('?'),
        len(_ELLIPSIS.findall(normalized)),
        sum(len(match.group()) - 2 for match in _REPEATED_CHARACTERS.finditer(normalized)),
        len(tokens),
        sum(not character.isspace() for character in normalized),
    )
    return (
        *(_scaled_count(value) for value in counts[:7]),
        float(uppercase_ratio),
        _scaled_count(counts[7]),
        _scaled_count(counts[8]),
    )
