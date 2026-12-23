"""Reproducible file identities, without ML imports."""
import hashlib
import json
from pathlib import Path

ASPECTS = ['Location', 'Food', 'Room', 'Facilities', 'Service', 'Public_area']
POLARITIES = {'None': 0, 'Negative': 1, 'Neutral': 2, 'Positive': 3}
ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

