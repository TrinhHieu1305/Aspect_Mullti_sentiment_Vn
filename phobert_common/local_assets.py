"""Validate uploaded model folders without torch, Transformers or network access."""
import json
from pathlib import Path


def _required_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'Missing or empty file: {path}')
    with path.open('rb') as stream:
        header = stream.read(200).lstrip()
    if header.startswith(b'version https://git-lfs.github.com/spec/'):
        raise ValueError(f'Git LFS pointer instead of actual model data: {path}')
    if header.lower().startswith((b'<!doctype html', b'<html')):
        raise ValueError(f'HTML page instead of actual model file: {path}')


def _read_json(path):
    _required_file(path)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f'Invalid JSON model file: {path}') from exc
    if not isinstance(data, dict):
        raise ValueError(f'Model JSON must be an object: {path}')
    return data


def _check_weights(root):
    for name in ('model.safetensors', 'pytorch_model.bin'):
        if (root / name).is_file():
            _required_file(root / name)
            return
    for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
        if (root / name).is_file():
            index = _read_json(root / name)
            mapping = index.get('weight_map')
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(f'Missing weight_map: {root / name}')
            for shard in set(mapping.values()):
                target = (root / shard).resolve()
                if not target.is_relative_to(root.resolve()):
                    raise ValueError(f'Weight shard escapes model folder: {shard}')
                _required_file(target)
            return
    raise ValueError(f'Missing weights in {root}: expected model.safetensors or pytorch_model.bin (or sharded index)')


def validate_model_folder(root, kind):
    root = Path(root)
    if not root.is_dir():
        archives = [p for p in (root, root.with_suffix('.zip')) if p.is_file()]
        hint = f' Extract archive first: {archives[0]}' if archives else ''
        raise ValueError(f'Model folder does not exist: {root}.{hint}')
    if kind == 'vncorenlp':
        for relative in ('VnCoreNLP-1.2.jar', 'models/wordsegmenter/vi-vocab',
                         'models/wordsegmenter/wordsegmenter.rdr'):
            _required_file(root / relative)
        return
    config = _read_json(root / 'config.json')
    _check_weights(root)
    if kind == 'text':
        if config.get('model_type') != 'roberta':
            raise ValueError(f'Expected PhoBERT/RoBERTa config: {root}')
        _required_file(root / 'bpe.codes')
        _required_file(root / 'vocab.txt')
    else:
        raise ValueError(f'Unknown model kind: {kind}')


def validate_local_assets(cfg):
    errors, result = [], {}
    for key, kind in (('text_model', 'text'), ('vncorenlp_dir', 'vncorenlp')):
        try:
            validate_model_folder(cfg[key], kind)
            result[key] = str(Path(cfg[key]).resolve())
        except ValueError as exc:
            # Diagnose the common GitHub ZIP layout without silently picking another model.
            root = Path(cfg[key])
            nested = root / root.name
            hint = f' Nested folder found; set {key}: {nested}' if nested.is_dir() else ''
            errors.append(str(exc) + hint)
    if errors:
        raise ValueError('Local model validation failed:\n- ' + '\n- '.join(errors))
    return result
