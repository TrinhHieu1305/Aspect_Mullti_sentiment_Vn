"""Inventory baseline evidence; file presence does not validate tensor contents."""
import argparse
import json
from pathlib import Path


def inspect(root, kind='multimodal', seed=0):
    root = Path(root)
    components = ['text_only'] if kind == 'text_only' else ['fcmf', 'resimg', 'resroi']
    required = ['run_config.json', 'text_metadata.json', 'dev_results.jsonl', 'test_results.json']
    required += [f'seed_{seed}_{part}_model.pth' for part in components]
    files = {name: (root / name).is_file() and (root / name).stat().st_size > 0 for name in required}
    result = dict(directory=str(root), files=files, missing=[k for k, exists in files.items() if not exists],
                  tensor_checkpoint_verified=False, status='incomplete_evidence')
    if files['run_config.json']:
        result['config'] = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))
    if files['test_results.json']:
        test = json.loads((root / 'test_results.json').read_text(encoding='utf-8'))
        result['test'] = {k: test.get(k) for k in ('f_score', 'epoch', 'checkpoint_selection')}
    if files['dev_results.jsonl']:
        rows = [json.loads(line) for line in (root / 'dev_results.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        best = max(rows, key=lambda r: (r['f_score'], r['epoch'])) if rows else None
        result['dev_epochs'] = len(rows)
        result['best_dev'] = {k: best[k] for k in ('epoch', 'f_score')} if best else None
        if best and files['test_results.json']:
            result['test_epoch_matches_best_dev'] = best['epoch'] == result['test']['epoch']
    if not result['missing']:
        result['status'] = 'artifacts_present_pending_checkpoint_and_reproduction_validation'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--kind', choices=['multimodal', 'text_only'], default='multimodal')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(inspect(args.run_dir, args.kind, args.seed), indent=2), encoding='utf-8')
