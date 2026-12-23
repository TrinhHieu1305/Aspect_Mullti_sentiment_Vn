"""Ordered research stages. Print commands by default, execute explicitly."""
import argparse
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

STAGES = {
    'baseline': [('fcmf_off', 'off', 'baseline')],
    'noise': [('fcmf_rules_v3', 'rules_v3', 'baseline')],
    'text': [('text_off', 'off', None), ('text_rules_v3', 'rules_v3', None)],
    'fusion': [('fusion_off', 'off', 'text_centric'), ('fusion_rules_v3', 'rules_v3', 'text_centric')],
}


def completed(path, seed, text=False):
    checkpoint = f"seed_{seed}_{'text_only' if text else 'fcmf'}_model.pth"
    required = ['run_config.json', 'text_metadata.json', 'dev_results.jsonl',
                'dev_predictions.jsonl', 'test_predictions.jsonl', 'test_results.json', checkpoint]
    if not all((path / name).is_file() for name in required):
        return False
    result = json.loads((path / 'test_results.json').read_text(encoding='utf-8'))
    return result.get('checkpoint_selection') == 'best_dev'


def summarize(root):
    rows = []
    for experiments in STAGES.values():
        for name, _, _ in experiments:
            runs = []
            for path in sorted((root / name).glob('seed-*/test_results.json')):
                record = json.loads(path.read_text(encoding='utf-8'))
                cfg = json.loads(path.with_name('run_config.json').read_text(encoding='utf-8'))
                if completed(path.parent, cfg['seed'], name.startswith('text_')):
                    runs.append((cfg['seed'], record))
            if not runs:
                continue
            row = dict(experiment=name, seeds=[s for s, _ in runs], count=len(runs))
            for metric in ('precision_score', 'recall_score', 'f_score'):
                values = [r[metric] for _, r in runs]
                row[metric] = dict(mean=statistics.mean(values), std=statistics.stdev(values) if len(values) > 1 else None)
            row['aspects'] = {a: {metric: dict(mean=statistics.mean(values),
                std=statistics.stdev(values) if len(values) > 1 else None)
                for metric, values in ((m, [r['aspects'][a][i] for _, r in runs])
                                      for i, m in enumerate(('precision', 'recall', 'f1')))}
                for a in runs[0][1]['aspects']}
            rows.append(row)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'summary.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    import csv
    with (root / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['experiment', 'seeds', 'f1_mean', 'f1_std', 'precision_mean', 'recall_mean'])
        for row in rows:
            writer.writerow([row['experiment'], row['seeds'], row['f_score']['mean'], row['f_score']['std'],
                             row['precision_score']['mean'], row['recall_score']['mean']])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=list(STAGES), required=True)
    for name in ('data-dir', 'phobert', 'vncorenlp', 'output-root'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--image-dir', type=Path)
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or args.epochs < 1:
        p.error('Seeds must be unique; epochs must be positive')
    if args.stage != 'text' and args.image_dir is None:
        p.error('--image-dir is required for multimodal stages')
    root = args.output_root.resolve()
    if args.execute:
        for stage in list(STAGES)[:list(STAGES).index(args.stage)]:
            for name, _, fusion in STAGES[stage]:
                for seed in args.seeds:
                    if not completed(root / name / f'seed-{seed}', seed, fusion is None):
                        p.error(f'Previous stage incomplete: {name}/seed-{seed}')
        if args.stage == 'noise':
            from robustness_benchmark import audit_train
            root.mkdir(parents=True, exist_ok=True)
            audit_train(args.data_dir / 'train.json', root / 'normalization_train_audit.json')
    for name, mode, fusion in STAGES[args.stage]:
        for seed in args.seeds:
            output = root / name / f'seed-{seed}'
            command = [sys.executable, str(Path(__file__).with_name('run_text_only.py' if fusion is None else 'run_multimodal_fcmf.py')),
                       '--data_dir', str(args.data_dir.resolve()), '--pretrained_model', str(args.phobert.resolve()),
                       '--vncorenlp_dir', str(args.vncorenlp.resolve()), '--output_dir', str(output),
                       '--text_cache_dir', str(root / 'text_cache'), '--noise_normalization', mode,
                       '--seed', str(seed), '--num_train_epochs', str(args.epochs), '--train_batch_size', '8',
                       '--gradient_accumulation_steps', '8', '--eval_batch_size', '1', '--do_train', '--do_eval']
            if fusion is not None:
                command += ['--text_encoder', 'phobert', '--image_dir', str(args.image_dir.resolve()),
                            '--fusion_mode', fusion, '--num_imgs', '7', '--num_rois', '4']
            print(subprocess.list2cmdline(command) if sys.platform == 'win32' else shlex.join(command), flush=True)
            if args.execute:
                if completed(output, seed, fusion is None):
                    continue
                if output.exists() and any(output.iterdir()):
                    raise FileExistsError(f'Incomplete run exists; choose a fresh output root: {output}')
                output.parent.mkdir(parents=True, exist_ok=True)
                with (output.parent / f'seed-{seed}.console.log').open('w', encoding='utf-8') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                if not completed(output, seed, fusion is None):
                    raise RuntimeError(f'Run missing required artifacts: {output}')
        if args.execute:
            summarize(root)


if __name__ == '__main__':
    main()
