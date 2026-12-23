"""Summarize completed FCMF seed runs; never substitute recorded notebook numbers."""
import argparse
import json
import statistics
from pathlib import Path


def summarize(root, seeds):
    runs = []
    for seed in seeds:
        path = Path(root) / f'seed-{seed}' / 'test_results.json'
        if not path.is_file():
            raise FileNotFoundError(f'Incomplete experiment: {path}')
        record = json.loads(path.read_text(encoding='utf-8'))
        if record.get('split') != 'test' or record.get('checkpoint_selection') != 'best_dev':
            raise ValueError(f'Not a final best-dev test evaluation: {path}')
        runs.append(record)
    scores = [r['f_score'] for r in runs]
    result = {'seeds': seeds, 'f1_mean': statistics.mean(scores),
              'f1_sample_std': statistics.stdev(scores) if len(scores) > 1 else 0.,
              'per_seed_f1': scores, 'per_aspect_mean_f1': {
                  asp: statistics.mean(r['aspects'][asp][2] for r in runs) for asp in runs[0]['aspects']},
              'paper_reference_f1': 0.7973}
    for key in ('elapsed_seconds', 'peak_cuda_memory_bytes'):
        if all(key in r for r in runs):
            result[f'mean_{key}'] = statistics.mean(r[key] for r in runs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new', default='output/new_experiment')
    parser.add_argument('--baseline', default='output/baseline')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--output', default='output/research_comparison.json')
    args = parser.parse_args()
    new, baseline = summarize(args.new, args.seeds), summarize(args.baseline, args.seeds)
    result = {'new': new, 'baseline': baseline,
              'delta_f1_percentage_points': 100 * (new['f1_mean'] - baseline['f1_mean'])}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
