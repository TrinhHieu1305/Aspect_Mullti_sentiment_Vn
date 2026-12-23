"""View saved metrics without loading the model or requiring a GPU."""
import argparse
import json
from pathlib import Path
from results_reporting import render_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--split', choices=['dev', 'test', 'all'], default='all')
    parser.add_argument('--epoch', type=int, help='Zero-based dev epoch; default: latest')
    args = parser.parse_args()
    shown = False
    path = args.output_dir / 'dev_results.jsonl'
    if args.split in ('dev', 'all') and path.exists():
        # A writer may still be appending the final line; ignore incomplete JSON.
        records = []
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        matches = [r for r in records if args.epoch is None or r['epoch'] == args.epoch]
        if matches:
            record = matches[-1]
            if 'aspects' in record:
                print(render_result(record))
            else:
                print(json.dumps(record, indent=2))
            shown = True
    path = args.output_dir / 'test_results.json'
    if not path.exists():
        path = args.output_dir / 'evaluation-full-none.json'
    if args.split in ('test', 'all') and path.exists():
        print(render_result(json.loads(path.read_text(encoding='utf-8'))))
        shown = True
    if not shown:
        print('No matching saved results yet. Dev results appear after a full epoch; test results appear after evaluation finishes.')


if __name__ == '__main__':
    main()
