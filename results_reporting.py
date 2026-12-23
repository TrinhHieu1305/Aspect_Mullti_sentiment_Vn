"""Persist and render FCMF metrics in the notebook's presentation order."""
import csv
import json
from pathlib import Path

ORDER = ('Location', 'Facilities', 'Service', 'Public_area', 'Room', 'Food')


def render_result(record):
    heading = record['split'].upper()
    if record.get('epoch') is not None:
        heading += f" - Epoch {record['epoch']} (zero-based)"
    lines = [heading]
    if 'train_loss' in record:
        lines.append(f"Train loss = {record['train_loss']:.6f}")
    lines.append(f"Loss = {record['eval_loss']:.6f}")
    lines.append(f"{'Aspect':<16} {'Precision':>10} {'Recall':>10} {'F1-score':>10}")
    for aspect in ORDER:
        if aspect in record['aspects']:
            p, r, f = record['aspects'][aspect]
            lines.append(f"{aspect:<16} {p:10.6f} {r:10.6f} {f:10.6f}")
    lines.append('Precision = {:.6f}, Recall = {:.6f}, F1-score = {:.6f}'.format(
        record['precision_score'], record['recall_score'], record['f_score']))
    if 'noise_subset' in record:
        subset = record['noise_subset']
        score = 'N/A' if subset['macro_f1'] is None else f"{subset['macro_f1']:.6f}"
        lines.append(f"Rules-matched noise subset: n={subset['count']}, macro-F1={score}")
        for aspect, (p, r, f) in subset['aspects'].items():
            lines.append(f"  {aspect:<16} {p:10.6f} {r:10.6f} {f:10.6f}")
    return '\n'.join(lines)


def save_result(output_dir, record):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = render_result(record)
    print(report, flush=True)
    with (root / 'results.txt').open('a', encoding='utf-8') as stream:
        stream.write(report + '\n\n')
    if record['split'] == 'test':
        (root / 'test_results.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        return
    with (root / 'dev_results.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record) + '\n')
    path = root / 'epoch_metrics.csv'
    fields = ['epoch', 'train_loss', 'eval_loss', 'precision_score', 'recall_score', 'f_score']
    new_file = not path.exists()
    with path.open('a', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow({key: record[key] for key in fields})
