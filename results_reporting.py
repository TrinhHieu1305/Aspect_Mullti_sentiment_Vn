"""Persist and render FCMF metrics in the notebook's presentation order."""
import csv
import json
import sys
from time import perf_counter
from pathlib import Path

ORDER = ('Location', 'Facilities', 'Service', 'Public_area', 'Room', 'Food')


def log_message(root, message):
    Path(root).mkdir(parents=True, exist_ok=True)
    print(message, flush=True)
    with (Path(root) / 'train.log').open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(message + '\n')


class BatchProgress:
    """Live progress on terminals, one plain line per pass when redirected."""
    def __init__(self, loader, title, root=None):
        self.loader, self.title, self.root = loader, title, root
        self.loss = None
        self.bar = None

    def update_loss(self, loss):
        self.loss = loss
        if self.bar is not None:
            self.bar.set_postfix(loss=f'{loss:.5f}', refresh=False)

    def __iter__(self):
        start = perf_counter()
        batches = 0
        if sys.stderr.isatty():
            from tqdm import tqdm
            self.bar = tqdm(total=len(self.loader), desc=self.title, unit='batch')
        try:
            for batch in self.loader:
                yield batch
                batches += 1
                if self.bar is not None:
                    self.bar.update()
        finally:
            if self.bar is not None:
                self.bar.close()
        if self.root is not None and batches:
            seconds = max(perf_counter() - start, 1e-9)
            message = (f'{self.title} | {batches} batches | {seconds:.1f}s | '
                       f'{batches / seconds:.2f} batch/s')
            if self.loss is not None:
                message += f' | last batch loss={self.loss:.6f}'
            log_message(self.root, message)


def render_result(record):
    heading = record['split'].upper()
    if record.get('epoch') is not None:
        heading += f" - Epoch {record['epoch']} (zero-based)"
    lines = [heading]
    if 'checkpoint' in record:
        lines.append(f"Checkpoint = {record['checkpoint']}")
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
    if 'best_epoch' in record:
        lines.append(f"Best epoch = {record['best_epoch']} | Best dev F1 = {record['best_f1']:.6f}")
    if 'robustness' in record:
        lines.append(render_robustness(record['robustness']))
    return '\n'.join(lines)


def render_robustness(summary):
    lines = []
    for key, name in [('clean', 'Clean F1'), ('noisy', 'Noisy F1'), ('drop', 'F1 Drop'),
                      ('missing', 'Missing Aspect'), ('flip', 'Polarity Flip')]:
        value = summary[key]
        lines.append(f'{name} = ' + ('N/A' if value is None else f'{value:.6f}'))
    return '\n'.join(lines)


def save_result(output_dir, record):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = render_result(record)
    log_message(root, report)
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
