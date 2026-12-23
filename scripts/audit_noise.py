"""Audit frozen v3 rules. Train discovers candidates; dev/test only measure coverage."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from difflib import get_close_matches

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phobert_common.config import file_hash
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3, safe_text
from phobert_common.preprocessing.vietnamese import normalize


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def audit(source, output, split='train'):
    source, output = Path(source), Path(output)
    if split not in ('train', 'dev', 'test'):
        raise ValueError('Expected train, dev or test split')
    if source.resolve() == output.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError('Output must not overwrite source')
    records = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(records, list) or not records:
        raise ValueError('Expected a nonempty JSON list of records')
    for i, record in enumerate(records):
        if not isinstance(record, dict) or 'comment' not in record:
            raise ValueError(f'Missing comment at sample {i}')
        safe_text(record['comment'])
    n = VietnameseNormalizerV3()
    if split == 'train' and file_hash(source) != n.resource['source_sha256']:
        raise ValueError('Train evidence hash differs; rebuild/review rules before audit')
    output.mkdir(parents=True, exist_ok=True)
    changes, groups, hits, idempotency = [], Counter(), defaultdict(list), []
    needs_review = []
    substantive = 0
    for i, record in enumerate(records):
        info = n.inspect(record['comment'])
        substantive += info['after'] != normalize(safe_text(record['comment']))
        if n(info['after']) != info['after']:
            idempotency.append(i)
        if info['changed']:
            changes.append(dict(sample_index=i, **info))
        if info.get('review_candidates'):
            needs_review.append(dict(sample_index=i, text=info['after'], candidates=info['review_candidates']))
        for group in {e['group'] for e in info['edits']}:
            groups[group] += 1
        for edit in info['edits']:
            hits[edit['rule_id']].append(i)
    write(output / f'{split}_changes.json', changes)
    write(output / f'{split}_needs_review.json', needs_review)
    rule_counts = {key: dict(occurrences=len(value), reviews=len(set(value)), sample_indices=sorted(set(value))) for key, value in hits.items()}
    summary = dict(split=split, source_sha256=file_hash(source), metadata=n.metadata,
                   reviews=len(records), changed_reviews=len(changes), noise_subset_reviews=substantive,
                   needs_review_count=len(needs_review), groups=dict(groups),
                   rules=rule_counts, idempotency_failures=idempotency,
                   note='Groups overlap; detector coverage is not correction accuracy or sentiment F1.')
    write(output / f'{split}_coverage.json', summary)
    if split == 'train':
        # Export all applied contexts; no truncation of ambiguous rule evidence.
        write(output / 'rules_evidence.json', n.resource)
        candidates = defaultdict(list)
        known = set(n.by_source)
        vocabulary = Counter(w.lower() for row in records for w in re.findall(r'[^\W\d_]+', safe_text(row['comment'])))
        common = sorted(w for w, count in vocabulary.items() if count >= 10 and len(w) >= 4)
        suggestions = {}
        for i, record in enumerate(records):
            text = safe_text(record['comment'])
            for m in re.finditer(r'[^\W\d_]+', text):
                word = m.group().lower()
                if word in known:
                    continue
                group = None
                if re.search(r'(.)\1{2,}', word):
                    group = 'elongation'
                elif word.isascii():
                    group = 'abbreviation_or_diacritics_or_valid_word'
                elif vocabulary[word] <= 2 and len(word) >= 4:
                    near = get_close_matches(word, common, n=2, cutoff=0.8)
                    if near:
                        group = 'spelling_or_valid_word'
                        suggestions[word] = near
                if group:
                    candidates[(word, group)].append(dict(sample_index=i, context=text[max(0,m.start()-40):m.end()+60]))
            for m in re.finditer(r'(?<!\w)(?:[A-Za-z]+[ ,]+){5,}[A-Za-z]+', text):
                candidates[(m.group(), 'diacritics_or_foreign_language')].append(dict(sample_index=i, context=m.group()))
        write(output / 'unresolved_candidates.json', [dict(source=w, group=g, proposed_replacements=suggestions.get(w, []), status='review-only; not an automatic correction',
              occurrences=len(rows), reviews=len({r['sample_index'] for r in rows}), evidence=rows)
              for (w,g),rows in sorted(candidates.items(), key=lambda x: -len(x[1]))])
        write(output / 'review_sample.json', changes[:100])
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--split', choices=['train', 'dev', 'test'], required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    result = audit(a.source, a.output_dir, a.split)
    print(json.dumps({k:result[k] for k in ('split','reviews','changed_reviews','groups','idempotency_failures')}, ensure_ascii=True))


if __name__ == '__main__':
    main()
