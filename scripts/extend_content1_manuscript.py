"""Extend the supplied manuscript using audited, existing Content 1 artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

from lxml import etree as ET


W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS = {'w': W}


def el(name, **attrs):
    return ET.Element(f'{{{W}}}{name}', {f'{{{W}}}{k}': str(v) for k, v in attrs.items()})


def paragraph(text, heading=False, small=False):
    p = el('p')
    prop = el('pPr')
    prop.append(el('spacing', after=120, line=276, lineRule='auto'))
    if heading:
        prop.append(el('keepNext'))
    p.append(prop)
    r = el('r')
    rp = el('rPr')
    rp.append(el('rFonts', ascii='Times New Roman', hAnsi='Times New Roman'))
    rp.append(el('sz', val=18 if small else 24))
    if heading:
        rp.append(el('b'))
    r.append(rp)
    t = el('t')
    t.text = text
    r.append(t)
    p.append(r)
    return p


def table(headers, rows):
    t = el('tbl')
    pr = el('tblPr')
    pr.append(el('tblW', w=9360, type='dxa'))
    pr.append(el('tblLayout', type='fixed'))
    borders = el('tblBorders')
    for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        borders.append(el(edge, val='single', sz=4, color='B0B0B0'))
    pr.append(borders)
    t.append(pr)
    widths = [9360 // len(headers)] * len(headers)
    grid = el('tblGrid')
    for width in widths:
        grid.append(el('gridCol', w=width))
    t.append(grid)
    for i, values in enumerate([headers] + rows):
        tr = el('tr')
        trpr = el('trPr')
        trpr.append(el('cantSplit'))
        if i == 0:
            trpr.append(el('tblHeader'))
        tr.append(trpr)
        for width, value in zip(widths, values):
            cell = el('tc')
            cp = el('tcPr')
            cp.append(el('tcW', w=width, type='dxa'))
            if i == 0:
                cp.append(el('shd', fill='E8EEF5'))
            cell.append(cp)
            cell.append(paragraph(str(value), heading=i == 0, small=True))
            tr.append(cell)
        t.append(tr)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--analysis', type=Path, default=Path('reports/content1_analysis_20261206/analysis.json'))
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    analysis = json.loads(args.analysis.read_text(encoding='utf-8'))
    root = Path(analysis['source_root'])
    assert analysis['run_count'] == 15 and analysis['evaluation_count'] == 240
    assert analysis['incomplete_tasks'] == []
    # Independently validate the audited inventory and reconstruct reported F1s.
    for item in analysis['inventory']:
        path = root / item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], path
        data = json.loads(path.read_text(encoding='utf-8'))
        assert data['metric_protocol'] == 'vi-sentiment-fixed4-v1'
        assert data['label_field'] == 'text_label' and data['checkpoint_selection'] == 'best_dev'
        aspect_f1s = []
        for aspect, detail in data['class_details'].items():
            cm = detail['confusion_matrix']
            scores = []
            for i in range(4):
                denom = sum(cm[i]) + sum(row[i] for row in cm)
                scores.append(2 * cm[i][i] / denom if denom else 0)
            assert abs(mean(scores) - data['aspects'][aspect][2]) < 1e-12
            aspect_f1s.append(mean(scores))
        assert abs(mean(aspect_f1s) - data['f_score']) < 1e-12
    models = sorted({r['model'] for r in analysis['aggregate']})
    rows = analysis['aggregate']
    manifest = json.loads((root / 'robustness_suite' / 'manifest.json').read_text(encoding='utf-8'))
    case_hashes = {(c['kind'], c['severity']): c['sha256'] for c in manifest['cases'] if c['kind'] != 'clean'}

    def get(model, kind='clean', severity=0., aspect='ALL'):
        return next(r for r in rows if (r['model'], r['kind'], r['severity'], r['aspect']) == (model, kind, severity, aspect))

    def score(r):
        return f"{100*r['mean_f1']:.3f} ± {100*r['sample_std_f1']:.3f}"

    # Recompute aggregate mean and sample SD from per-run artifacts.
    for r in rows:
        values = []
        for seed in range(3):
            filename = 'test_results.json' if r['kind'] == 'clean' else f"test-noisy-{case_hashes[r['kind'], r['severity']][:12]}.json"
            d = json.loads((root / 'content1' / r['model'] / f'seed-{seed}' / filename).read_text(encoding='utf-8'))
            values.append(d['f_score'] if r['aspect'] == 'ALL' else d['aspects'][r['aspect']][2])
        assert abs(mean(values) - r['mean_f1']) < 1e-12
        assert abs(stdev(values) - r['sample_std_f1']) < 1e-12

    content = []
    def p(s): content.append(paragraph(s))
    def h(s): content.append(paragraph(s, heading=True))
    def tab(caption, headers, data):
        content.append(paragraph(caption, heading=True, small=True))
        content.append(table(headers, data))

    h('5. Results')
    h('5.1. Evaluation scope and reporting protocol')
    p('This section evaluates the Sentiment-Preserving Vietnamese Semantic Enhancement component using text-only inputs. The experiments comprise five configurations (C0–C4), each trained with seeds 0, 1, and 2. Each trained model is evaluated on the original test split and 15 frozen perturbation conditions, yielding 15 training runs and 240 test evaluations. These experiments do not evaluate the proposed adaptive multimodal fusion component.')
    p('The audited train, development, and test splits contain 2,876, 1,000, and 1,000 reviews, respectively. The target is text_label, with six aspect categories and four classes per aspect. Under the vi-sentiment-fixed4-v1 protocol, F1 is first macro-averaged over the four fixed classes within each aspect and then averaged equally over the six aspects. All tables report F1 in percent as mean ± sample standard deviation across the three training seeds (ddof = 1). Differences are expressed in percentage points (pp). The standard deviations describe seed variability and are not confidence intervals.')
    p('For each run, the checkpoint is selected by development-set performance before test evaluation; the same selected checkpoint is used across its clean and perturbed tests. Shared training settings include eight epochs, a learning rate of 3 × 10⁻⁵, and a warmup proportion of 0.1. The paired-view configurations use teencode augmentation with noise probability 0.5 and severity 0.3. C4 uses a consistency weight and temperature of 1.0. No best-seed selection is used in the reported averages.')
    tab('Table 1. Text-component configurations.', ['Model', 'Normalization', 'Linguistic features', 'Paired views', 'JS weight'], [
        ['C0', 'Off', 'No', 'No', '—'], ['C1', 'rules_v3', 'No', 'No', '—'],
        ['C2', 'rules_v3', 'Yes (24)', 'No', '—'], ['C3', 'rules_v3', 'Yes (24)', 'Yes', '0'],
        ['C4', 'rules_v3', 'Yes (24)', 'Yes', '1']])
    p('The 24 linguistic features cover negation, intensity, emoji, punctuation, surface form, and length. C3 applies supervised cross-entropy to paired views, whereas C4 additionally applies aspect-level Jensen–Shannon consistency. These configurations form a sequential ablation rather than a full factorial experiment.')
    h('5.2. Performance on the original test split')
    tab('Table 2. Overall macro-F1 on the original test split.', ['Configuration', 'Macro-F1 (%)', 'Difference from C0 (pp)'], [
        [m[:2], score(get(m)), f"{100*(get(m)['mean_f1']-get(models[0])['mean_f1']):+.3f}"] for m in models])
    p('C4 obtains 79.464 ± 0.905% macro-F1, compared with 79.437 ± 0.503% for C0. Although C4 has the highest numerical mean, its advantage is only 0.027 pp. In matched-seed comparisons, C4 exceeds C0 for one of the three seeds. Accordingly, the evidence supports near-equal aggregate performance on this split rather than a substantial improvement over the basic PhoBERT configuration. No statistical significance claim is made.')
    p('Normalization alone reduces mean F1 to 79.011%, and adding linguistic features yields 78.812%. Paired cross-entropy produces 78.836%, while adding JS consistency raises the mean to 79.464%. The recovery from C3 to C4 is therefore more pronounced than the final difference between C4 and C0; the two comparisons address different questions and should not be conflated.')
    h('5.3. Aspect-level performance')
    aspects = ['Location', 'Food', 'Room', 'Facilities', 'Service', 'Public_area']
    tab('Table 3. Aspect-level fixed-four macro-F1 (%). Public area corresponds to Public_area in the artifacts.', ['Model'] + [a.replace('_', ' ') for a in aspects], [
        [m[:2]] + [score(get(m, aspect=a)) for a in aspects] for m in models])
    p('The aggregate result conceals aspect-specific trade-offs. Relative to C0, C4 improves Public_area by 1.824 pp, Location by 0.798 pp, and Service by 0.354 pp, while reducing Room by 0.285 pp, Food by 1.220 pp, and Facilities by 1.310 pp. Thus, the enhancement does not benefit all aspects uniformly. C4 also shows sample standard deviations of 3.649 pp for Location and 3.263 pp for Public_area, limiting the strength of conclusions about these aspect-level gains.')
    h('5.4. Robustness under controlled textual perturbations')
    p('The robustness suite applies diacritic removal, teencode substitutions, typographical errors, Unicode perturbations, and whitespace perturbations at severity settings of 0.1, 0.3, and 0.5. These settings control the perturbation generators; they are not the percentages of reviews changed. One frozen realization is shared across models for each condition, preserving matched evaluation inputs. Table 4 reports absolute F1; clean-to-noisy drops are discussed separately.')
    kinds = [('diacritics', 'Diacritics'), ('teencode', 'Teencode'), ('typo', 'Typo'), ('unicode', 'Unicode'), ('whitespace', 'Whitespace')]
    tab('Table 4. Macro-F1 (%) under controlled perturbations; uncertainty is across training seeds.', ['Noise / severity'] + [m[:2] for m in models], [
        [f'{label} / {sev}'] + [score(get(m, kind, sev)) for m in models]
        for kind, label in kinds for sev in [0.1, 0.3, 0.5]])
    p('For teencode, C4 exceeds C0 by 0.570 pp at severity 0.3 and 0.660 pp at severity 0.5, with positive matched-seed differences for all three seeds at both settings. At severity 0.5, C4 drops by only 0.023 pp from its own clean score, compared with 0.656 pp for C0. However, teencode is the perturbation family used during paired-view training. Moreover, rules_v3 removes nearly all of these generated surface changes: the suite records zero changed normalized surfaces at severity 0.3 and one at severity 0.5. The observed resilience therefore cannot be attributed exclusively to learned consistency, and C1 is already invariant in aggregate across the teencode settings.')
    p('Diacritic removal causes the largest degradation. At severity 0.5, C4 reaches 68.401%, compared with 67.239% for C0, an advantage of 1.162 pp. Nevertheless, C4 loses 11.063 pp relative to its own clean performance, and C2 has a slightly higher mean of 68.497% in this condition. C4 also trails C0 at severity 0.1. These results indicate partial and condition-dependent protection rather than general robustness to missing diacritics.')
    p('For typographical errors, C4 remains below C0 at all three severity levels. At severity 0.5, C4 scores 75.610%, compared with 75.735% for C0; their clean-to-noisy drops are 3.854 and 3.702 pp, respectively. At severity 0.3, the C4–C0 gap is −0.442 pp. The current training design therefore provides no evidence of improved typo robustness over C0.')
    p('Unicode perturbations leave aggregate F1 equal to the clean score for every configuration at every severity, including C0. Whitespace perturbations cause only negligible changes. Such invariance does not isolate a benefit of JS consistency: preprocessing and tokenization may remove or neutralize surface differences before the classifier receives them. A count of changed normalized strings alone does not establish that token IDs, attention masks, or linguistic feature vectors differ. Input-level comparisons are needed before interpreting these conditions as learned robustness.')
    h('6. Ablation Studies')
    h('6.1. Sequential component comparisons')
    comparisons = [r for r in analysis['paired_ablation'] if r['kind'] == 'clean' and r['aspect'] == 'ALL']
    tab('Table 5. Matched-seed clean-test differences. SD is calculated on the three paired differences.', ['Comparison', 'Added component', 'Mean Δ ± SD (pp)', 'Positive seeds'], [
        [r['comparison'], {'C1-C0':'Normalization', 'C2-C1':'Linguistic features', 'C3-C2':'Paired CE', 'C4-C3':'JS consistency', 'C4-C0':'Full enhancement vs. basic'}[r['comparison']],
         f"{100*r['mean_delta']:+.3f} ± {100*r['sample_std_delta']:.3f}", f"{r['positive_seeds']}/3"] for r in comparisons])
    p('Normalization (C1 versus C0) decreases the mean clean score by 0.426 pp, with a negative difference in all three seeds. Adding features (C2 versus C1) gives a mean difference of −0.199 pp despite positive differences in two seeds; the larger negative difference in the remaining seed outweighs those gains. This pattern does not support a stable clean-test benefit from either component in isolation within the tested sequence.')
    p('Paired cross-entropy (C3 versus C2) changes the mean by only +0.025 pp. Adding JS consistency (C4 versus C3) yields +0.628 pp, with positive differences in two seeds and a sample standard deviation of 1.610 pp across paired differences. This comparison is consistent with a useful contribution from consistency regularization within the normalized, feature-enhanced, paired-view configuration, but its variability precludes a strong claim of a reproducible universal gain.')
    h('6.2. Interpretation of the ablations')
    p('The sequential design estimates each addition conditional on the preceding components. It does not establish whether JS consistency would have the same effect without linguistic features or normalization, nor does it identify interactions through a complete factorial analysis. The C4–C0 comparison measures the combined change and remains close to zero on clean data. Robustness effects must likewise be assessed by perturbation family: gains on teencode and severe diacritic removal coexist with lower scores on typographical errors.')
    h('7. Discussion and Limitations')
    h('7.1. Implications for sentiment-preserving semantic enhancement')
    p('The results suggest that semantic enhancement changes the distribution of strengths across aspects and noise conditions more than it changes aggregate clean accuracy. Consistency regularization recovers part of the clean-score reduction observed in earlier ablations, while the complete configuration largely matches the basic encoder. These findings favor evaluating sentiment-preserving learning with both clean performance and condition-specific robustness, rather than treating the presence of an auxiliary objective as evidence of improved representations.')
    p('An objective that encourages agreement between paired views does not independently demonstrate that every perturbation preserves aspect-specific sentiment. Human review of generated pairs, particularly those involving negation, intensity, or ambiguous informal expressions, remains necessary to assess that assumption. Future error analysis should examine actual changes in tokens and feature vectors alongside changes in predictions, especially for typo failures and severe loss of diacritics.')
    h('7.2. Statistical and dataset limitations')
    p('Only three training seeds are available, and the reported differences are descriptive rather than significance tests. Each noise condition uses one frozen perturbation realization; seed standard deviations consequently do not estimate variation over noise generation. Controlled perturbations also do not reproduce the full distribution of naturally noisy Vietnamese reviews. Generalization beyond the current benchmark and perturbation suite remains unverified.')
    p('The label distribution is imbalanced. For example, the test split contains only 11 class-1 and 12 class-2 examples for Public_area, compared with 788 class-0 examples. Fixed-four macro-F1 gives each class equal weight within an aspect, making rare-class errors consequential. The pipeline also maps empty text labels to None for all six aspects: the audit records 187 such training reviews, 68 development reviews, and 54 test reviews. The intended annotation meaning of these empty labels still requires verification; the reported scores are conditional on this handling policy.')
    p('The evidence used here is the archived experiment suite content1_official_20261203_100937, audited on 6 December 2026. The audit checks evaluation-file hashes, frozen perturbation identity, metric consistency, checkpoint epochs, and shared recorded hyperparameters. It does not constitute a complete audit of the execution environment, source history, or overlap between dataset splits. The results should not be assumed to describe a later server run without its corresponding artifacts.')
    h('7.3. Relation to the proposed multimodal framework')
    p('These experiments evaluate only the textual component and use text_label targets. They provide no empirical evidence that the visual reliability gate, aspect-conditioned fusion, or residual multimodal pathway improves prediction. In particular, irrelevant-image robustness and missing-visual-modality behavior cannot be inferred from the textual perturbation results. Those claims require separate multimodal experiments with explicitly identified targets, matched splits, suitable baselines, and the corresponding visual ablations.')
    p('The near-equal clean performance of C0 and C4 motivates retaining both as textual controls in subsequent multimodal studies. This would help distinguish gains due to visual assistance from those due to the text encoder and its training objective. Any further augmentation or regularization choices should be selected using development data and a separate validation robustness protocol, rather than by optimizing the test conditions reported here.')

    with ZipFile(args.source) as zin:
        document = ET.fromstring(zin.read('word/document.xml'))
        body = document.find('w:body', NS)
        def txt(node): return ''.join(node.xpath('.//w:t/text()', namespaces=NS))
        old_paragraphs = [txt(n) for n in body if n.tag == f'{{{W}}}p']
        target = next(n for n in body if txt(n).strip() == '2. Result')
        position = list(body).index(target)
        body.remove(target)
        for offset, node in enumerate(content):
            body.insert(position + offset, node)
        body.insert(position + len(content), paragraph('References', heading=True))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.resolve() == args.source.resolve():
            raise ValueError('Output must differ from uploaded source')
        with ZipFile(args.output, 'w') as zout:
            for item in zin.infolist():
                data = ET.tostring(document, xml_declaration=True, encoding='UTF-8', standalone=True) if item.filename == 'word/document.xml' else zin.read(item.filename)
                zout.writestr(item, data)
    with ZipFile(args.output) as out, ZipFile(args.source) as original:
        assert out.testzip() is None
        for name in out.namelist():
            if name.endswith('.xml'):
                ET.fromstring(out.read(name))
            if name != 'word/document.xml':
                assert out.read(name) == original.read(name)
        tree = ET.fromstring(out.read('word/document.xml'))
        all_text = tree.xpath('//w:t/text()', namespaces=NS)
        for text in old_paragraphs:
            if text and text != '2. Result':
                assert text in [''.join(p.xpath('.//w:t/text()', namespaces=NS)) for p in tree.xpath('//w:body/w:p', namespaces=NS)]
        assert len(tree.xpath('//w:tbl', namespaces=NS)) == 5
        assert '2. Result' not in all_text
        assert all(x in all_text for x in ['5. Results', '6. Ablation Studies', '7. Discussion and Limitations', 'References'])
        args.output.with_suffix('.txt').write_text('\n\n'.join(''.join(p.xpath('.//w:t/text()', namespaces=NS)) for p in tree.xpath('//w:p', namespaces=NS)), encoding='utf-8')
    assert hashlib.sha256(args.source.read_bytes()).hexdigest() == source_hash
    verification = {'source_docx_sha256': source_hash, 'output_docx_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
        'analysis_source': str(args.analysis), 'experiment_root': str(root), 'evaluations_hash_checked': len(analysis['inventory']),
        'aggregate_rows_recomputed': len(rows), 'tables': 5, 'original_other_zip_parts_preserved': True,
        'original_paragraphs_except_placeholder_preserved': True, 'xml_and_zip_validation': 'passed',
        'visual_render_check': 'Not performed: Word/LibreOffice executable unavailable.'}
    args.output.with_suffix('.verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    print(json.dumps(verification, indent=2))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
