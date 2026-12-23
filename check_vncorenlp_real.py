"""Real JVM/word-segmentation + tokenizer smoke test; no GPU/model forward."""
import argparse
import json
from pathlib import Path
import tempfile
import time

from fcmf_text import build_phobert_text, encode_aspect
from phobert_common.config import digest
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3
from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('phobert-base-v2'))
    parser.add_argument('--vncorenlp', type=Path, default=Path('VnCoreNLP-master'))
    parser.add_argument('--output', type=Path, default=Path('vncorenlp_real_report.json'))
    args = parser.parse_args()
    model, assets, output = args.model.resolve(), args.vncorenlp.resolve(), args.output.resolve()
    original_cwd = Path.cwd()
    samples = ['Khách sạn có phòng sạch và nhân viên thân thiện.',
               'Phòng ko sạch, nv thân thiện! 😡!!!',
               'Tôi chưa hài lòng, không muốn quay lại.',
               ' a\u0301\t<b>khum</b> sạch sẻ 👩\u200d💻 ',
               'khách sạn'.encode('utf-8').decode('latin1'), '', None]
    with tempfile.TemporaryDirectory(prefix='vncore-real-') as temp:
        cache = Path(temp)
        start = time.perf_counter()
        tokenizer, preprocess, metadata = build_phobert_text(model, assets, cache, noise_normalization='rules_v3')
        assert Path.cwd() == original_cwd, 'JVM initialization changed caller cwd'
        java = __import__('jnius').autoclass('java.lang.System')
        report = dict(java_version=java.getProperty('java.version'), java_home=java.getProperty('java.home'),
                      initialization_seconds=time.perf_counter() - start,
                      text_metadata=metadata, checks={}, samples=[])
        normalizer = VietnameseNormalizerV3()
        for value in samples:
            normalized = normalizer(value)
            segmented = preprocess(value)
            tokens = encode_aspect(tokenizer, segmented, 'Room', 'room </s></s> room', 'phobert')
            assert len(tokens['input_ids']) == len(tokens['attention_mask']) == 170
            assert all(0 <= i < len(tokenizer) for i in tokens['input_ids'])
            assert '\ufffd' not in segmented
            report['samples'].append(dict(raw=value, normalized=normalized, segmented=segmented,
                                          active_tokens=sum(tokens['attention_mask'])))
        expected = report['samples'][0]['segmented']
        assert 'khách_sạn' in expected.lower() and 'nhân_viên' in expected.lower(), expected
        assert 'không' in report['samples'][1]['segmented'].lower()
        assert '😡' in report['samples'][1]['segmented'], 'Supplementary emoji corrupted by JVM bridge'
        assert '👩\u200d💻' in report['samples'][3]['segmented'], 'ZWJ emoji corrupted by JVM bridge'
        assert all(word in report['samples'][2]['segmented'].lower() for word in ('chưa', 'không'))
        # Block all Java calls to prove the second read comes from disk cache.
        class NoJavaCalls:
            def word_segment(self, text):
                raise AssertionError('Cache hit unexpectedly called segmenter')
        real_segmenter = preprocess.segmenter
        preprocess.segmenter = NoJavaCalls()
        for value, result in zip(samples, report['samples']):
            assert preprocess(value) == result['segmented']
        preprocess.segmenter = real_segmenter
        # Reuse the running JVM; do not initialize a second pyjnius JVM.
        baseline = VietnamesePreprocessor(assets, cache / 'off', segmenter=real_segmenter)
        assert baseline.identity != preprocess.identity
        assert baseline('Phòng ko sạch') != preprocess('Phòng ko sạch')
        report['checks'] = dict(real_jvm=True, real_word_segmentation=True, normalization_before_segmentation=True,
                                cache_hit_without_java=True, mode_identity_isolation=True,
                                phobert_tokenizer_shape=True, cwd_restored=True)
        report['checks']['emoji_preserved_through_jvm'] = True
        report['preprocessor_identity'] = digest(preprocess.metadata)
        report['limitations'] = 'Smoke test, not normalization accuracy evaluation or neural forward/training. Emoji segmentation may insert boundaries.'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Real VnCoreNLP checks passed; report:', output)


if __name__ == '__main__':
    main()
