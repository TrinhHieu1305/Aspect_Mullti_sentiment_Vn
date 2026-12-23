"""Rebuild curated rules and attach train-only evidence; no dev/test input."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phobert_common.config import file_hash


def main():
    source = ROOT / 'train.json'
    texts = [r['comment'] for r in json.loads(source.read_text(encoding='utf-8'))]
    # Curated from the legacy rules and the train audit. No external corpus.
    groups = {
        'abbreviation': {'ko': 'không', 'khum': 'không', 'khong': 'không', 'khg': 'không', 'hok': 'không', 'khoong': 'không',
                         'ksan': 'khách sạn', 'ks': 'khách sạn', 'mn': 'mọi người', 'mng': 'mọi người', 'nchung': 'nói chung',
                         'nhg': 'nhưng', 'dvu': 'dịch vụ', 'nvs': 'nhà vệ sinh', 'lsau': 'lần sau'},
        'colloquial': {'siu': 'siêu', 'lun': 'luôn', 'oki': 'ok', 'okie': 'ok', 'oke': 'ok'},
        'spelling': {'cubgx': 'cũng', 'đươc': 'được', 'đựoc': 'được', 'khôg': 'không', 'vệ xinh': 'vệ sinh',
                     'sạch sẻ': 'sạch sẽ', 'trãi nghiệm': 'trải nghiệm', 'ohút': 'phút', 'giuờng': 'giường',
                     'ohuc vu': 'phục vụ', 'tolet': 'toilet', 'toalet': 'toilet', 'buffe': 'buffet', 'buffee': 'buffet'},
        'diacritics': {'nhân vien': 'nhân viên', 'nhan vien': 'nhân viên', 'khach san': 'khách sạn', 'khách san': 'khách sạn',
                       'phuc vu': 'phục vụ', 'dich vu': 'dịch vụ', 'nhiet tinh': 'nhiệt tình', 'tuyet voi': 'tuyệt vời',
                       'phong oc': 'phòng ốc', 'sach se': 'sạch sẽ'},
        'joined': {'kháchsạn': 'khách sạn', 'nhânviên': 'nhân viên', 'đãrât': 'đã rất'},
        'elongation': {'lunn': 'luôn', 'lunnn': 'luôn', 'ngonnn': 'ngon', 'ngonnnn': 'ngon', 'tìnhhhh': 'tình',
                       'tìnhhh': 'tình', 'xinhhh': 'xinh', 'okkkkk': 'ok', 'okeee': 'ok', 'lắmmmm': 'lắm'},
    }
    contextual = [
        ('nv', 'nhân viên', r'nv\s+(?:thân thiện|nhiệt tình)', 'abbreviation'),
        ('hong', 'không', r'hong\s+(?:có|muốn|đc|được)', 'negation'),
        ('hem', 'không', r'hem\s+(?:có|ngủ)', 'negation'),
        ('kh', 'không', r'kh\s+có\s+gì\s+để\s+chê', 'negation'),
        ('k', 'không', r'k\s+hiểu\s+sao', 'negation'),
        ('dk', 'được', r'không\s+dk\s+sạch\s+sẽ', 'spelling'),
        ('buffer', 'buffet', r'buffer\s+sáng', 'spelling'),
        ('thui', 'thôi', r'thui\s+kệ', 'colloquial'),
        ('mh', 'mình', r'mh\s+(?:có|book|không|khá)', 'abbreviation'),
        ('mk', 'mình', r'(?:định\s+mk|mk\s+book)', 'abbreviation'),
        ('cx', 'cũng', r'mình\s+cx\s+thấy', 'abbreviation'),
        ('j', 'gì', r'hướng\s+dẫn\s+j', 'abbreviation'),
        ('wa', 'qua', r'đi\s+bộ\s+wa\s+đường', 'colloquial'),
        ('r', 'rồi', r'(?:google\s+r\s+bị|khử\s+mùi\s+r\s+còn|ngăn\s+nắp\s+r\s+đặc)', 'abbreviation'),
        ('p', 'phòng', r'(?:mỗi\s+p\s+chỉ|p\s+không\s+sạch|p\s+khách\s+sạn|thẻ\s+p\s+cho|nhận\s+p\s+(?:tr|thì)|dọn\s+p\s+kêu)', 'abbreviation'),
        ('buển', 'biển', r'view\s+buển', 'spelling'),
        ('buền', 'biển', r'ở\s+buền\s+rồi', 'spelling'),
        ('pv', 'phục vụ', r'(?:bạn\s+pv\s+hỗ\s+trợ|pv\s+phòng\s+dễ\s+chịu)', 'abbreviation'),
    ]
    # Reusable phrases manually checked against train. Never restore isolated
    # ambiguous syllables (co, la, ma, o...) or proper names by guessing.
    groups['diacritics'].update({
        'tu nhan vien den khong gian': 'từ nhân viên đến không gian',
        'mn nen thue phong': 'mọi người nên thuê phòng',
        'de co them ho boi': 'để có thêm hồ bơi',
        'o tren tang minh o luon nhe': 'ở trên tầng mình ở luôn nhé',
        'phong rong rai': 'phòng rộng rãi',
        'gan cho': 'gần chợ', 'va lau ca duoi': 'và lẩu cá đuối',
        'lan dau tien': 'lần đầu tiên', 'phuc vu tuyet': 'phục vụ tuyệt',
        'phong oc gon gang': 'phòng ốc gọn gàng', 'day du tien nghi': 'đầy đủ tiện nghi',
        'lan sau di': 'lần sau đi', 'se tiep tuc ung ho': 'sẽ tiếp tục ủng hộ',
        'toi co mot ky nghi': 'tôi có một kỳ nghỉ', 'tai noi day': 'tại nơi đây',
        'bien dep': 'biển đẹp', 'khach san tot': 'khách sạn tốt',
        'nhan vien nhiet tinh': 'nhân viên nhiệt tình',
        'phong oc dep': 'phòng ốc đẹp', 'de dang xuong pho vi gan trung tam': 'dễ dàng xuống phố vì gần trung tâm',
        'nhan vien de thuong': 'nhân viên dễ thương', 'ohuc vu tot': 'phục vụ tốt',
        'bien sach': 'biển sạch', 'phong rong': 'phòng rộng', 'dich vu tuyet voi': 'dịch vụ tuyệt vời',
        'gia vi nhung': 'gia vị nhưng', 'mỗi cai': 'mỗi cái', 'toilet hoi bất tiện': 'toilet hơi bất tiện',
        'sáng thu': 'sáng thứ', 'len boi': 'lên bơi', 'khong cho boi vi lam ve sinh': 'không cho bơi vì làm vệ sinh',
        'vi không có thẻ': 'vì không có thẻ', 'không len lay được': 'không lên lấy được',
        'Vạy ma': 'vậy mà', 'chua lay dum': 'chưa lấy dùm',
        'điẻm trừ': 'điểm trừ', 've để quen dép': 'về để quên dép', 'tieng nhờ': 'tiếng nhờ', 'lấy xuóng dùm': 'lấy xuống dùm',
    })
    # Dictionary keys must be lowercase; context matching remains case-insensitive.
    groups['diacritics'] = {k.lower(): v for k,v in groups['diacritics'].items()}
    rules = []
    entries = [(s, t, g, None) for g, mapping in groups.items() for s, t in mapping.items()]
    entries += [(s, t, g, c) for s, t, c, g in contextual]
    for index, (s, t, g, context) in enumerate(entries):
        pattern = re.compile(r'(?<!\w)' + re.escape(s) + r'(?!\w)', re.I)
        evidence = []
        for i, text in enumerate(texts):
            for m in pattern.finditer(text):
                if context and not any(cm.start() <= m.start() and cm.end() >= m.end() for cm in re.finditer(context, text, re.I)):
                    continue
                evidence.append(dict(sample_index=i, start=m.start(), end=m.end(),
                                     context=text[max(0, m.start()-45):m.end()+60]))
        rule = dict(id=f'v3_{index:03d}', source=s, target=t, group=g,
                    condition=context or 'whole-token/phrase; outside protected spans', evidence=evidence,
                    provenance='train-reviewed' if evidence else 'legacy-curated; no train occurrence')
        if context:
            rule['context'] = context
        rules.append(rule)
    resource = dict(version='rules-v3.1', evidence_source='train.json', source_sha256=file_hash(source),
                    index_base=0, rules=rules,
                    unresolved=['r', 'p', 'vs', 'dc'],
                    preserve_by_design=['kg (unit)', 'HK/FO (hotel departments)', 'proper names', 'English text'],
                    review_phrases=['whole-sentence missing diacritics outside verified train phrases'])
    target = ROOT / 'phobert_common/preprocessing/resources/rules_v3.json'
    target.write_text(json.dumps(resource, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
