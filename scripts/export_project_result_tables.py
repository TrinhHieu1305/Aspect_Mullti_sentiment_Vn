"""Export project evidence tables and a static architecture figure."""
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/project_results_20261207'
OUT.mkdir(parents=True, exist_ok=True)
analysis_path = ROOT / 'reports/content1_analysis_20261206/analysis.json'
a = json.loads(analysis_path.read_text(encoding='utf-8'))
source = Path(a['source_root'])
for item in a['inventory']:
    assert hashlib.sha256((source / item['file']).read_bytes()).hexdigest() == item['sha256']
models = sorted({r['model'] for r in a['aggregate']})
aspects = ['Location', 'Food', 'Room', 'Facilities', 'Service', 'Public_area']
runs = {(m, s): json.loads((source / 'content1' / m / f'seed-{s}' / 'test_results.json').read_text(encoding='utf-8')) for m in models for s in range(3)}
wb = Workbook()
wb.remove(wb.active)


def sheet(name, headers, rows):
    ws = wb.create_sheet(name)
    ws.append(headers)
    for row in rows:
        ws.append(row)
    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.fill = PatternFill('solid', fgColor='17365D')
        cell.font = Font(color='FFFFFF', bold=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical='top', wrap_text=True)
            if isinstance(cell.value, float):
                cell.number_format = '0.000'
    for col in ws.columns:
        width = min(75, max(16, max(len(str(c.value or '')) for c in col) + 2))
        ws.column_dimensions[get_column_letter(col[0].column)].width = width
    return ws


sheet('Readme', ['Mục', 'Giải thích'], [
    ['Ngày tổng hợp', '2026-12-07; kiểm tra artifact đang có trong workspace'],
    ['Nguồn chính', str(source)], ['Phân tích', str(analysis_path)],
    ['Phạm vi', '15 run (C0–C4 × 3 seed), 240 đánh giá test; không có run mới được huấn luyện khi xuất báo cáo.'],
    ['Metric', 'vi-sentiment-fixed4-v1; text_label; macro 4 lớp trong mỗi aspect rồi trung bình đều 6 aspect.'],
    ['Đơn vị', 'P/R/F1 là phần trăm; chênh lệch là điểm phần trăm. SD mẫu ddof=1 qua 3 seed, không phải khoảng tin cậy.'],
    ['Chọn checkpoint', 'Best-dev; không chọn seed theo test.'],
    ['Nội dung 2', 'Chưa có kết quả thực nghiệm TCVA trong workspace. Ô trống không phải 0.'],
    ['FCMF lịch sử', 'F1 80.176% ở seed 0 thiếu metric_protocol/label_field; không xếp hạng cùng C0–C4.'],
    ['Giới hạn', '3 seed; một realization nhiễu/điều kiện; không có kiểm định ý nghĩa thống kê.'],
    ['Nhãn rỗng', 'Quy ước 6 aspect None; ý nghĩa annotation cần xác minh.'],
])
config = [
    ['C0', 'Off', False, False, None], ['C1', 'rules_v3', False, False, None],
    ['C2', 'rules_v3', True, False, None], ['C3', 'rules_v3', True, True, 0],
    ['C4', 'rules_v3', True, True, 1]]
sheet('Configurations', ['Model', 'Normalization', '24 features', 'Paired CE', 'JS weight'], config)
overall = []
for m in models:
    vals = []
    for metric in ['precision_score', 'recall_score', 'f_score']:
        v = [100*runs[m, s][metric] for s in range(3)]
        vals.extend([mean(v), stdev(v)])
    overall.append([m[:2]] + vals)
sheet('Overall', ['Model', 'Precision mean %', 'Precision SD', 'Recall mean %', 'Recall SD', 'F1 mean %', 'F1 SD'], overall)
sheet('Per_seed', ['Model', 'Seed', 'Epoch (zero-based)', 'Precision %', 'Recall %', 'F1 %'], [
    [m[:2], s, runs[m,s]['epoch']] + [100*runs[m,s][k] for k in ['precision_score','recall_score','f_score']]
    for m in models for s in range(3)])
aspect_rows = []
for m in models:
    for aspect in aspects:
        vals = []
        for idx in range(3):
            v = [100*runs[m,s]['aspects'][aspect][idx] for s in range(3)]
            vals.extend([mean(v), stdev(v)])
        aspect_rows.append([m[:2], aspect] + vals)
sheet('Aspect_PRF', ['Model', 'Aspect', 'Precision mean %', 'Precision SD', 'Recall mean %', 'Recall SD', 'F1 mean %', 'F1 SD'], aspect_rows)
sheet('Aspect_C4_vs_C0', ['Aspect', 'C0 F1 %', 'C0 SD', 'C4 F1 %', 'C4 SD', 'Delta pp'], [
    [aspect] + [v for m in [models[0], models[-1]] for r in a['aggregate'] if r['model']==m and r['kind']=='clean' and r['aspect']==aspect for v in [100*r['mean_f1'],100*r['sample_std_f1']]] +
    [100*(next(r['mean_f1'] for r in a['aggregate'] if r['model']==models[-1] and r['kind']=='clean' and r['aspect']==aspect)-next(r['mean_f1'] for r in a['aggregate'] if r['model']==models[0] and r['kind']=='clean' and r['aspect']==aspect))]
    for aspect in aspects])
sheet('Ablation', ['Comparison', 'Mean delta pp', 'Paired SD pp', 'Positive seeds', 'Seed 0 delta pp', 'Seed 1 delta pp', 'Seed 2 delta pp'], [
    [r['comparison'],100*r['mean_delta'],100*r['sample_std_delta'],r['positive_seeds']] + [100*r[f'seed{s}_delta'] for s in range(3)]
    for r in a['paired_ablation'] if r['kind']=='clean' and r['aspect']=='ALL'])
sheet('Robustness', ['Model','Noise','Severity','Mean F1 %','SD','Clean-to-noisy drop pp'], [
    [r['model'][:2],r['kind'],r['severity'],100*r['mean_f1'],100*r['sample_std_f1'],100*r['mean_drop']]
    for r in a['aggregate'] if r['aspect']=='ALL'])
sheet('Robustness_aspect', ['Model','Aspect','Noise','Severity','Mean F1 %','SD','Clean-to-noisy drop pp'], [
    [r['model'][:2],r['aspect'],r['kind'],r['severity'],100*r['mean_f1'],100*r['sample_std_f1'],100*r['mean_drop']]
    for r in a['aggregate'] if r['aspect']!='ALL'])
profiles = json.loads((ROOT/'configs/content2_tcva.json').read_text(encoding='utf-8'))
sheet('Content2_status', ['Profile', 'Flags', 'Status'], [[k, ' '.join(v), 'Chưa có kết quả thực nghiệm'] for k,v in profiles.items()])
dest = OUT / 'Bang_ket_qua_du_an.xlsx'
wb.save(dest)
assert load_workbook(dest, read_only=True).sheetnames == wb.sheetnames

# Static scientific architecture figure: solid arrows are data flow, dashed training only.
fig, ax = plt.subplots(figsize=(16, 11))
ax.set(xlim=(0,16), ylim=(0,11))
ax.axis('off')

def box(x,y,w,h,text,color='#e8f0fa'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',facecolor=color,edgecolor='#345070'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)

def arrow(x1,y1,x2,y2,dashed=False):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',color='#345070',lw=1.5,linestyle='--' if dashed else '-'))

ax.text(.2,10.6,'A. CONTENT 1 — evaluated: C0–C4, 3 seeds, 240 test evaluations',fontsize=15,fontweight='bold')
box(.3,8.5,2,1,'Vietnamese review\n(raw text)')
box(3,8.5,2.6,1,'Normalization\n+ word segmentation')
box(6.3,8.5,2.6,1,'Aspect prefix + tokenizer\nPhoBERT (shared)')
box(9.6,8.5,2.6,1,'Text representation\n+ gated linguistic cues')
box(13,8.5,2.6,1,'Dropout + classifier\n6 aspects × 4 classes')
for aa,bb in [(2.3,3),(5.6,6.3),(8.9,9.6),(12.2,13)]:arrow(aa,9,bb,9)
box(.3,6.6,2.6,1,'24 raw-text features\nTrain-fitted scaler')
arrow(1.3,8.5,1.3,7.6)
arrow(2.9,7.1,10.9,8.5)
box(4.1,6.4,4.5,1.2,'Training only: teencode noisy view\nfrom normalized surface\nShared encoder / enhancement / classifier','#fff1d7')
arrow(4.3,8.5,5.4,7.6,True)
box(10,6.4,5.4,1.2,'C3: clean + noisy cross-entropy\nC4: paired cross-entropy + aspect-level JS\nConsistency applies to effective pairs','#fff1d7')
arrow(8.6,7,10,7,True)
arrow(14.3,8.5,13.7,7.6,True)
ax.text(.3,5.8,'C0: basic text | C1: + normalization | C2: + 24 features | C3: + paired CE | C4: + JS consistency',fontsize=11)
ax.plot([.2,15.8],[5.4,5.4],color='#b0b0b0')
ax.text(.2,4.9,'B. CONTENT 2 — implemented TCVA extension; no experimental results available',fontsize=15,fontweight='bold')
box(.4,3,3.2,1,'C4 text checkpoint\n+ optional aspect attention')
box(.4,1.2,3.2,1,'Images + RoI crops\nFrozen ResNet152')
box(4.6,1.2,3,1,'Visual projection\nText/aspect-guided pooling')
box(8.5,1.7,3.3,1.7,'Adaptive visual gate\n+ relevance heads\n+ modality masks/dropout','#e5f2e6')
box(12.8,3,2.8,1,'Text residual\n+ visual support')
box(12.8,1.1,2.8,1,'Shared classifier\n6 aspects × 4 classes')
arrow(3.6,1.7,4.6,1.7)
arrow(7.6,1.7,8.5,2.2)
arrow(3.6,3.5,8.5,3)
arrow(3.6,3.8,12.8,3.8)
arrow(11.8,2.6,12.8,3.3)
arrow(14.2,3,14.2,2.1)
ax.text(.4,.5,'Solid arrows: data flow. Dashed arrows: training objectives. No image/RoI support: retain the current text representation.',fontsize=10)
fig.tight_layout()
for ext in ['png','svg']:
    fig.savefig(OUT/f'So_do_cau_truc_mo_hinh.{ext}',dpi=200,bbox_inches='tight')
plt.close(fig)
verification = {'source':str(source),'evaluations_hash_checked':len(a['inventory']),'workbook_sheets':wb.sheetnames,'rows':{ws.title:ws.max_row-1 for ws in wb},'figure':['So_do_cau_truc_mo_hinh.png','So_do_cau_truc_mo_hinh.svg']}
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(overall))
print(dest)
