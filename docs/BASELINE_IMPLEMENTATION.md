# Baseline: text-only và FCMF trên P40

## Đã xây dựng và kiểm tra được

- `run_text_only.py`: PhoBERT + dropout + classifier dùng chung cho 6 aspect;
  train, validation mỗi epoch, chọn best-dev (epoch sau nếu hòa), test sau khi
  nạp checkpoint tốt nhất, lưu dự đoán và metrics. Không đọc ảnh, ROI CSV hoặc
  JSON nhãn phụ thị giác. Input là aspect + bình luận; output `[B,6,4]`.
- `text_only.py`: Dataset dùng nhãn được chọn rõ ràng. Mặc định `text_label`;
  `--label_field text_img_label` chỉ cho baseline text-input dự đoán cùng mục
  tiêu đa phương thức với FCMF, không gọi đó là annotation thuần văn bản.
- `baseline_data.py`: kiểm tra nhãn, trùng aspect, thống kê lớp và hash split.
  Không tự thay nhãn thiếu bằng nhãn đa phương thức.
- `train_baselines_p40.sh`: chạy riêng text-only, PhoBERT–FCMF, XLM-R–FCMF,
  giữ Image/RoI Encoder ResNet152 và cấu hình baseline multimodal hiện có.
- Checkpoint text-only lưu epoch, state dict, text metadata, label field và
  fingerprints dữ liệu; tokenizer/config/audit và dev/test predictions lưu riêng.
  Không resume optimizer; mỗi lượt mới phải dùng output trống.

## Audit ViMACSA hiện có

| Split | Số mẫu | `text_label` rỗng |
|---|---:|---:|
| Train | 2876 | 187 |
| Dev | 1000 | 68 |
| Test | 1000 | 54 |

Danh sách nhãn rỗng được xử lý thành None cho cả 6 aspect, không loại mẫu.
Đây là chính sách theo schema; cần đối chiếu hướng dẫn annotation nếu danh
sách rỗng thực tế có nghĩa chưa gán nhãn. Không coi ảnh có nhãn là bằng chứng
văn bản cũng có nhãn tương tự. Audit đầy đủ ở `baseline_text_data_audit.json`.

## Setup và chạy

Trên Linux P40, chuẩn bị driver, Java, PhoBERT/VnCoreNLP và data; theo hướng dẫn
setup hiện có. Baseline normalization để off, không augmentation, không gate.

```bash
export ENV_DIR="$PWD/.venv"
bash setup_p40.sh
"$ENV_DIR/bin/python" -m pip install -r requirements-phobert-resnet.txt

# Text-only theo annotation văn bản, không cần ảnh.
bash train_baselines_p40.sh text_only

# Muốn so trực tiếp input text với FCMF trên cùng nhãn đa phương thức:
LABEL_FIELD=text_img_label bash train_baselines_p40.sh text_only

# Hai baseline multimodal, cùng Image/RoI Encoder hiện có:
bash train_baselines_p40.sh phobert
bash train_baselines_p40.sh xlmr
```

Biến cấu hình: ENV_DIR, DATA_DIR, IMAGE_DIR, PHOBERT_MODEL, XLMR_MODEL,
VNCORENLP_DIR, OUTPUT_ROOT, SEED, NUM_TRAIN_EPOCHS. Mặc định epochs 8, seed 0,
FP32, effective batch 8/accumulation 8, eval batch 1, AdamW 3e-5, warmup 0.1.
Text-only gộp sáu aspect trong một encoder batch nên VRAM khác FCMF; cần kiểm
tra trên P40. `NUM_TRAIN_EPOCHS=1` cho smoke test nhưng vẫn dùng toàn split.

```bash
for seed in 0 1 2; do
  SEED="$seed" bash train_baselines_p40.sh text_only
done
```

Artifact của text-only tại `output/baselines/text_only-text_label/seed-0/`:
`seed_0_text_only_model.pth`, `tokenizer/`, `run_config.json`,
`text_metadata.json`, `data_audit.json`, `dev_results.jsonl`,
`epoch_metrics.csv`, `test_results.json`, `results.txt`, predictions JSONL.
Metrics là macro trên các lớp quan sát của từng aspect (gồm None), rồi trung
bình 6 aspect, theo reporting hiện có. Loss là tổng 6 CE, không so với CE một
aspect. Timing/throughput/peak train memory lưu trong dev JSONL.

Đánh giá lại best-dev checkpoint bằng cùng label field và preprocessing:

```bash
"$ENV_DIR/bin/python" run_text_only.py \
  --data_dir . --pretrained_model phobert-base-v2 \
  --vncorenlp_dir VnCoreNLP-master --label_field text_label \
  --output_dir output/baselines/text_only-text_label/seed-0 --do_eval
```

## Tái thực nghiệm gốc và bằng chứng hiện có

Folder `output/seed-0-fcmf` hiện có 3 component checkpoint và dev/test metrics.
`baseline_existing_artifacts.json` ghi inventory và epoch/F1; thiếu config và
metadata đi kèm nên chưa xác minh được encoder/config thực sự hoặc tính khớp
checkpoint. Không gán các metrics cũ thành kết quả của code mới.

Script xlmr chạy baseline theo trainer hiện tại (FP32, accumulation, CNN
no_grad), không phải tái lập tuyệt đối mọi chi tiết notebook gốc (ví dụ FP16,
batch size). Để tuyên bố tái lập paper phải đối chiếu cấu hình/tài nguyên và
chạy lại, lưu đủ bằng chứng.

```bash
python check_baseline_artifacts.py \
  --run-dir output/baselines/text_only-text_label/seed-0 \
  --kind text_only --output baseline_inventory.json
```

Inventory chỉ kiểm tra file/config/metrics, không xác nhận nội dung tensor
hay inference. Cần nạp checkpoint và evaluate thật trước khi xác nhận.

## Trạng thái kiểm chứng ở máy hiện tại

Đã kiểm tra label parsing/audit trên split thật và cú pháp Python/Bash.
Có regression tests text-only forward/backward và weight roundtrip dùng
encoder nhỏ; cần môi trường có torch để chạy. Python hiện tại thiếu torch và
py_vncorenlp; các môi trường ML/Java portable dùng ở phiên trước không còn
ở đường dẫn cũ. Chưa chạy mới baseline train/dev/test hoặc inference GPU.
Code từ chối tự chạy CPU khi thiếu CUDA, trừ khi truyền `--no_cuda` rõ ràng.
