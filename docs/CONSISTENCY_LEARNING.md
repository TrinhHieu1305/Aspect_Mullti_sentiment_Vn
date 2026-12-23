# Clean–Noisy Consistency Learning

## Hai view dùng chung model

```text
raw text → normalization → segmentation → tokenizer → PhoBERT → clean logits
                         └→ surface noise → hygiene → segmentation → tokenizer → noisy logits
```

Mặc định dùng normalized_surface: sinh nhiễu trên text đã lexical-normalize,
sau đó chỉ hygiene/tách từ, không áp lexical replacement lần nữa. Dev/test và
inference dùng normalization đầy đủ, không augmentation động. raw_normalized
là đối chứng: sinh nhiễu trên raw rồi qua toàn bộ preprocessing.

Clean là text qua preprocessing, không phải bản sửa có nhãn gold thủ công.
Hai view giữ cùng nhãn và cùng thứ tự 6 aspect; model nhận prefix aspect,
review và 24 đặc trưng raw-text nếu bật --linguistic_features.

## Loss và effective pairs

- pair_mask bật khi token/mask hoặc linguistic features của hai view khác nhau.
- Cặp bật: classification = 0.5 × (CE_clean + CE_noisy).
- Cặp tắt: classification = CE_clean; đóng góp JS bằng 0.
- JS = 0.5 × (KL(p || m) + KL(q || m)), với p/q = softmax(logits/T), m=(p+q)/2.
- L = classification + λ × T² × masked JS, tổng theo aspect rồi trung bình
  **toàn bộ review**. Objective hiện hành: clean-noisy-js-v3.

Cách giảm loss này giữ nguyên trọng số khi thay cách chia microbatch. JS dùng
FP32/log-space; gradient qua cả hai view, không detached teacher. Hai forward
có thể có dropout khác nhau. Batch không có effective pair dùng lại clean
logits, không forward noisy thêm.

pair_mask chỉ xác nhận model nhận đầu vào khác, không chứng minh nhiễu giữ
nguyên nhãn cảm xúc. Phải thẩm định thủ công noise và normalization trước khi
kết luận robustness.

## Noise, cache và guard

Default: teencode, probability 0.5, severity 0.3; tái lập theo seed/sample/epoch.
Bảo vệ URL/email và các dấu hiệu cảm xúc đã khai báo. Typo/bỏ dấu là tùy chọn;
whitespace/Unicode thường bị hygiene triệt tiêu nên có thể không tạo cặp.

Hai view dùng chung tokenizer/VnCoreNLP, bảo vệ emoji supplementary Unicode.
Cache surface và clean tách namespace; identity chứa rule/resource và assets
segmenter. Không đổi preprocessing rồi âm thầm dùng lại checkpoint cũ.

Epoch không có effective pair mặc định dừng trước dev/checkpoint.
--min_effective_pair_ratio đặt ngưỡng bổ sung; --empty_pair_policy warn chỉ
dành cho đối chứng có ghi rõ giới hạn. Không ép sửa câu chỉ để tăng số cặp.

## Chạy và đọc kết quả

Chạy từ thư mục gốc sau khi kích hoạt môi trường Linux/P40 đã cài:

```bash
export ENV_DIR="$(python -c 'import sys; print(sys.prefix)')"

PRETRAINED_MODEL="$PWD/phobert-base-v2" \
VNCORENLP_DIR="$PWD/VnCoreNLP-master" \
OUTPUT_DIR="$PWD/output/C4/seed-0" \
bash train_consistency_p40.sh --linguistic_features
```

Mặc định rules_v3, λ=1, T=1, FP32, 8 epoch, effective batch 8,
accumulation 8, eval batch 1. Hai graph cần được đo VRAM trên GPU thật.

dev_results.jsonl chứa training_objective (loss thành phần, weight, T,
pair_strategy/version), noise_pair_counts (raw/processed/token/feature/effective),
effective_ratio, timing và peak memory. Train loss có JS, eval loss chỉ có CE.

Baseline CE: không bật consistency_learning. Đối chứng C3: bật paired views,
λ=0. C4: paired views với λ=1. Chọn best-dev theo fixed-four macro-F1, test
sau khi chọn; không chọn λ theo noisy test.

Xem [hướng dẫn C0–C4](VN_SCL_IMPLEMENTATION.md) và [README](../README.md).
