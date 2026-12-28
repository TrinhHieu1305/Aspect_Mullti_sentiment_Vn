# Nội dung 1: PhoBERT tăng cường, C0–C4

## Sweep cường độ nhiễu C4

Launcher `train_VN_SCL_noise_sweep.sh` chạy tuần tự 0%, 10%, 30%, 50%, 100%,
mặc định seed 0/1/2 và 8 epoch (15 lượt train). Mức 0% dùng C2 với 24 đặc trưng,
chỉ học CE trên văn bản sạch, tắt augmentation và consistency. Bốn mức còn lại
dùng C4. Chọn thư mục output mới để giữ nguyên kết quả sweep cũ.
Với C4, xác suất tạo view nhiễu
là 1.0; mỗi mẫu chọn một trong năm loại: mất dấu, lỗi gõ, teencode, khoảng
trắng, Unicode. Phần trăm là cường độ tại vị trí đủ điều kiện, không phải
tỷ lệ ký tự thực tế thay đổi. Nhãn được giữ nguyên; một số nhiễu có thể bị
normalization loại bỏ.

```bash
# Dùng các biến ENV_DIR, DATA_DIR, PHOBERT_DIR, VNCORENLP_DIR như bên dưới.
# Chỉ in kế hoạch, không train hoặc tạo output.
bash train_VN_SCL_noise_sweep.sh

# Thử luồng đầy đủ năm mức với một seed, một epoch, output riêng.
OUTPUT_ROOT="$PWD/output/noise_trial" \
  bash train_VN_SCL_noise_sweep.sh --seeds 0 --epochs 1 --execute

# Chính thức: preflight GPU/tài nguyên trước khi train.
OUTPUT_ROOT="$PWD/output/noise_official" \
  bash train_VN_SCL_noise_sweep.sh --execute

# Tiếp tục cùng cấu hình/output: bỏ qua tác vụ đã hoàn tất và kiểm tra hash.
OUTPUT_ROOT="$PWD/output/noise_official" \
  bash train_VN_SCL_noise_sweep.sh --execute --resume

# Tổng hợp lại, không nạp model hoặc yêu cầu GPU.
python run_VN_SCL_noise_sweep.py --output_root output/noise_official --summarize
```

Mỗi checkpoint best-dev được đánh giá trên test gốc (0%) và bốn test nhiễu trộn
cố định dùng chung (seed 1729), tổng cộng 75 đánh giá. Test nhiễu được tạo
trước train từ test gốc, giữ số mẫu/nhãn, lưu fingerprint và số mẫu thực sự
thay đổi trong `suite/manifest.json`. Dev vẫn là dữ liệu gốc.

Output: `noise-000/seed-0/` (tương tự các mức/seed khác) lưu artifact chuẩn;
`logs/` lưu log từng tác vụ; `pipeline_status.json` lưu trạng thái và identity.
`noise_results.csv` chứa kết quả từng seed; `noise_summary.csv` chứa trung
bình/độ lệch chuẩn mẫu cho Precision, Recall, macro-F1 và F1 giảm so với test
gốc, chung và từng aspect. `noise_summary.json` liệt kê cả tác vụ thiếu/lỗi.
Nhóm chưa đủ seed được đánh dấu; độ lệch chuẩn chỉ có khi có ít nhất hai seed.
`f1_drop = F1(test gốc) - F1(test nhiễu)` của cùng checkpoint/seed; số âm
nghĩa là F1 trên test nhiễu cao hơn test gốc. Báo cáo không phụ thuộc thứ tự
tác vụ. Nếu preflight bị chặn, vẫn có báo cáo tổng hợp với danh sách tác vụ
chưa chạy và CSV rỗng có đủ tiêu đề; đọc nguyên nhân trong `preflight.json`.

Lỗi sẽ dừng pipeline. Khi `--resume`, lượt train dở được đổi tên sang thư mục
`*-interrupted-*` để bảo toàn trước khi train lại từ đầu; không resume optimizer.
Giữ nguyên seed, epoch, đường dẫn, dữ liệu và source khi tiếp tục. Không tự
ghi đè output cũ; chọn output mới khi đổi cấu hình. Không chạy đồng thời hai
launcher vào cùng output. Có thể đặt `RESEARCH_PYTHON` để chọn Python cụ thể.

Pipeline hiện hành dùng `off` hoặc `rules_v3` (tài nguyên rules-v3.1). Không
nạp lại checkpoint rules_v1/v2 bằng v3; cần huấn luyện lại. Nội dung 1 không
cần ảnh, ROI, nhãn phụ thị giác hoặc checkpoint ResNet.

## Kiến trúc và protocol

Text → normalization → VnCoreNLP → tokenizer → PhoBERT → token đầu theo
từng aspect → linguistic enhancement (nếu bật) → dropout → classifier 4 lớp.
Đầu vào có prefix aspect, tối đa 170 token; đầu ra `[B,6,4]`.

24 đặc trưng được lấy từ text gốc trước lexical normalization: phủ định,
cường độ, emoji, dấu câu, hình thức và độ dài. Scaler chỉ fit trên train.
Projection/gate cộng residual có giới hạn norm vào biểu diễn text; scaler,
schema và fingerprint extractor được lưu trong checkpoint v3.

| Cấu hình | Normalization | Features | Hai view | JS weight |
|---|---|---|---|---|
| C0_basic | off | không | không | — |
| C1_normalized | rules_v3 | không | không | — |
| C2_features | rules_v3 | có | không | — |
| C3_paired_ce | rules_v3 | có | có | 0 |
| C4_enhanced | rules_v3 | có | có | 1 |

Cặp noisy được tạo trên normalized surface rồi chỉ hygiene/tách từ, tránh
lexical normalization xóa nhiễu. `pair_mask` bật khi token/mask hoặc feature
thay đổi. Với cặp hiệu dụng: CE trung bình hai view + λ·T²·JS; cặp không hiệu
dụng chỉ có CE clean. Loss tổng 6 aspect và trung bình **toàn bộ review**,
kể cả JS đã mask. Objective `clean-noisy-js-v3` bảo đảm loss/gradient không
phụ thuộc cách chia microbatch; khác v2 khi một batch có cả cặp bật/tắt.
Accumulation được cân theo số review thực tế trong từng cửa sổ, kể cả batch cuối.

Primary target `text_label`; nhãn rỗng hiện quy ước 6 aspect None, cần đối chiếu
annotation khi báo cáo. Primary metric fixed-four macro-F1 trung bình 6 aspect;
best-dev (hòa điểm chọn epoch sau), test sau khi chọn. Metric observed được báo riêng.

## Chạy P40

Chuẩn bị Linux/Python 3.10 theo `setup_p40.sh`, Java/VnCoreNLP, PhoBERT local
và ba split JSON. Các lệnh dưới chạy từ thư mục gốc dự án.

```bash
export ENV_DIR="$PWD/.venv"
export PHOBERT_DIR="$PWD/phobert-base-v2"
export VNCORENLP_DIR="$PWD/VnCoreNLP-master"

# Regression: có test skip cũng trả exit code 1, không coi là đã kiểm chứng.
"$ENV_DIR/bin/python" scripts/verify_VN_SCL.py

# Preflight chỉ cho text; exit 2 khi thiếu dependency, assets, dữ liệu hoặc CUDA.
"$ENV_DIR/bin/python" research_preflight.py --text_only \
  --data_dir . --model "$PHOBERT_DIR" --vncorenlp "$VNCORENLP_DIR" \
  --output content1_preflight.json

# Một cấu hình đầy đủ C4, seed 0.
PRETRAINED_MODEL="$PHOBERT_DIR" SEED=0 \
OUTPUT_DIR="$PWD/output/content1_single/C4/seed-0" \
  bash train_consistency_p40.sh --linguistic_features

# Lập manifest C0–C4, chưa train: 15 training + 226 evaluation/preparation tasks.
"$ENV_DIR/bin/python" run_full_research.py --content content1 \
  --data_dir . --model "$PHOBERT_DIR" --vncorenlp "$VNCORENLP_DIR" \
  --output_root output/content1_matrix

# Train C0–C4, 3 seed, đánh giá test clean và 5 loại × 3 mức nhiễu.
RESEARCH_CONTENT=content1 OUTPUT_ROOT="$PWD/output/content1_matrix" \
  bash train_research_p40.sh

# Chỉ train + test clean: thêm --stage train; chạy robustness sau bằng --stage evaluate.
# Khi bị gián đoạn: --resume bỏ qua TASK hoàn tất; không resume optimizer/epoch.
```

Mặc định 8 epoch, LR 3e-5, AdamW, warmup 10%, FP32, microbatch 1,
accumulation 8, eval batch 1, seed 0/1/2. Không dùng test để chỉnh λ hoặc từ điển.
Output của mỗi lượt train mới phải rỗng; lượt thất bại giữa chừng cần được giữ
lại để chẩn đoán rồi chọn output mới, không ghi đè checkpoint.

## Kết quả và chuyển checkpoint

Mỗi run lưu `run_config.json`, `text_metadata.json`, tokenizer,
`data_audit.json`, scaler khi bật features, `dev_results.jsonl`,
`test_results.json`, prediction JSONL và `seed_<seed>_text_only_model.pth`.
Log dev có loss thành phần, số cặp raw/processed/token/feature/effective,
thời gian và peak VRAM. Epoch không có cặp hiệu dụng mặc định dừng trước lưu checkpoint.

Runner tạo summary JSON/CSV và biểu đồ từ artifact thực tế; seed thiếu được
báo rõ. Eval-only phải truyền cùng normalization/label/seed và tài nguyên như
run gốc; identity hoặc fingerprint dữ liệu khác sẽ bị từ chối.

Nội dung 2 lấy checkpoint C4 cùng seed, kiểm tra identity, train fingerprint,
consistency weight > 0 và số cặp hiệu dụng > 0; chuyển strict encoder,
enhancement, classifier. F2–F5 khi không có visual phải khớp text logits ở eval.

Smoke bằng encoder nhỏ chỉ xác minh đường tính toán, không thay thế training
pretrained hoặc đo VRAM thực tế trên P40, không tạo kết quả F1 nghiên cứu.
Các thư mục `.venv-content1*` là môi trường kiểm thử Windows local; không copy
chúng lên server Linux, tạo môi trường mới bằng setup P40.

## Kiểm chứng local ngày 2026-12-02

- Regression: 69 tests passed, 0 errors/failures/skipped.
- Optimizer smoke: 14/14 cấu hình passed, gồm C0–C4 và các đối chứng nội dung 2.
- Bash syntax hai launcher: passed; manifest text-only: 15 train + 226 evaluation/preparation tasks.
- CPU Windows: Python 3.12, torch 2.15.0+cpu, transformers 4.40.2. Đây không
  phải môi trường Linux/P40 đã pin; phải chạy verifier lại trong môi trường server.
- Preflight local dừng đúng vì thiếu Java, py_vncorenlp/jnius và CUDA.

Bằng chứng máy đọc: [verification_summary.json](../output/content1_validation/verification_summary.json).
Log regression, optimizer smoke và preflight nằm cùng thư mục.

## Kiểm thử precision theo luồng ztx2

Trainer FCMF bật CUDA autocast/GradScaler trong train khi truyền --fp16;
dev/test vẫn dùng model FP32 trên cùng GPU, ngoài autocast. Không đưa tensor
FP16 vào CPU để mô phỏng luồng này. Các trainer run_text_only.py và
run_TCVA.py hiện vẫn dùng FP32, chưa có tùy chọn AMP.

Verifier kiểm tra ROI với CPU FP32; khi có CUDA, kiểm tra thêm CUDA FP32 và
CUDA FP16 (autocast, mask ROI, đối chiếu FP32 và backward). Mã attention không
tự chuyển CPU FP16 sang FP32. Phần mask ROI hiện hành được giữ, không thay
bằng implementation ztx2 cũ vốn chưa xử lý đầy đủ ROI rỗng.

Trên server P40 chạy:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/verify_VN_SCL.py --require-cuda
```

--require-cuda dừng ngay nếu CUDA hoặc phép nhân CUDA FP16 không hoạt động.
Chạy trên máy không GPU vẫn kiểm tra CPU FP32 và ghi rõ CUDA FP16 chưa được
kiểm chứng. Các bảng DEV/TEST của verifier dùng dữ liệu/model nhỏ trong test,
không phải F1 của một lượt train pretrained ViMACSA. Không cần cài lại Torch/CUDA.

## Chuẩn hóa `robust_v2`

Các profile `full`, `conservative`, `extended` chỉ thay những từ có trong danh
sách cố định. `robust_v2` thêm bộ khôi phục theo ngữ cảnh trong
`phobert_common/preprocessing/restoration.py`:

- Mất dấu: chọn từ có dấu theo tần suất từ và cặp từ, chỉ đếm trên train.
- Lỗi gõ: sửa hai chữ liền nhau bị đảo. Sửa một chữ thiếu, thừa hoặc sai chỉ khi
  từ có ký tự tiếng Việt nhưng không phải âm tiết hợp lệ (`phònv`, `khôbg`).
- Teencode: thêm `đc`, `wf`, `cf`, `rs`, `gđ` và các viết tắt có ngữ cảnh.

Từ chỉ được sửa khi xác suất đạt 0,9, hoặc 0,97 nếu có cách đọc mang cảm xúc hay
phủ định. Sau khi đổi train, chạy `python scripts/build_restoration.py`.

Giới hạn: bộ này sửa đúng kiểu nhiễu của benchmark tổng hợp, chưa đo trên tập lỗi tự
nhiên có nhãn. Trên dev gốc vẫn có từ đúng bị sửa sai, ví dụ `đèn ngay đầu giường`
thành `ngày`. Thiếu chữ làm từ thành một âm tiết khác thường không sửa được.

## Chuẩn hóa `robust_v3` (ứng viên thứ tư của C1)

`robust_v3` thay `robust_v2` trong danh sách ứng viên C1, nên số lượt train không
đổi. `robust_v2` vẫn giữ nguyên để đọc checkpoint cũ. Bản mới nằm trong
`phobert_common/preprocessing/restoration_v3.py`, dùng chung luật và số đếm từ
train với `robust_v2`, chỉ khác cách quyết định khôi phục dấu:

- Ước lượng tỷ lệ mất dấu của từng bình luận từ số từ còn dấu và số từ có khả
  năng đã mất dấu. Câu gõ không dấu được khôi phục mạnh hơn, câu đủ dấu gần như
  giữ nguyên. Xem giá trị này bằng `RateRestorer.loss_rate(text)`.
- Khôi phục cả từ một chữ cái như `o` thành `ở`.
- `hong` được đổi thành `không`. Ngoại lệ, giữ nguyên: nghĩa "hồng" (hoa hong, màu
  hong), nghĩa "hỏng" (bị hong, hư hong, hoặc `hong` đứng cuối cụm từ) và tên riêng
  (Hong Phat). `robust_v2` không có thay đổi này.
- Từ thường cần xác suất 0,8. Từ có cách đọc mang cảm xúc hoặc phủ định vẫn cần 0,97.

Tham số được chọn trên phần giữ lại của train. Kết quả trên 1.000 bình luận dev,
tính theo phần trăm số từ bị mất dấu:

| Mức mất dấu | `robust_v2` đúng | `robust_v3` đúng | `robust_v2` sai | `robust_v3` sai |
|---|---:|---:|---:|---:|
| 30% | 83,8 | 88,3 | 1,1 | 1,7 |
| 50% | 83,0 | 88,4 | 1,2 | 1,8 |
| Toàn bộ câu | 81,9 | 89,1 | 1,2 | 1,9 |

Phần còn lại được giữ nguyên không dấu. Noise sweep mặc định vẫn dùng `full`. Để
dùng bản mới, thêm `--normalization_profile robust_v3` và một `OUTPUT_ROOT` mới:

```bash
OUTPUT_ROOT="$PWD/output/noise_robust_v3" bash train_VN_SCL_noise_sweep.sh \
  --normalization_profile robust_v3 --execute
```
