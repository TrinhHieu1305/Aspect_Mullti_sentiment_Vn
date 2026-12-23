# Nội dung 2 — Text-Centric Visual-Assisted Sentiment Analysis

## Chuyển mục tiêu Text → Text–Image và đối chứng loss (08/12/2026)

Chế độ cũ vẫn mặc định text_label. Với thực nghiệm mới, nội dung 1 tiếp tục
train text_label; nội dung 2 bật --label_field text_img_label --cross_label_transfer.
Chế độ này giữ encoder, enhancement và scaler từ C4, nhưng giữ classifier mới
khởi tạo cho nhãn đích. Các kiểm tra fingerprint, tokenizer, preprocessing và
bằng chứng consistency nguồn vẫn bắt buộc như trước. text_transfer.json lưu
source_label_field, target_label_field và classifier_transfer=fresh_target_head.

Đổi nhãn không bảo đảm cân bằng: tập train local có Public_area Negative=63,
Positive=1509; Location Neutral=58, None=2067. Chọn text_img_label vì mục tiêu
cảm xúc đa phương thức, không dùng việc đổi nhãn như một kỹ thuật cân bằng mẫu.
Export đã giữ cả hai trường nhãn nên không cần sửa dataset hay ghi đè file gốc.

Ba loss hỗ trợ là ce, weighted_ce và focal. Weighted CE dùng trọng số từng
aspect/lớp w=N/(K_present*n_class), lớp vắng nhận 0; chỉ tính từ train rồi lưu
trong contract checkpoint. Reduction là mean(w*CE) theo số mẫu, không chia
theo tổng trọng số từng microbatch, để giữ accumulation nhất quán. Focal dùng
(1-p_target)^gamma*CE, gamma mặc định 2, không kèm alpha weighting; gamma=0
trở thành CE. Dev/test luôn tính unweighted CE và metric fixed-four; chọn loss
bằng dev Macro-F1, không so sánh trực tiếp giá trị train loss giữa ba mục tiêu.
Đây là đối chứng kỹ thuật, không phải đóng góp khoa học chính.

Ví dụ chạy trước full và text-only qua ba loss, ba seed (18 train), trong output
mới khác các run text_label đang có. Các biến đường dẫn như phần hướng dẫn dưới.

```bash
export C2_ROOT="$PWD/output/content2_textimage_loss_$(date +%Y%m%d_%H%M%S)"
C2_ARGS=(
  --content1_root "$C1_ROOT"
  --data_dir "$DATA_DIR" --image_dir "$IMAGE_DIR"
  --model "$PHOBERT_DIR" --vncorenlp "$VNCORENLP_DIR"
  --processed_data_dir "$PROCESSED_DIR" --output_root "$C2_ROOT"
  --label_field text_img_label --cross_label_transfer
  --models TCVA_full TCVA_text_only
  --losses ce weighted_ce focal --focal_gamma 2
  --seeds 0 1 2 --epochs 8
)
python run_two_contents.py "${C2_ARGS[@]}" --stage train --execute
python run_two_contents.py "${C2_ARGS[@]}" --stage evaluate --execute
python run_two_contents.py "${C2_ARGS[@]}" --stage summarize
```

Profiles được thêm suffix _ce/_weighted_ce/_focal khi chạy nhiều loss. Bỏ
--execute để chỉ lập kế hoạch. Dùng đủ 9 profiles × 3 losses × 3 seeds sẽ có
81 train và 1620 evaluation, nên cần cân nhắc thời gian P40 trước khi mở rộng.
Với launcher một run, thêm --label_field text_img_label --cross_label_transfer
--sentiment_loss weighted_ce (hoặc ce/focal). Không so F1 nội dung 1 text_label
với F1 nội dung 2 text_img_label như mức cải thiện trực tiếp; baseline text-only
của nội dung 2 phải fine-tune trên cùng text_img_label.

Source mới mở rộng đường F2–F5, giữ nguyên baseline FCMF, Image Encoder,
RoI Encoder và output cũ. F0–F5 vẫn chạy được như trước khi không bật cờ mới.
Không có Implicit Aspect, GNN hoặc Generative Learning.

## Kiến trúc và dữ liệu

1. PhoBERT và linguistic enhancement từ checkpoint C4 tạo H_text.
2. Aspect attention tùy chọn đọc token sequence theo từng khía cạnh. Residual
   khởi tạo bằng 0: ngay sau chuyển checkpoint, logits text khớp nguồn C4.
3. ResNet152/ROI dùng weights ImageNet V2, frozen parameters và eval BatchNorm.
   Các encoder không bị thay kiến trúc; visual projection đưa 2048 về hidden size.
4. Text/aspect-guided pooling chọn patches/ROI. Adaptive gate và ba relevance
   heads điều tiết visual residual; tổng norm phần bổ trợ không quá 0,5 norm text.
5. Modality masks xử lý thiếu Image/ROI; không visual thì classifier nhận đúng
   biểu diễn text hiện tại. Modality dropout chỉ hoạt động trong train.
6. Shared classifier dự đoán 4 lớp cho từng trong 6 aspect.

Relevance loss dùng nhãn yếu: record khớp là positive, donor train cùng aspect
là negative. Đây không phải xác suất relevance đã calibration. Donor detach,
reset mỗi epoch và không lấy từ dev/test. Cần thẩm định riêng chất lượng visual.

Dataset gốc luôn giữ nguyên. Export mới giữ comment gốc để trích raw features,
thêm normalized_comment cho segmentation mà không lexical-normalize lần nữa.
Manifest chứa source/hash/count từng split và identity normalizer. Trainer từ
chối processed data sửa nhãn, raw record, thứ tự, hash hoặc preprocessing.
Scaler được lấy từ C4, không fit lại trên dev/test.
DATA_DIR luôn chỉ tới split gốc; --processed_data_dir chỉ tới bản export riêng.
Không dùng thư mục export làm DATA_DIR, vì fingerprint phải khớp checkpoint C4.

ROI được crop từ ảnh như trước. Với đầu vào có crop độc lập, có thể khai báo:

```json
{"comment":"phòng sạch", "list_img":[], "text_label":["Room#Positive"],
 "roi_files":[{"file":"crop.png", "box":[0.1,0.8,0.2,0.9], "image_slot":0,"roi_slot":0}]}
```

Box theo [x1,x2,y1,y2], chuẩn hóa [0,1]. Slot phải trong giới hạn num_imgs/num_rois.
File khai báo có nhưng hỏng/mất vẫn báo lỗi. Nếu dùng schema này cho train,
checkpoint C4 phải có cùng fingerprint split; không sửa train gốc sau khi đã train C4.
Inference hỗ trợ record ROI-only mà không cần sửa dataset train.

## Chạy trên server Linux/P40

Chạy từ gốc dự án với môi trường đã cài thư viện; không cài lại nếu đã sẵn sàng.
Thay C1_ROOT bằng thư mục kết quả C0–C4 của bạn.

```bash
export ENV_DIR="$(python -c 'import sys; print(sys.prefix)')"
export CUDA_VISIBLE_DEVICES=0
export DATA_DIR="$PWD"
export IMAGE_DIR="$PWD/image/image"
export PHOBERT_DIR="$PWD/phobert-base-v2"
export VNCORENLP_DIR="$PWD/VnCoreNLP-master"
export C1_ROOT="$PWD/output/content1_official_20261203_100937"
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/pretrained/torch"

# Xuất split mới, không ghi đè thư mục đã tồn tại.
python prepare_TCVA_data.py --data_dir "$DATA_DIR" \
  --output_dir output/content2_clean

# Regression và smoke kỹ thuật (không tạo F1 nghiên cứu).
python scripts/verify_VN_SCL.py --require-cuda
python scripts/smoke_TCVA.py --device cuda --output output/content2_cuda_smoke.json

# Một seed, một epoch pretrained thật trước khi chạy toàn ma trận.
export TEXT_CHECKPOINT="$C1_ROOT/content1/C4_enhanced/seed-0/seed_0_text_only_model.pth"
SEED=0 NUM_TRAIN_EPOCHS=1 OUTPUT_DIR="$PWD/output/content2_trial/seed-0" \
  bash scripts/train_TCVA_p40.sh --processed_data_dir "$PWD/output/content2_clean"

python show_results.py --output-dir output/content2_trial/seed-0

# Lập kế hoạch đầy đủ, chưa train; source C4 và suite C1 phải tồn tại.
python run_two_contents.py --content1_root "$C1_ROOT" \
  --data_dir "$DATA_DIR" --image_dir "$IMAGE_DIR" \
  --model "$PHOBERT_DIR" --vncorenlp "$VNCORENLP_DIR" \
  --processed_data_dir "$PWD/output/content2_clean" \
  --output_root output/content2_official

# Thêm --execute vào lệnh trên khi chạy chính thức.
# Thêm --models TCVA_full để chỉ chạy cấu hình đầy đủ.
# --stage train chỉ train + test clean; --stage evaluate chạy stress/noise sau.
# --stage summarize chỉ tổng hợp artifact hiện có, không train và không preflight.
# --resume bỏ qua task hoàn tất, không khôi phục optimizer/epoch dở.
```

FP32 mặc định. Có thể thêm --fp16 cho launcher hoặc runner để dùng CUDA AMP
ở nhánh model trong train; CNN frozen vẫn trích feature FP32. Dev/test luôn
ngoài autocast và dùng weights FP32. Smoke AMP: thêm --fp16 --device cuda.
CUDA/AMP cần kiểm chứng trên server; kiểm thử CPU không thay thế phép đo P40.

## Ablation và đánh giá

configs/TCVA.json có 9 profile: full, bỏ token attention, bỏ aspect
embedding, fixed fusion, bỏ reliability, bỏ dropout, text-only, Image-only
support và ROI-only support. Các profile modality là training ablation;
no_image/no_roi/no_visual của evaluator là missing-modality stress riêng.
Khi bỏ aspect embedding, prefix aspect trong text vẫn được giữ; không gọi
đây là model hoàn toàn không biết aspect.

Mặc định 3 seed, 8 epoch: 27 training + 540 evaluation = 567 tasks. Mỗi run
chọn best-dev và test clean, rồi đánh giá 3 missing-modality, 2 visual stress,
15 text-noise conditions từ chính frozen suite của nội dung 1.
Shuffled visual không phải gold irrelevance; zero feature không phải ảnh mờ vật lý.

Primary target text_label; macro-F1 trên 4 lớp cố định rồi trung bình 6 aspect.
Best-dev tie chọn epoch sau. Không chọn seed/hyperparameter theo test.
Giữ FCMF legacy riêng với F0/F1 controlled baseline vì khác CNN/text-input policy.

## Artifact

output/content2_official/content2/<profile>/seed-<seed>/ lưu best_model.pth,
cnn_states.pth, tokenizer, config, metadata, text_transfer, data audit,
dev metrics và evaluation-*.json cùng predictions/gates/relevance/norm.
New token attention hoặc modality options dùng contract content2-v3;
inference khôi phục kiến trúc theo contract. Checkpoint v2 vẫn nạp theo đường cũ.

run_two_contents.py không train lại hoặc ghi đè C1. Sau khi hoàn tất, tạo
content1_summary.json/csv, content2_summary.json/csv/png và two_contents_summary.json.
Thiếu artifact/seed được báo thiếu, không thay bằng số 0. Kết quả smoke nằm riêng.

Code/projection/gate có gradient không chứng minh cải thiện F1. C4 hiện chỉ
nhỉnh hơn C0 rất ít; dùng đúng nguồn theo seed và báo trung thực các đối chứng.
