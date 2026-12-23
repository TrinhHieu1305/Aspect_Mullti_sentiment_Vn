# Bước 2 — Linguistic/paralinguistic features và thẩm định normalization

## Phần đã xây

`linguistic_features.py` trích 24 đặc trưng từ text gốc trước lexical
normalization; không dùng ảnh hoặc nhãn mục tiêu. Sáu nhóm:

| Nhóm | Đặc trưng |
|---|---|
| negation | Số phủ định, có phủ định, nhiều phủ định, biến thể ko/khum/... |
| intensity | Từ tăng cường độ, giảm cường độ, positive/negative lexical cues |
| emoji | Positive cue, negative cue, emoji chưa biết, emoticon |
| punctuation | !, ?, chuỗi !? lặp, dấu ba chấm |
| surface | Tỷ lệ chữ hoa, từ viết hoa, ký tự kéo dài, run ký tự dài nhất |
| length | Số từ/ký tự, URL/email, ký tự replacement |

Các lexicon/emoji groups là giả thuyết thủ công có phiên bản, không phải nhãn
cảm xúc. Không phân tích phạm vi phủ định hoặc suy ra mỗi aspect có cùng cực
tính. Emoji groups chưa bao phủ mọi emoji/ZWJ; unknown không tự thành neutral.
Các phép đo elongation/phrase chỉ là heuristic. URL/email được loại khỏi
lexical counting để tránh đếm phủ định trong tên miền. NFC/repair_encoding
chỉ giúp đọc đúng Unicode, không lexical-normalize trước feature extraction.

Fit log1p/cap/scaling chỉ trên train; config lưu tên/thứ tự feature, groups,
means/scales, extractor fingerprint và feature_observations. Constant features
dùng scale 1; standardized features clip [-5,5]. Mỗi run tự fit train hoặc
khôi phục config từ checkpoint khi eval, không fit trên dev/test. Audit thật
ở `step2_feature_audit.json` ghi 2876 mẫu và train SHA256, không phải F1.

## Enhanced Text Representation

`linguistic_enhancement.py` chiếu feature vector lên hidden size PhoBERT:

```text
raw text → feature extractor → train-fitted scaler → f
raw text → normalization → VnCoreNLP → PhoBERT → H
delta = bounded(MLP(f)), norm(delta) ≤ 0.5 norm(H)
gate = sigmoid(Linear(concat(H,delta)))
H_T* = H + gate ⊙ delta
logits = classifier(dropout(H_T*))
```

Feature vector toàn câu được dùng cho 6 aspect; PhoBERT vẫn nhận prefix của
từng aspect. Chưa có feature gắn phạm vi câu/aspect riêng. Gate có gradient
và không mặc định coi cue nào là đáp án. Text residual không bị rescale.

`TextOnlyClassifier(..., feature_config=...)` yêu cầu tensor [B,feature_size].
`return_representation=True` trả logits và H_T* [B,6,H]. Không bật flag thì
kiến trúc text-only cũ được giữ nguyên. Checkpoint có enhancement dùng format
`phobert-text-only-v3`, chứa toàn bộ enhancement weights và feature config;
eval tự khôi phục features từ metadata, không cần nhắc lại flag.

**Adapter nội dung 2 đã được cập nhật ở Bước 3** để chuyển encoder, enhancement
và classifier của v3, có kiểm tra consistency evidence và train fingerprint.
Xem REMAINING_STEPS.md cho protocol hiện hành; không lấy riêng encoder từ v3
rồi gọi đó là toàn bộ Enhanced Text Representation.

## Kết hợp consistency

Clean features lấy từ raw text. Noisy features lấy từ surface noisy do
augmentation tạo; nếu augmentation không thay đổi source thì dùng lại raw
features để tránh tạo cặp giả chỉ do normalization. Hai view dùng chung scaler
và enhancement weights. JS ràng buộc logits, không ép raw feature bằng nhau.

Pair hiệu dụng là token/mask khác **hoặc** feature vector khác. Counters mới
token_changed và feature_changed giúp phân biệt đóng góp. Ví dụ tokenizer có
thể xử lý hai câu giống nhau nhưng feature ko/không khác; model enhancement
vẫn có view khác và consistency vẫn có ý nghĩa. Với model không features,
pair_mask vẫn chỉ đo token như Bước 1.

```bash
export ENV_DIR="$PWD/.venv"
OUTPUT_DIR="$PWD/output/content1-features/seed-0" \
  bash train_consistency_p40.sh --linguistic_features

# Ablation bỏ emoji và hình thức, dùng subset nhóm:
OUTPUT_DIR="$PWD/output/content1-feature-ablation/seed-0" \
  bash train_consistency_p40.sh --linguistic_features \
  --feature_groups negation intensity punctuation length
```

Chạy đối chứng không features, features không consistency, paired CE λ=0,
features+JS với cùng nhãn/split/preprocessing và nhiều seed. Flag
linguistic_features là opt-in; mặc định baseline cũ không tự bật.

## Tập thẩm định cho người đọc tiếng Việt

`normalization_review.py prepare` đã tạo `review_step2/review.csv` với 200 mẫu
train duy nhất, gồm thay đổi và đối chứng; chia 100 development / 100 heldout.
Các bản trùng text NFC/khoảng trắng được gom cùng group, không rải qua hai
partition. Đây không phải tập test classifier hoặc ước lượng tỷ lệ lỗi toàn
corpus; sampling chủ đích tăng số mẫu đáng xem. Manifest ghi train hash,
sample IDs, raw/candidate và normalization fingerprint. Không dùng dev/test.

Gold labels đang trống. `pending_status.json` ghi 0 mẫu annotated, heldout
pending 100, các tỷ lệ null. Không có số liệu sửa đúng/sai thật trước khi có
người thẩm định; unit-test gold giả chỉ dùng kiểm thử chương trình.

Giữ nguyên sample_id/source_index/partition/raw/candidate. Người đánh giá điền:

| Cột | Cách điền |
|---|---|
| gold_text | Câu chuẩn mong muốn, giữ ý nghĩa cảm xúc của raw; nếu raw đúng thì chép raw |
| needs_correction | yes / no / uncertain: raw có cần sửa không |
| preserves_sentiment | yes / no / uncertain: candidate có giữ nghĩa/cường độ/phủ định/emoji không |
| reviewer | Định danh người kiểm tra |
| notes | Nhóm lỗi, lý do thay nhầm, đáp án khác hợp lệ, cần phân xử |

Nên có hai người đọc độc lập rồi thống nhất bản adjudicated. Không lấy candidate
làm đáp án mặc định, không sửa gold cho khớp hệ thống. Trường hợp không chắc
đánh uncertain, không ép yes. Chỉ dùng development để chỉnh quy tắc; giữ kín
heldout đến khi khóa version. Nếu sửa quy tắc sau khi xem heldout phải lập tập
heldout mới hoặc báo rõ không còn đánh giá độc lập.

```bash
# Chấm bản đã được người thẩm định điền; không chấm CSV trống thành thành công:
python normalization_review.py score \
  --manifest review_step2/manifest.json --review review_step2/review.csv \
  --partition heldout --require_complete --output review_step2/scored.json
```

Code từ chối row trùng/mất, sample lạ, sửa raw/candidate/partition và annotation
mâu thuẫn. Có thể score development nhưng báo cáo luôn ghi partition. Các rate:
exact correction precision trên mẫu hệ thống thay, exact correction recall
trên mẫu cần sửa, clean-text damage rate, sentiment preservation rate.
Uncertain loại khỏi rate tương ứng và báo riêng; missing denominator trả null.
Exact match có thể đánh giá thấp các cách sửa hợp lệ khác; cần thống nhất gold
canonical và báo rõ giới hạn. Không gộp uncertain vào mẫu đúng.

## Phần còn chờ và tiêu chí nghiên cứu

Lần kiểm chứng Bước 2: **37/37 tests đạt**, không skip, trên PyTorch CPU;
log ở step2_test_run.log. Cú pháp Python và các lệnh Bash tài liệu đạt; SHA256
train/dev/test không thay đổi. Feature audit dùng 2876 mẫu train thật. Neural
smoke test dùng encoder nhỏ và segmentation giả, chưa chạy PhoBERT/P40 thật.

Cần người thẩm định hoàn thành biểu mẫu, phân xử và chạy scoring. Sau đó mới
có bằng chứng normalization bảo toàn cảm xúc. Cần train PhoBERT thật trên P40,
đo F1 test gốc/noisy, ablation feature groups và nhiều seed. Không có F1 mới
trong Bước 2. Tests dùng encoder nhỏ và segmentation giả, kiểm tra source,
gradients, checkpoint và scorer; không thay cho gold annotation hoặc thực nghiệm.
