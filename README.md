# ViMACSA — PhoBERT và text-centric fusion

Phân tích cảm xúc theo 6 khía cạnh khách sạn tiếng Việt, với 4 nhãn
None/Negative/Neutral/Positive. Văn bản là đầu vào chính; ảnh và ROI bổ trợ.

## Chạy chính thức VN_SCL và TCVA_full

Kích hoạt môi trường P40 trên server, chuẩn bị Java, PhoBERT, VnCoreNLP,
ảnh và trọng số ResNet152. Từ thư mục gốc đã có train/dev/test và roi_data.csv, chạy

```bash
source java_env.sh
configure_research_java
python run_balanced_research.py \
  --data_dir "$PWD" --image_dir "$PWD/image/image" \
  --model "$PWD/phobert-base-v2" --vncorenlp "$PWD/VnCoreNLP-master" \
  --output_root "$PWD/output/VN_SCL_TCVA_balanced"
```

Chọn thư mục output mới. Mặc định chạy lần lượt hai nội dung với seed 0, 1, 2.
Có thể thêm `--stage vnscl` để chạy riêng Nội dung 1, sau đó `--stage tcva`
với cùng đường dẫn. Dùng `--stage summarize` khi đã có đủ kết quả.
Khi chạy lại, chương trình kiểm tra khóa C4 và dùng lại seed TCVA đã hoàn tất.
Nếu TCVA dừng giữa một seed, hãy lưu riêng thư mục seed dở trước khi chạy lại.

- [VN_SCL](docs/VN_SCL_IMPLEMENTATION.md) dùng `text_label`. C0–C2 dùng CE,
  C3–C4 dùng Weighted CE. Xem `vnscl/summary.csv` để đọc F1 sạch, F1 nhiễu,
  mức giảm, tỷ lệ mất khía cạnh và đảo cực.
- [TCVA_full](docs/TCVA.md) dùng `text_img_label` với trọng số tính lại từ train.
  Chương trình chỉ huấn luyện F5 đầy đủ rồi chấm test sạch.
- `vnscl/clean_metrics.csv` và `TCVA_full/clean_metrics.csv` ghi precision, recall,
  F1 từng seed, trung bình và độ lệch chuẩn mẫu theo khía cạnh và lớp.
  Hai báo cáo dùng hai bộ nhãn khác nhau, cần diễn giải riêng.

Các lệnh ma trận cũ bên dưới vẫn dùng cấu hình đối chứng.

## Đọc mã nguồn từ đâu?

| Bạn muốn tìm hiểu | Đọc theo thứ tự |
|---|---|
| Dữ liệu và 6 khía cạnh | [Đọc và kiểm tra nhãn](baseline_data.py) → [Chuẩn hóa](phobert_common/preprocessing/normalization_v3.py) → [Tách từ](phobert_common/preprocessing/vietnamese.py) |
| VN_SCL | [Dataset và classifier](text_only.py) → [Học với cặp sạch và nhiễu](consistency_learning.py) → [Huấn luyện](run_text_only.py) |
| Thử nghiệm nhiễu | [Lập lịch 5 mức](run_VN_SCL_noise_sweep.py) → [Kiểm tra và vẽ báo cáo](scripts/report_sweep.py) |
| TCVA | [Dữ liệu ảnh và ROI](TCVA_data.py) → [Chuyển trọng số từ VN_SCL](TCVA_model.py) → [Kết hợp đặc trưng](TCVA_fusion.py) → [Hàm mất mát](TCVA_losses.py) → [Huấn luyện](run_TCVA.py) |
| So sánh các cấu hình | [Cấu hình TCVA](configs/content2_tcva.json) → [Lập kế hoạch chạy](run_two_contents.py) → [So sánh theo seed](scripts/tcva_compare.py) |
| Kiểm tra kết quả | [Dự đoán](research_inference.py) → [Xem kết quả một lần chạy](show_results.py) → [Tổng hợp nhiều seed](summarize_research.py) |

Các đường dẫn kết quả và tham số cũ vẫn dùng `content1` cho VN_SCL và
`content2` cho TCVA. Để kiểm tra mã mà không chạy huấn luyện đầy đủ, dùng
`python -m unittest discover -s tests` trong môi trường đã cài các thư viện.

## Các lệnh chính

Chạy trong terminal Bash/Linux, từ thư mục gốc, sau khi kích hoạt môi trường
đã cài thư viện:

```bash
export ENV_DIR="$(python -c 'import sys; print(sys.prefix)')"
export DATA_DIR="$PWD"
export PHOBERT_DIR="$PWD/phobert-base-v2"
export VNCORENLP_DIR="$PWD/VnCoreNLP-master"
export HF_HOME="$PWD/.cache/huggingface"

source java_env.sh
configure_research_java
mkdir -p output

python research_preflight.py --text_only \
  --data_dir "$DATA_DIR" --model "$PHOBERT_DIR" \
  --vncorenlp "$VNCORENLP_DIR" --output output/content1_preflight.json

python scripts/verify_VN_SCL.py

# Thử C0–C4: một seed, một epoch, output mới.
RESEARCH_CONTENT=content1 OUTPUT_ROOT="$PWD/output/content1_trial" \
  bash train_research_p40.sh --seeds 0 --epochs 1 --stage train

# Chính thức: C0–C4, ba seed, tám epoch và robustness.
RESEARCH_CONTENT=content1 OUTPUT_ROOT="$PWD/output/content1_official" \
  bash train_research_p40.sh
```

Chỉ train khi preflight ready và verifier không có lỗi/skip. Mỗi lượt mới
dùng output riêng. --resume bỏ qua task hoàn tất, không resume optimizer.

## Tài liệu cần đọc

- [VN_SCL, C0–C4 và các mức nhiễu](docs/VN_SCL_IMPLEMENTATION.md).
- [TCVA, chuyển nhãn và so sánh hàm mất mát](docs/TCVA.md).
- [Clean–noisy consistency](docs/CONSISTENCY_LEARNING.md).
- [Linguistic features](docs/LINGUISTIC_FEATURES_REVIEW.md).
- [Kế hoạch và tiến độ](docs/PLAN.md).
- [Danh mục tài liệu và lịch sử](docs/README.md).

[run_full_research.py](run_full_research.py) điều phối toàn bộ các thí nghiệm
C0–C4 và F0–F5. Các script baseline và FCMF cũ được giữ để tương thích.

## Bố trí thư mục

| Nơi lưu | Nội dung |
|---|---|
| Thư mục gốc | Source chạy chính, launcher, requirements và các JSON dữ liệu đang dùng |
| fcmf_framework/, phobert_common/ | Model, preprocessing và tài nguyên quy tắc |
| scripts/, tests/ | Tiện ích và regression |
| docs/ | Hướng dẫn hiện hành; docs/history/ là tài liệu cũ |
| output/ | Checkpoint, metric, prediction và bằng chứng kiểm chứng |
| pretrained/, các thư mục model/ảnh | Tài nguyên runtime, giữ riêng khi cập nhật code |

Normalization hiện hành là off/rules_v3. Primary metric:
vi-sentiment-fixed4-v1; dùng text_label, chọn best-dev rồi test.
Đọc kết quả:

```bash
python show_results.py --output-dir output/content1_official/content1/C4_enhanced/seed-0
python summarize_research.py --root output/content1_official \
  --output output/content1_official/research_summary.json --plot
```

## Đóng gói source để cập nhật server

```bash
python scripts/package_server_code.py --output dist/ztx_source.zip
```

ZIP chỉ chứa source, tests, tài nguyên preprocessing, tài liệu và requirements;
có manifest SHA-256. Không chứa dataset, ảnh, model, output, môi trường Python
hoặc archive. Giải nén vào thư mục dự án server và giữ tài nguyên đang có.
Tạo tên ZIP mới khi đóng gói lại; script không ghi đè artifact cũ.

## Scope cleanup 2026-12-02

See [retained research and thesis comparisons](docs/RESEARCH_SCOPE.md) and
[deletion manifest](docs/CLEANUP_MANIFEST_20261202.json). Original data, results,
checkpoints and comparison baselines were preserved.
