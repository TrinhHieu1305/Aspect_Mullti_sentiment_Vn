# ViMACSA — PhoBERT và text-centric fusion

Phân tích cảm xúc theo 6 khía cạnh khách sạn tiếng Việt, với 4 nhãn
None/Negative/Neutral/Positive. Văn bản là đầu vào chính; ảnh và ROI bổ trợ.

## Chạy chính thức VN_SCL và TCVA_full

Kích hoạt môi trường Python trên server Linux/P40. Chuẩn bị JDK, PhoBERT,
VnCoreNLP, ảnh, trọng số ResNet152, các tệp train/dev/test và `roi_data.csv`.
Từ thư mục gốc, chạy cả hai nội dung cho riêng **seed 3** bằng một lệnh.

```bash
bash train_balanced.sh 3
```

VN_SCL chọn cấu hình C0–C4 trên dev và ghi `vnscl/locked.json`. Sau khi VN_SCL
hoàn tất, chương trình kiểm tra seed, dữ liệu và SHA-256 của checkpoint C4.
TCVA_full tự nạp encoder, phần tăng cường đặc trưng ngôn ngữ và scaler từ C4,
khởi tạo classifier mới cho `text_img_label` rồi train 8 epoch. Xem nguồn
trọng số trong `TCVA_full/text_transfer.json`. Nếu VN_SCL gặp lỗi hoặc C4
không hợp lệ, quy trình dừng trước khi train TCVA.

Kết quả seed 3 mặc định nằm trong `output/VN_SCL_TCVA_balanced/seed-3/`.
Mở `TCVA_full/clean_metrics.csv` để xem `precision_seed_3`, `recall_seed_3`
và `f1_seed_3` trên test sạch của checkpoint tốt nhất trên dev. Lọc bỏ các
dòng có `aspect=all` hoặc `sentiment=all` để lấy đúng 24 cặp khía cạnh–nhãn.
11 dòng còn lại gồm 6 trung bình theo khía cạnh, 4 trung bình theo nhãn và
1 trung bình chung. `vnscl/clean_metrics.csv` có cùng cấu trúc cho từng mô hình C0–C4.

Để chạy riêng từng nội dung, dùng `bash train_content1.sh 3` cho VN_SCL hoặc
`bash train_content2.sh 3` cho TCVA sau khi VN_SCL đã hoàn tất. Khi chạy lại,
chương trình kiểm tra khóa C4 và dùng lại kết quả hợp lệ. Nếu TCVA bị gián
đoạn, hãy lưu thư mục `TCVA_full` dở dưới tên khác trước khi chạy lại TCVA.

Các script tự cấu hình Java. Có thể đặt `PYTHON`, `DATA_DIR`, `IMAGE_DIR`,
`PHOBERT_DIR`, `VNCORENLP_DIR` và `OUTPUT_DIR` trước khi chạy. Mặc định kết quả
nằm trong `output/VN_SCL_TCVA_balanced/seed-N/`. Cả hai runner Python nhận
`--output_root` là thư mục **cha** của seed và yêu cầu `--seed N` khi train.
Mỗi lệnh train nhận đúng một seed (0, 1, 2 hoặc 3).

### Tổng hợp riêng ba seed 0, 1, 2

```bash
bash train_balanced.sh 0
bash train_balanced.sh 1
bash train_balanced.sh 2
bash summarize.sh
```

Từng seed có báo cáo riêng với cột độ lệch chuẩn để trống. Seed 3 được báo cáo
riêng và không tham gia tổng hợp. Sau khi đủ cả hai nội dung của seed 0, 1, 2,
`bash summarize.sh` chỉ đọc kết quả và ghi báo cáo tổng
hợp trong `summary/`. Xem `summary/selected_configs.json` để biết cấu hình
C0–C4 từng seed. Độ lệch chuẩn phản ánh cả khác biệt do chọn cấu hình trên dev.

- [VN_SCL](docs/VN_SCL_IMPLEMENTATION.md) dùng `text_label`. C0–C2 dùng CE,
  C3–C4 dùng Weighted CE. Xem `vnscl/summary.csv` để đọc F1 sạch, F1 nhiễu,
  mức giảm, tỷ lệ mất khía cạnh và đảo cực.
- [TCVA_full](docs/TCVA.md) dùng `text_img_label` với trọng số tính lại từ train.
  Chương trình chỉ huấn luyện F5 đầy đủ rồi chấm test sạch.
- `vnscl/clean_metrics.csv` và `TCVA_full/clean_metrics.csv` ghi precision, recall,
  F1 từng seed, trung bình và độ lệch chuẩn mẫu theo khía cạnh và lớp.
  Hai báo cáo dùng hai bộ nhãn khác nhau, cần diễn giải riêng.

Các lệnh ma trận cũ bên dưới vẫn dùng cấu hình đối chứng.

## Đối chứng bài báo trên ba seed

Từ thư mục dự án trên máy train, dùng đường dẫn gốc đã tạo lock C4. Đặt
`OUTPUT_DIR` cho kết quả balanced và `--paper` cho thực nghiệm mới. Ví dụ

```bash
export PYTHON="$PWD/.venv/bin/python"
export OUTPUT_DIR="$PWD/output/VN_SCL_TCVA_balanced"
export CUDA_VISIBLE_DEVICES=1
bash train_paper.sh plan
bash train_paper.sh audit
bash train_paper.sh select
bash train_paper.sh all
```

- `audit` kiểm tra ba seed, ghi `output/paper_study/audit.json`, xuất riêng
  kết quả đã xác minh và trả mã 1 nếu thiếu dữ liệu. Dùng `--text_root` trỏ
  tới thư mục chứa các seed của PhoBERT, mặc định
  `output/Phobert_text_only/baselines/text_only-text_img_label`.
  `--noise` mặc định là `output/noise_official`. Các bản sao lock chỉ được
  giải đường dẫn tương đối khi kiểm tra VN_SCL.
- `select` chọn một loss chung cho mọi mô hình TCVA trước khi chấm Test. Lệnh
  train TCVA_full và TCVA_text_only với `ce`, `weighted_ce`, `focal` trên ba
  seed, chỉ dùng Dev để chọn epoch. Loss có F1 Dev trung bình cao nhất trên cả
  hai mô hình và ba seed được khóa trong `output/paper_study/loss_selection.json`.
  `train`, `evaluate` và `report` từ chối chạy khi chưa có file này. TCVA_full
  `weighted_ce` lấy lại từ balanced nên không train lại, nhưng Test của nó đã
  được chấm trước đó, file khóa ghi rõ ở `test_already_scored`.
- Có thể chia theo GPU bằng `select --seed 0` hoặc `select --only TCVA_full_ce`.
  Loss chỉ được khóa khi đủ 18 kết quả Dev. Dùng `--fixed_loss` ở mọi lệnh để bỏ
  bước chọn và giữ `weighted_ce` như trước, với một `--paper` riêng.
- `all` tổng hợp balanced, chạy `select` nếu chưa có, tổng cộng 48 lượt train
  (36 lượt với `--fixed_loss`), đánh giá thêm 5 điều kiện
  cho mỗi F5 và ghi báo cáo. Phải có C0–C4 và F5 sạch cả ba seed trước khi
  tổng hợp. Kiểm tra riêng PhoBERT và noise trong audit, kể cả khi đã có
  báo cáo chính. Runner không tự chạy lại sweep hay thay thế dữ liệu thiếu.
- Chạy từng phần bằng `train`, `evaluate`, `report`. Ví dụ
  `bash train_paper.sh train --only TCVA_text_only --seed 1` hoặc
  `bash train_paper.sh train --only controls --seed 2`. Dùng `--extended`
  khi train và report để thêm 5 ablation và 4 đối chứng loss trên mỗi seed
  (hai loss không được chọn, chỉ chấm Test sau khi đã khóa loss).
  Không chạy đồng thời cùng cấu hình và seed. Có thể chạy lại lệnh khi bị ngắt.
  Lượt có biên nhận và hash hợp lệ được tái sử dụng. Lượt dở được giữ riêng.
- FCMF dùng `--fixed_four` cả dev và test. F0 khởi tạo từ PhoBERT, F1–F5
  chuyển từ C4 cùng seed. F2–F5 giữ chú ý token theo khía cạnh, trừ ablation
  tắt riêng. Hai đối chứng VN_SCL giữ cấu hình C2 và C3, chỉ đổi loss.
- Trong `summary/` hoặc `extended_summary/`, đọc `text.csv` và `visual.csv`
  theo hai nhãn riêng. `paired.csv` ghi chênh lệch F1 từng seed theo thứ tự
  phép trừ, tỷ lệ mất khía cạnh và đảo cực, số mẫu ảnh giúp/hại so với
  logits văn bản nội bộ F5. Điểm ở thang 0–1. `resources.csv` ghi thời gian
  theo giây, VRAM đỉnh khi train (MiB) và số tham số học được khi có số đo.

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
