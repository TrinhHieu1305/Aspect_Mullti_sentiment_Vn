# VN_SCL sau lần đánh giá ngày 25/12

Chạy từ thư mục gốc dự án trong môi trường PhoBERT có CUDA, Java, VnCoreNLP và các dependency của `run_text_only.py`. Bước kiểm tra của dự án yêu cầu GPU ít nhất 12 GiB. Giữ nguyên thư mục đợt 25/12.

## Kiểm tra bản sao kết quả

```bash
python run_vnscl_study.py audit \
  --fixed_config_from output/VN_SCL_TCVA_balanced/seed-1/vnscl/locked.json \
  --output_root output/vnscl_study_2512
```

Đọc `historical/verification.json` khi mã thoát khác 0. Nếu thiếu tệp, đồng bộ lại các thư mục `runs/<id>/attempt-*/` được liệt kê trong lock, gồm checkpoint, run_config, hai suite và các JSONL dự đoán. Giữ cấu trúc thư mục tương đối khi sao chép từ Linux. Không sửa lock cũ.

- `neutral_weights.csv` chứa số mẫu từng split và trọng số tính riêng từ Train. Capped CE cắt ở 5 lần trung bình theo số mẫu trước bước chuẩn hóa lại, nên trọng số cuối có thể lớn hơn 5.
- `inferred_clean_neutral.csv` suy ra số lượng từ precision, recall và support khi có bảng clean lịch sử. Ô FP trống nếu không xác định được.
- `confusion.csv` dùng hàng là nhãn thật và cột là dự đoán, thứ tự None, Negative, Neutral, Positive. `focus.csv` lọc ba aspect ưu tiên. Chỉ dùng các dòng verified cho báo cáo chính.
- `effects.csv` so sánh từng điều kiện nhiễu với clean của cùng mô hình. C1 clean so với C0 clean đo thay đổi khi bật normalization. Chênh lệch C3 với C0 gộp nhiều thay đổi. Không quy riêng chênh lệch đó cho augmentation.

## Chạy trên server

```bash
python run_vnscl_study.py all \
  --data_dir . --model phobert-base-v2 --vncorenlp VnCoreNLP-master \
  --fixed_config_from output/VN_SCL_TCVA_balanced/seed-1/vnscl/locked.json \
  --output_root output/vnscl_study_2512
```

Dùng `original` hoặc `improved` thay cho `all` để chạy riêng từng phần. Dùng `report` khi cả hai đã hoàn thành để kiểm tra và tổng hợp lại mà không huấn luyện. Khi bị gián đoạn, chạy lại đúng lệnh và giữ nguyên đường dẫn. Cấu hình hoàn tất được dùng lại, lượt train dở được chạy lại trong attempt mới. Khi thay mã nguồn huấn luyện hoặc dữ liệu, dùng output mới.

- `original` cố định C0–C4 theo lock nguồn. Chỉ tái sử dụng seed 1 khi kiểm tra đủ tệp và mã băm. Nếu thiếu, chương trình huấn luyện lại cả seed 1 trong thư mục mới. Dự kiến 20 hoặc 25 lượt train.
- `improved` chạy 6 loss, 4 giá trị lambda và 6 cặp nhiệt độ/warmup trên Dev seed 0–2. Một cấu hình trùng được dùng lại cho mỗi seed. Thêm C3/C4 seed 3–4, tổng cộng 49 lượt train nếu qua các điều kiện chọn. Nếu không có ứng viên đạt ngưỡng, quy trình dừng trước Test. Đây là nghiên cứu thăm dò sau khi đã xem Test 25/12.
- `selection.json` lưu cấu hình chung của mỗi phần. Mỗi seed có lock riêng. Cả 5 seed phải được khóa trước khi tiến hành chấm Test mới trong phần đó.

## Đọc báo cáo

Mỗi phần xuất `seeds.csv`, `summary.csv`, `paired.csv` và `report.md`. CSV dùng thang 0–1. Markdown nhân 100. Khoảng tin cậy t ghép cặp 95% dùng 4 bậc tự do và phản ánh biến thiên theo seed trên cùng tập Test. Khoảng chứa 0 chưa đủ để kết luận có cải thiện. Với 5 seed, cần xem cả từng chênh lệch và mức biến thiên.

Dùng dòng score của C4−C3 để kiểm tra consistency. Dùng dòng neutral của `C3_improvement.csv` để so sánh loss mới với C3 ban đầu. `C4_improvement.csv` đo cả thay đổi về loss và consistency. Báo cáo từng loại nhiễu qua các dòng drop tương ứng.

