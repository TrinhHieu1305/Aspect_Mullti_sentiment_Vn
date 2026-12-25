# Xác nhận VN-SCL trên ba seed

Trên máy train có môi trường P40, JDK, py_vncorenlp, matplotlib và tài nguyên PhoBERT cục bộ, chạy từ thư mục dự án.

```bash
bash train_noise_official_v2.sh            # xem 15 lượt train của sweep
bash train_noise_official_v2.sh --execute  # chạy toàn bộ
bash train_noise_official_v2.sh --resume   # tiếp tục nếu bị gián đoạn
```

Launcher dùng ENV_DIR hoặc RESEARCH_PYTHON, DATA_DIR, PHOBERT_DIR, VNCORENLP_DIR như launcher gốc. Giữ các biến, mã nguồn và dữ liệu cố định khi resume. Mỗi lượt dùng 8 epoch, batch hiệu dụng 8 (1 mẫu × 8 bước tích lũy), LR 3e-5.

Kết quả nằm trong `output/noise_official_v2`. Sweep có 90 đánh giá, gồm 15 lần kiểm tra 0% lặp lại test sạch. Sau sweep, chọn mức dương có trung bình Macro-F1 Dev tốt nhất qua ba seed, dùng epoch tốt nhất riêng từng seed. Khi bằng điểm, chọn cường độ thấp hơn. Mức 0% luôn làm đối chứng C2. Nếu C2 cao hơn, báo cáo vẫn giữ chênh lệch âm.

Tái sử dụng C2 và C4 (mức đã chọn, CE) từ sweep. Thêm 15 lượt train trong `controls` cho C0 (PhoBERT không bật rules_v3), C1 (thêm rules_v3), C3 (C4 với trọng số JS bằng 0), C4 weighted CE và C4 focal (gamma 2, không alpha). Weighted CE lấy trọng số từ train. Đánh giá dùng CE thường.

Báo cáo trong `reports/noise_official_v2` gồm ma trận 5 × 5 theo %, các CSV khác dùng thang 0–1. Trong comparison.csv, model số là % nhiễu train, mean_noise là trung bình bốn mức dương trong từng seed trước khi tính độ lệch chuẩn mẫu. Trong confusion.csv mỗi hàng là nhãn thật, bốn cột cuối là số dự đoán theo lớp. pooled gộp sáu khía cạnh. Trong gains.csv, giá trị dương là cải thiện so với C2, drop_reduction so sánh mức giảm tại nhiễu 100%.

Để kiểm tra báo cáo bằng dữ liệu thử cũ, chạy `python -m scripts.confirm_noise --trial`. Báo cáo riêng ở `reports/noise_trial_v2` chỉ có một epoch và một seed, không ước lượng độ lệch chuẩn.
