# Kế hoạch nghiên cứu luận văn ViMACSA

**Tên đề tài đề xuất** — Nghiên cứu nâng cao hiệu quả phân tích cảm xúc theo khía cạnh trên dữ liệu đánh giá khách sạn tiếng Việt bằng PhoBERT tăng cường và kết hợp thông tin thị giác.

## 1. Bài toán và mục tiêu tổng quát

Một khách có thể khen vị trí nhưng chê phòng trong cùng một đánh giá. Một ảnh phòng có thể bổ sung bằng chứng về tiện nghi, trong khi ảnh đó ít giúp xác định thái độ phục vụ. Với mỗi đánh giá, mô hình cần dự đoán riêng cho sáu khía cạnh vị trí (`Location`), đồ ăn (`Food`), phòng (`Room`), tiện nghi (`Facilities`), dịch vụ (`Service`) và khu vực chung (`Public_area`). Mỗi khía cạnh nhận một trong bốn nhãn theo [quy ước dữ liệu](baseline_data.py).

| Nhãn | Ý nghĩa |
|---|---|
| None | Khía cạnh không được đề cập |
| Negative | Tiêu cực |
| Neutral | Trung tính |
| Positive | Tích cực |

Luận văn kiểm tra hai giả thuyết. Thứ nhất, khi lỗi gõ hoặc mất dấu vẫn giữ nguyên ý nghĩa, học để dự đoán nhất quán trên hai phiên bản văn bản có thể giảm sai lệch do nhiễu. Thứ hai, khi mức liên quan của ảnh thay đổi theo khía cạnh, điều chỉnh mức đóng góp của ảnh và vùng đối tượng (ROI) có thể giúp mô hình tận dụng ảnh phù hợp và hạn chế tác động của ảnh sai ngữ cảnh.

**Mục tiêu tổng quát** là xác định điều kiện mà từng phương pháp có ích, mức cải thiện hoặc suy giảm và các lỗi còn tồn tại. Hai nội dung nối tiếp nhau qua trọng số mô hình văn bản nhưng trả lời hai câu hỏi trên hai trường nhãn riêng.

## 2. Nội dung 1 — Độ chính xác và độ bền của VN_SCL

### Thực nghiệm chính

Dùng PhoBERT với `text_label`. So sánh từng cặp trên cùng seed và cùng mẫu đánh giá. CE là hàm mất mát entropy chéo. Weighted CE điều chỉnh trọng số theo lớp của từng khía cạnh.

| Mã | Cấu hình huấn luyện | Câu hỏi và phép so sánh |
|---|---|---|
| C0 | PhoBERT cơ sở, CE | Mốc hiệu năng trên văn bản sạch và nhiễu là bao nhiêu? |
| C1 | C0 + chuẩn hóa tiếng Việt `rules_v3` | C1 so với C0 cho thấy chuẩn hóa ảnh hưởng thế nào đến từng dạng lỗi? |
| C2 | C1 + 24 đặc trưng ngôn ngữ | C2 so với C1 có giúp nhận diện cảm xúc theo khía cạnh tốt hơn không? |
| C3 | C2 + cặp sạch/nhiễu, chuyển sang Weighted CE | Hai thay đổi kết hợp ảnh hưởng thế nào đến lớp hiếm và độ bền so với C2? |
| C4 | C3 + học nhất quán giữa hai dự đoán | C4 so với C3 có giảm suy giảm F1 khi gặp nhiễu mà vẫn giữ hiệu năng sạch không? |

So sánh C4 với C0 để đánh giá toàn bộ phương pháp. Báo cáo đồng thời F1 sạch, F1 nhiễu và mức giảm. Mức giảm nhỏ có thể xuất phát từ F1 sạch thấp. Đối chiếu thêm tỷ lệ mất khía cạnh và đảo cực trên cùng cặp mẫu theo [mã đánh giá](vnscl_metrics.py).

### Đối chứng mở rộng

- **Tách ảnh hưởng của trọng số và tăng cường dữ liệu.** Giữ cấu hình đặc trưng C2, tắt học nhất quán. Chạy bốn tổ hợp của văn bản sạch hoặc cặp sạch/nhiễu với CE hoặc Weighted CE. Dùng C2 và C3 làm hai góc của ma trận khi cấu hình khớp. So sánh từng hàng và cột để thay đổi một yếu tố mỗi lần.
- **Khảo sát cường độ khi huấn luyện.** Theo [hướng dẫn VN_SCL](docs/VN_SCL_IMPLEMENTATION.md), dùng C2 sạch tại 0% và C4 tại 10%, 30%, 50%, 100%. Tỷ lệ áp dụng trên vị trí đủ điều kiện. Mốc 0% còn khác về phương pháp học nên chỉ dùng làm tham chiếu sạch.
- **Kiểm thử độ bền.** Giữ cùng bộ kiểm thử cho các mô hình, tách kết quả theo mất dấu, lỗi gõ, teencode, khoảng trắng và Unicode. Lưu loại nhiễu, cường độ kiểm thử và số mẫu thực sự thay đổi sau chuẩn hóa. Kiểm tra thủ công các ca mất khía cạnh, đảo cực và các biến đổi làm đổi nghĩa.

## 3. Nội dung 2 — Vai trò của thông tin thị giác trong TCVA

### Thực nghiệm chính

1. Khóa lựa chọn C4 trên dev và kiểm tra checkpoint tương ứng từng seed trong `vnscl/locked.json`.
2. Chuyển encoder, bộ tăng cường văn bản và scaler sang TCVA. Khởi tạo mới đầu phân loại cho `text_img_label`. Kiểm tra thông tin chuyển trọng số trong `text_transfer.json`.
3. Huấn luyện TCVA_full (F5) với PhoBERT, ảnh toàn cảnh và ROI qua ResNet152. Theo [runner chính](run_balanced_research.py), bật chú ý theo khía cạnh, chuyển nhãn và Weighted CE tính lại từ tập train đích, chạy 8 epoch mỗi seed.
4. Chọn checkpoint trên dev, đánh giá test sạch và xuất chỉ số theo lớp, khía cạnh và seed. Kết quả F5 riêng lẻ mô tả hiệu năng đa phương thức. Cần đối chứng cùng nhãn để xác định đóng góp của ảnh.

### Đối chứng mở rộng

| Câu hỏi | Thiết kế | Cách đọc kết quả |
|---|---|---|
| Ảnh hỗ trợ khía cạnh nào? | So F5 với Text-only dùng cùng nguồn C4, đầu phân loại mới và `text_img_label`. Thêm FCMF làm mốc đa phương thức. | Tính F1 của F5 trừ F1 đối chứng theo khía cạnh và seed. Ghi cả chênh lệch âm. |
| Thành phần nào tạo khác biệt? | Chạy F0–F5 theo [TCVA_model.py](TCVA_model.py). F0/F1 dùng FCMF cơ sở/tăng cường, F2 kết hợp cơ bản, F3 thêm xử lý theo khía cạnh và kết hợp thích nghi, F4 thêm độ tin cậy, F5 thêm modality dropout. | Đối chiếu cấu hình thực tế, đặc biệt cờ chú ý theo khía cạnh. Chỉ quy tác động riêng khi các yếu tố khác được giữ cố định. |
| Ảnh toàn cảnh và ROI đóng góp ra sao? | Lần lượt bỏ ảnh toàn cảnh hoặc ROI, giữ nhánh còn lại và cùng lịch huấn luyện. | Đối chiếu từng biến thể với F5 đầy đủ. |
| Cơ chế tin cậy có hạn chế tác động của ảnh sai không? | So F5 với từng bản tắt reliability hoặc modality dropout. Chấm mỗi checkpoint với ảnh đúng, ảnh tráo theo cùng hoán vị và đặc trưng thị giác bằng 0. | So mức giảm từ ảnh đúng sang từng điều kiện nhiễu và kiểm tra cả F1 ảnh đúng. |
| Kết quả nhạy với hàm mất mát đến đâu? | So CE, Weighted CE và Focal Loss cho Text-only và F5. | Chọn bằng Macro-F1 dev. Trình bày riêng như đối chứng kỹ thuật. |

Đối chiếu [hướng dẫn TCVA](docs/TCVA.md) trước khi chạy các ma trận cũ. Kiểm tra trường nhãn và chế độ chuyển trọng số trong từng cấu hình vì một số lệnh cũ mặc định dùng `text_label`.

## 4. Giao thức đánh giá và tái lập

| Quy ước | VN_SCL | TCVA |
|---|---|---|
| Đầu vào | Văn bản | Văn bản, ảnh, ROI |
| Trường nhãn | `text_label` | `text_img_label` |
| Mô hình đề xuất | C4 | F5 |
| Seed | 0, 1, 2 | 0, 1, 2 |
| Chỉ số chính | Macro-F1 | Macro-F1 |
| Phân tích bổ sung | F1 Drop, mất khía cạnh, đảo cực | Chênh lệch theo nguồn thị giác và khía cạnh |

- Giữ nguyên train/dev/test. Kiểm tra mã băm, phân bố lớp và liên kết ảnh–ROI trước khi chạy. Chỉ dùng train để ước lượng tham số chuẩn hóa đặc trưng và trọng số lớp. Dùng dev để chọn siêu tham số và checkpoint. Khóa lựa chọn trước khi chấm test.
- Dùng `vi-sentiment-fixed4-v1` với đủ bốn lớp cho từng khía cạnh. Báo cáo Precision, Recall, F1 từng lớp và từng khía cạnh, kèm số mẫu. Tính **F1 Drop = Macro-F1 sạch − Macro-F1 nhiễu** trên cùng seed và tập mẫu.
- Lưu điểm từng seed và báo cáo trung bình ± độ lệch chuẩn mẫu của ba seed. Tính chênh lệch theo cặp trước khi tổng hợp. Ghi rõ seed thiếu và hoãn kết luận nếu bộ so sánh chưa đủ.
- Tách riêng hai trường nhãn và các báo cáo cũ dùng tập lớp quan sát được. Không lấy F5 trừ C4 để đo lợi ích của ảnh. Kết quả chạy thử chỉ dùng kiểm tra kỹ thuật.

**Cách chạy chính.** Theo [README](README.md), chuẩn bị môi trường P40, Java, VnCoreNLP, PhoBERT, ảnh, ROI và trọng số ResNet152. Từ thư mục gốc trên Bash/Linux, chọn thư mục kết quả mới cho mỗi đợt độc lập.

```bash
source java_env.sh
configure_research_java
OUT="$PWD/output/VN_SCL_TCVA_balanced"
python run_balanced_research.py \
  --data_dir "$PWD" --image_dir "$PWD/image/image" \
  --model "$PWD/phobert-base-v2" --vncorenlp "$PWD/VnCoreNLP-master" \
  --output_root "$OUT"
```

Có thể thêm lần lượt `--stage vnscl`, `--stage tcva`, `--stage summarize` với cùng `OUT`. Lưu cấu hình, mã băm, log, checkpoint, dự đoán và báo cáo theo seed. Nếu một seed TCVA bị gián đoạn, lưu riêng thư mục dở trước khi chạy lại. Ghi thời gian, VRAM đỉnh và số tham số khi có phép đo.

## 5. Hiện trạng và lộ trình

### Kiểm kê tại thư mục làm việc ngày 23/12/2026

| Hạng mục | Trạng thái | Bằng chứng và giới hạn |
|---|---|---|
| C0–C4 lịch sử | Hoàn thành tổng hợp | [Bảng kết quả](output/content1_official_20261203_100937/research_summary.csv) có 16 dòng mỗi cấu hình, đủ seed 0, 1, 2. Cần kiểm tra loss và quy trình chọn checkpoint trước khi dùng cho đợt hiện hành. |
| Khảo sát nhiễu lịch sử | Hoàn thành tổng hợp | [Bảng nhiễu](output/content1_noise_sweep/noise_summary.csv) có ba seed ở 5%, 10%, 30%, 50%, 70%, 100%. Thiếu mốc sạch 0% của thiết kế mới. |
| Baseline | Cần xác minh | [Thư mục baseline](output/baselines_v2/) có Text-only và XLM-R FCMF. Kiểm tra backbone, nhãn và seed trước khi đưa vào bảng đối chứng. |
| TCVA và đối chứng loss | Cần xác minh | [Bảng nội dung 2](output/content2_tcva_plan_20261204/content2_summary.csv) chỉ có tiêu đề. [Ma trận loss](output/content2_textimage_loss_plan_20261208/pipeline_status.json) ghi `planned`. |
| Chuỗi VN_SCL → TCVA_full hiện hành | Chưa xác nhận hoàn thành | Chưa tìm thấy bộ `vnscl/locked.json` và hai báo cáo `clean_metrics.csv` trong `output/` cục bộ. Kiểm tra kết quả trên máy huấn luyện trước khi chạy lại. |

### Checklist nghiệm thu

Ưu tiên chuỗi chính 1 → 2 → 3 → 4 (đánh giá cơ bản) → 5. Sau khi có F5, hoàn tất khảo sát mở rộng ở bước 4 và 6 trước khi viết kết luận. Chỉ đánh dấu hoàn thành khi kiểm tra được sản phẩm tương ứng.

- [ ] **1. Rà soát đầu vào** — Đang thực hiện. Dùng [preflight](research_preflight.py) để bổ sung kiểm kê trên bằng báo cáo dữ liệu, tài nguyên, mã băm và các lần chạy có thể tái sử dụng.
- [ ] **2. Chốt baseline** — Sau bước 1, đối chiếu [giao thức](research_protocol.py) và [hướng dẫn baseline](docs/BASELINE_IMPLEMENTATION.md). Lưu bảng cấu hình, nhãn, split, seed và trạng thái tương thích cho từng mốc.
- [ ] **3. Chạy C0–C4** — Sau bước 2, dùng [runner VN_SCL](run_vnscl_c0_c4.py). Nghiệm thu đủ 15 cặp cấu hình–seed, tệp khóa, `vnscl/seeds.csv`, `vnscl/summary.csv` và `vnscl/clean_metrics.csv` trong `OUT`.
- [ ] **4. Đánh giá độ bền** — Sau bước 3, kiểm tra `vnscl/comparison.json`, lập bảng sạch/nhiễu và phân tích lỗi. Phần mở rộng dùng [runner khảo sát](run_VN_SCL_noise_sweep.py) để xuất bảng và đồ thị theo cường độ, kèm đối chứng tách tác động của Weighted CE.
- [ ] **5. Chạy TCVA_full** — Sau khi kiểm tra khóa C4 và đánh giá cơ bản, dùng [runner chính](run_balanced_research.py). Xác nhận ba lần chuyển trọng số đúng nhãn, đủ dự đoán test và `TCVA_full/clean_metrics.csv`.
- [ ] **6. Chạy đối chứng** — Sau bước 5, kiểm tra [ma trận TCVA](TCVA_experiments.py) và bổ sung các điều kiện ở mục 3. Lưu bảng F0–F5, Text-only, FCMF, kết quả bỏ từng thành phần, nhiễu thị giác và đối chứng loss.
- [ ] **7. Viết luận văn** — Sau bước 4 và 6, đối chiếu [phạm vi nghiên cứu](docs/RESEARCH_SCOPE.md). Mỗi bảng và hình phải truy được đến báo cáo từng seed. Ghi rõ thí nghiệm còn thiếu và giới hạn kết luận tương ứng.

## 6. Sản phẩm khoa học và giới hạn diễn giải

| Phần luận văn | Bảng và hình dự kiến |
|---|---|
| Dữ liệu và phương pháp | Phân bố nhãn theo split và khía cạnh, sơ đồ VN_SCL, sơ đồ chuyển C4 sang TCVA |
| Kết quả văn bản | Bảng C0–C4, ma trận CE/trọng số và tăng cường dữ liệu, đồ thị F1 Drop, ví dụ mất khía cạnh và đảo cực |
| Kết quả đa phương thức | Bảng Text-only/FCMF/F0–F5, biểu đồ chênh lệch theo khía cạnh, bảng bỏ ảnh/ROI và kiểm thử ảnh sai |
| Thảo luận | Ca thành công và thất bại, độ biến thiên giữa seed, độ nhạy với loss và chi phí tính toán đã đo |

**Đóng góp kỳ vọng** gồm bằng chứng về vai trò của chuẩn hóa, đặc trưng ngôn ngữ và học nhất quán trên tiếng Việt, cùng phân tích khi nào ảnh và ROI giúp hoặc gây nhiễu cho từng khía cạnh. Nếu hiệu quả chỉ xuất hiện ở một số lớp hoặc điều kiện, giới hạn kết luận ở các trường hợp đó.

**Rủi ro cần theo dõi.** Lớp hiếm có thể khiến F1 dao động mạnh giữa seed. Nhiễu tổng hợp có thể lệch với lỗi tự nhiên. Ảnh thiếu hoặc gắn sai đánh giá có thể làm sai lệch so sánh. Báo cáo số mẫu, kiểm tra cặp văn bản và liên kết ảnh, ghi rõ mức bao phủ dữ liệu. Với ba seed và một miền khách sạn, cần thận trọng khi suy rộng sang miền khác.
