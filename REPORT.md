# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603182
Link fork GitHub: https://github.com/thophamxt-bit/K5-L2A-Lab-Day18-PhamDucTho-2A202603182-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (T4 GPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả xuất nhãn từ lệnh `python scripts/lab.py labels` cho thấy tập kiểm tra (`test_real`, 24 ảnh) có 106 `car`, 24 `person` (so với nhãn gán sẵn: giữ nguyên 126, chỉnh 1, thêm 3, xóa 16); tập huấn luyện (`real_train`, 30 ảnh) có 139 `car`, 15 `person` (giữ nguyên 145, chỉnh 2, thêm 7, xóa 30). Trong quá trình rà nhãn trên các ảnh như `r011.jpg`, `r028.jpg` và `r045.jpg`, lỗi phổ biến nhất của mô hình gán sẵn YOLO26x là gán nhầm người đang đi xe máy/xe đạp thành `person`, gán thừa box car cho xe bản thân và lặp trên 1 xe. Trường hợp khó quyết định nhất là các xe đỗ nối đuôi nhau bị che khuất hơn một nửa thân xe (như dãy xe đỗ trong `r028.jpg`).
## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.5 | 64.4 | 28.5 | 80.7 |
| synth_only | 30.1 | 39.1 | 21.0 | 95.5 |

Khi chỉ train bằng ảnh mô phỏng (`synth_only`), mô hình đạt tới 95.5 AP50 trên tập `test_synth` nhưng tụt xuống chỉ còn 30.1 AP50 trên ảnh thật, tạo ra domain gap lên tới 65.4 điểm (Recall chỉ đạt 25.4%). Quan sát `results/synth_only_misses.jpg`, mô hình bỏ sót hàng loạt xe đỗ san sát và người đi bộ trong `r028.jpg`, cũng như xe van và xe con ở xa trong `r020.jpg`. Nguyên nhân chính là sự khác biệt giữa hai miền dữ liệu: ảnh thật có ánh sáng tự nhiên phức tạp, bóng đổ, vật thể bị che khuất chồng chéo và bối cảnh đường phố lộn xộn, trong khi ảnh mô phỏng CARLA có bề mặt trơn láng, màu sắc đồng nhất và ít chi tiết nhiễu nền.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trong các lượt thử nghiệm, toàn bộ tập ảnh mô phỏng được lấy ngẫu nhiên theo số lượng `synth.count` (không dùng danh sách loại trừ `exclude`) kết hợp với 30 ảnh thật (`real: 1`):

- **Lượt 1 (`thu1`):** Giả thuyết thêm 200 ảnh mô phỏng sẽ bổ sung mẫu `person` và `car` cho 30 ảnh thật. Kết quả AP50 thật tăng từ 46.5 lên 48.9 (đặc biệt `person` tăng từ 28.5 lên 33.3). Quyết định ở lượt sau: thử giảm số ảnh mô phỏng xuống 100 để kiểm tra xem việc giảm tỷ lệ ảnh giả có giảm nhiễu domain gap hay không.
- **Lượt 2 (`thu2`):** Giả thuyết giảm `synth.count` từ 200 xuống 100 sẽ cân bằng hơn với 30 ảnh thật, giúp đặc trưng ảnh thật không bị lấn át. Kết quả AP50 thật nhảy vọt lên **56.5** (`car` 72.1, `person` 40.9, Recall 57.7, Precision 83.3). Quyết định: giữ mốc `thu1` (200 ảnh synth) làm nền đối chứng cho các thử nghiệm augmentation tiếp theo để tách riêng tác động của biến đổi ảnh.
- **Lượt 3 (`thu3`):** Giả thuyết bật augmentation đơn giản (`fliplr: 0.5`, `hsv_v: 0.3`) trên cấu hình 200 ảnh synth sẽ giúp mô hình bớt phụ thuộc vào hướng và độ sáng cố định. Kết quả AP50 thật tăng từ 48.9 (`thu1`) lên **52.3** (`car` 68.9, `person` 35.7), chứng minh augmentation cơ bản có hiệu quả tích cực.
- **Lượt 4 (`thu4`):** Giả thuyết dùng augmentation nâng cao `offline` (`copies: 1`, `apply_to: "synth"`, `paste_car: 1`, `paste_person: 2`, `style: "fda"`) sẽ tăng mẫu `person` và kéo màu ảnh synth gần ảnh thật. Tuy nhiên kết quả AP50 thật giảm xuống còn **44.9** (thấp hơn cả `real_only`). Quan sát `results/thu4_augmented.jpg` và `results/thu4_batch.jpg`, có thể thấy việc dán thêm vật thể tạo viền mờ và vị trí thiếu tự nhiên (ví dụ xe đỏ dán ngay trước thân xe buýt), đồng thời phép chuyển phong cách `fda` trên cảnh đêm tạo ra các vùng lóa sáng xanh/trắng bất thường trên mặt đường, cộng với tổng số ảnh mô phỏng/nhân tạo tăng lên 400 (chiếm khoảng 93% tập train) khiến mô hình học lệch về miền synth.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.5 | 64.4 | 28.5 | 53.1 | 71.9 | 80.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.1 | 39.1 | 21.0 | 25.4 | 78.6 | 95.5 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 56.5 | 72.1 | 40.9 | 57.7 | 83.3 | 100.0 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 52.3 | 68.9 | 35.7 | 56.2 | 69.5 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 48.9 | 64.6 | 33.3 | 51.5 | 71.3 | 99.8 |
| thu4 | 30+200+200 | 400 | 480 | 10 | 44.9 | 62.1 | 27.7 | 51.5 | 70.5 | 99.8 |

Cấu hình được chọn là **`thu2`** (`real: 1`, `synth.count: 100`), đạt **56.5 AP50** trên tập ảnh thật, tăng **+10.0 điểm AP50** so với baseline `real_only` (46.5). Giới hạn lớn nhất của việc chọn cấu hình trên cùng một tập `test_real` chỉ gồm 24 ảnh là nguy cơ overfit vào tập kiểm tra nhỏ này: khi thử nghiệm và so sánh nhiều cấu hình lặp đi lặp lại trên cùng 24 ảnh, mức tăng vài điểm AP50 có thể chịu ảnh hưởng bởi độ biến động ngẫu nhiên trong lấy mẫu hoặc quá trình huấn luyện chứ chưa chắc tổng quát tốt trên dữ liệu đường phố mới hoàn toàn.
