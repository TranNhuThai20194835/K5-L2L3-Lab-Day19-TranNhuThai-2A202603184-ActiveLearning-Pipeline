# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), giữ nguyên cho mọi vòng. Train 50 epoch, `imgsz` 640, batch 8, đóng băng 23 lớp đầu (`freeze=23`), AdamW, `lr0` 0.001, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test, gồm 106 box: `car` 85, `truck` 7, `pedestrian` 14. Lớp `truck` và `pedestrian` có rất ít box nên AP50 của hai lớp này dao động mạnh.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Tôi chọn 20 ảnh trải đều trong pool để có cả ba lớp (`car`, `truck`, `pedestrian`), gồm cảnh thưa và cảnh đông xe, vì vòng 0 cần dữ liệu đa dạng làm nền trước khi để model chọn ảnh.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Người đi bộ đi xe đạp được vẽ một box gồm cả người và xe (như ở `d19_253.jpg`); vật bị che quá nhiều hoặc quá nhỏ thì không gán.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.659 | 0.837 | 0.774 | 0.804 | 0.866 | 0.393 | 0.718 |
| round0 | 20 | 0.841 | 0.905 | 0.811 | 0.856 | 0.924 | 0.833 | 0.767 |
| round1 | 35 | 0.803 | 0.861 | 0.821 | 0.841 | 0.915 | 0.752 | 0.744 |
| round2 | 50 | 0.819 | 0.864 | 0.840 | 0.852 | 0.922 | 0.820 | 0.714 |

## 3. Từng vòng active learning

Số ảnh train tăng 20 → 35 → 50 nên cả 15 ảnh được chọn ở mỗi vòng đã được duyệt và đưa vào train. Ảnh của ba vòng (`round0.txt`, `round1.txt`, `round2.txt`) không trùng nhau.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 57 / 4 / 0 / 6 / 5 | `d19_191.jpg` (độ bất định 0,884, cao nhất) và `d19_188.jpg` (0,837): mỗi ảnh có 5 box ở ngưỡng conf 0,05 nhưng độ tin cậy thấp, tức model thấy nhiều vật thể mà không chắc lớp hay vị trí. |
| round2 | 15 / 15 | 30 / 7 / 0 / 9 / 4 | `d19_234.jpg` (0,730) và `d19_157.jpg` (0,701): vẫn còn vài box có độ tin cậy trung bình. Ngoài ra `d19_039.jpg` và `d19_048.jpg` có 0 box ở conf 0,05 (độ bất định 0,5): model không thấy gì, nên có thể bỏ sót hoàn toàn vật thể. |

Nhận xét từ số box:

- Round1: model đưa ra 66 box (57 + 4 + 0 + 5), người sửa 9 box (chỉnh hoặc xóa), tức khoảng 14%, và phải thêm 6 box bị bỏ sót.
- Round2: model đưa ra 41 box, người sửa 11 box, tức khoảng 27%, và thêm 9 box bị bỏ sót.
- Cả hai vòng không có box nào đổi lớp. Lỗi chủ yếu là box thừa hoặc thiếu và vị trí box, hiếm khi là nhầm lớp.
- Các ảnh được chọn ở round1 có trung bình 5,8 box ở conf 0,05, so với 3,4 box của cả pool: model chọn cảnh có nhiều vật thể mơ hồ. Độ bất định trung bình của ảnh được chọn giảm từ 0,73 (round1) xuống 0,56 (round2), cho thấy model dần bớt phân vân.
- Tỉ lệ sửa và số box thêm đều tăng ở round2. Điều này hợp lý với việc active learning chọn các ảnh khó. Tuy nhiên số box model đưa ra giảm từ 66 xuống 41 nên chưa nên kết luận chắc.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0.659 lên 0.841 sau 20 ảnh (round0), sau đó 0.803 (round1) và 0.819 (round2). Round2 so với baseline: AP50 car +0.056, truck +0.427, pedestrian −0.004.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** Truck cải thiện nhiều nhất (0.393 → 0.820). Giả thuyết: COCO không có sự khác biệt `truck` theo cách của bộ dữ liệu này, nên model hay gán nhầm hoặc bỏ sót, và vài chục ảnh có nhãn đúng đã sửa phần lớn lỗi này. Pedestrian gần như không cải thiện, và giảm dần từ round0 (0.767) xuống round2 (0.714). Ở round0, pedestrian chỉ có 14 box test, model bắt đúng 6 và bỏ sót 8 (recall 0.43, FP = 0). Mỗi box lệch là khoảng 7 điểm recall, nên AP50 của lớp này dao động mạnh giữa các vòng. Giả thuyết cho các box bị bỏ sót: người đi bộ nhỏ, bị che hoặc ở xa. Car đã cao ngay từ baseline nên tăng ít.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi): Số liệu round2 trong `metrics.json`: `pedestrian` bỏ sót 8 và nhận nhầm 0; `truck` bỏ sót 1 và nhận nhầm 3; `car` bỏ sót 8 và nhận nhầm 11.
  - **Bỏ sót (`pedestrian`):** `d19_253.jpg`. Hai người đi bộ đứng chồng lên nhau ở giữa nhóm, nhãn test có hai box nhưng model chỉ đưa một box (khoảng 8 pedestrian bị bỏ sót tổng cộng, và model chỉ dự đoán pedestrian ở `d19_253.jpg` và `d19_266.jpg`). Giả thuyết: người bị che một phần và rất nhỏ (cao khoảng 30 px trong ảnh 640 px), model gộp hai người thành một vật thể.
  - **Nhận nhầm (`truck`, `car`):** `d19_024.jpg`. Một xe tải bị tách thành ba box: box đúng (`truck` 0,95), thêm một `truck` 0,37 và một `car` 0,57 nằm trong thân và đầu xe. Ở round0 ảnh này chỉ có một box `truck`. Giả thuyết: xe tải dài và bị che một phần, model coi cabin và thùng như hai vật thể riêng. Dự đoán thêm của `truck` do ngưỡng conf 0,25 để lọt box 0,37.
  - **Nhận nhầm của `pedestrian`:** `N/A (FP = 0)`.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ảnh vòng 0 do tôi chọn để đa dạng, còn ảnh model chọn tập trung vào cảnh khó: ở round1 trung bình 5,8 box ở conf 0,05 (pool: 3,4), tức cảnh đông hoặc nhiều vật thể mơ hồ. Ở round2 có cả hai ảnh model không thấy gì (`d19_039.jpg`, `d19_048.jpg`), loại ảnh tôi khó nghĩ tới khi chọn tay. Tôi chưa so sánh được ánh sáng hay đoạn ghi vì không có ảnh pool trong gói kết quả.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test chỉ có 30 ảnh từ ba đoạn ghi, nên một vài box đúng hoặc sai cũng làm AP50 của lớp ít box thay đổi vài điểm. Mức giảm mAP50 ở round1 (0.841 → 0.803) và mức hồi phục ở round2 có thể nằm trong nhiễu, không nên diễn giải là round1 làm model tệ đi. Ba đoạn ghi cũng nghĩa là ảnh giống nhau theo từng đoạn, nên kết quả khó suy ra cho cảnh khác.
- Tôi dừng ở vòng 2, vì mAP50 chỉ tăng từ 0,803 lên 0,819 và vẫn thấp hơn round0 (0,841). Với bộ test 30 ảnh, chênh lệch cỡ này khó phân biệt với nhiễu, nên gán thêm 15 ảnh của round3 (đã có `selections/round3.txt`) chưa chắc đem lại lợi ích rõ ràng. Nếu có thêm hai giờ: gán và chạy round3, tăng số ảnh test (đặc biệt cho `truck` và `pedestrian`, hiện chỉ có 7 và 14 box), và kiểm tra lại nhãn của lớp `pedestrian`, nhất là các ca người đứng chồng lên nhau.
