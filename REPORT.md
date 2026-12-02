# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính.

Mã số: 2A202603299
Link fork GitHub: https://github.com/NguyenVanTho2805/K5-L2L3-Lab-Day18-NguyenVanTho-2A202603299-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân, GPU NVIDIA GeForce RTX 2050 4 GB (PyTorch 2.14.1 + CUDA 12.6, ultralytics 8.4.214)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `labels` sau khi rà:

| Tập | Sau khi rà | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---|---:|---:|---:|---:|
| test_real (24 ảnh) | 106 car, 25 person | 120 | 5 | 6 | 18 |
| real_train (30 ảnh) | 140 car, 13 person | 145 | 1 | 7 | 31 |

Nhãn gán sẵn của YOLO26x có bốn loại lỗi lặp lại. Thứ nhất, nắp ca-pô của chính xe ghi hình ở đáy ảnh bị gán `car`: 28 box trong tập train (ví dụ `r047`, `r054`, `r061`) và 2 box trong tập test (`r019`, `r030`); đây là phần lớn số box bị xóa. Thứ hai, người đang đi xe đạp bị gán `person`, đã xóa ở `r011`, `r014`, `r018`, `r025`, `r029`, `r031`, `r033`, `r034`. Thứ ba, vật không phải xe bị gán `car`: biển hiệu màu xanh ở `r031`, bụi cây tối ở `r077`, đèn đặt trên bồn cây ở `r032`. Thứ tư, gán sai lớp và bỏ sót: người đi bộ áo trắng ở `r030` bị gán `car` (đổi sang `person`); xe tải bị sót ở `r053` và `r059`, hai người đi bộ bị sót ở `r058` (box gán sẵn chỉ ôm nửa thân dưới của một người, đã kéo lại cho sát cả người).

Trường hợp khó quyết định nhất là `r012`: ảnh rất tối, có một bóng người áo hồng cạnh một vật có dạng bánh xe mảnh. Không phân biệt chắc được là người đứng, người dắt xe hay người đang đạp xe; box này được xóa theo quy tắc bỏ người đi xe. Ca khó thứ hai là `r027`: một người áo xanh bên lề (giữ `person` vì không thấy rõ xe) và một người mặc đồ tối đứng cạnh cọc tiêu (thêm `person`). Các xe ở rất xa nhỏ hơn khoảng 12×12 pixel được bỏ qua, nhưng ranh giới này là ước lượng bằng mắt trên ảnh 480×300.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.9 | 63.9 | 19.9 | 85.4 |
| synth_only | 31.6 | 43.1 | 20.1 | 97.0 |

Model chỉ học ảnh mô phỏng đạt 97.0 AP50 trên ảnh mô phỏng nhưng chỉ 31.6 trên ảnh thật, tức gap 97.0 − 31.6 = 65.4 điểm. Recall trên ảnh thật chỉ 27.5% trong khi precision 81.8%: model ít đoán sai nhưng bỏ sót phần lớn vật. Trong `results/synth_only_misses.jpg`, ở ảnh `r028` (bãi đỗ xe lúc chiều tối) model chỉ tìm được một xe trắng ở giữa, còn bỏ sót cả dãy xe đỗ nhỏ bên trái, ba người đi bộ và chiếc bán tải trắng lớn bị cắt ở mép phải. Ở `r020`, các xe đỗ nhỏ sau dải phân cách cũng bị bỏ sót, chỉ xe lớn ở gần được tìm thấy.

Khác biệt rõ nhất giữa hai nguồn là kích thước và bối cảnh của vật. Trong ảnh mô phỏng (xem `results/thu4_batch.jpg`), xe và người thường lớn, đứng riêng lẻ giữa đường, viền sắc nét, ánh sáng đều. Trong ảnh thật, phần lớn xe là xe đỗ ở xa chỉ cao 10–20 pixel, che nhau, nằm trong bóng cây, ảnh có nhòe chuyển động và lóa kính. Vì vậy model học từ ảnh mô phỏng không nhận ra các xe nhỏ, tối và bị che. Lớp `person` yếu ở cả hai baseline (khoảng 20 AP50); với `real_only` lý do là 30 ảnh train thật chỉ có 13 người.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả các lượt dùng seed 0, 400 iterations, imgsz 480, freeze 10, giống hai baseline, để mỗi lượt chỉ khác lượt trước một yếu tố. Ảnh mô phỏng không lọc theo điều kiện (không dùng `night`, `rain`, `fog`, `min_car`, `min_person` hay `synth.exclude`): lab lấy ngẫu nhiên theo seed 100 hoặc 200 ảnh trong 448 ảnh.

| Lượt | Thay đổi so với lượt gốc | AP50 thật | car | person |
|---|---|---:|---:|---:|
| thu1 | real_only + 200 ảnh mô phỏng | 48.9 | 69.4 | 28.4 |
| thu2 | thu1, giảm còn 100 ảnh mô phỏng | 47.8 | 70.2 | 25.4 |
| thu3 | thu2 + `fliplr` 0.5 (đơn giản) | 48.7 | 68.7 | 28.6 |
| thu4 | thu3 + `mosaic` 0.5 (nâng cao) | 50.9 | 68.1 | 33.7 |
| thu5 | thu3 + 100 bản sao synthetic đổi màu `style: hist` (nâng cao) | 47.0 | 68.8 | 25.1 |
| thu6 | thu4, tăng lên 200 ảnh mô phỏng | 47.2 | 69.4 | 25.0 |

**thu1.** Giả thuyết: thêm 200 ảnh mô phỏng giúp ảnh thật vì có thêm nhiều ví dụ `person`. Kết quả: AP50 thật tăng từ 41.9 lên 48.9, `person` từ 19.9 lên 28.4, `car` từ 63.9 lên 69.4. Giả thuyết được ủng hộ. Quyết định: thử lượng ít hơn để xem ảnh thật có bị lấn át không.

**thu2.** Giả thuyết: 100 ảnh mô phỏng để ảnh thật chiếm tỉ lệ lớn hơn sẽ hợp hơn. Kết quả: 47.8, thấp hơn thu1 1.1 điểm; `car` nhỉnh hơn (70.2) còn `person` thấp hơn (25.4). Chênh lệch này quá nhỏ so với độ nhiễu của 24 ảnh nên không kết luận được lượng nào tốt hơn. Quyết định: đi tiếp từ thu2 vì train nhanh hơn và mỗi epoch có tỉ lệ ảnh thật cao hơn.

**thu3 (đơn giản).** Giả thuyết: lật ngang không làm sai nhãn vì cảnh đường phố gần đối xứng, nên tăng nhẹ AP50. Kết quả: 48.7 (+0.9 so với thu2), recall tăng từ 53.4 lên 58.0. Mức tăng nằm trong nhiễu nhưng không gây hại. Quyết định: giữ `fliplr` làm nền cho các lượt nâng cao.

**thu4 (nâng cao).** Giả thuyết: mosaic thu nhỏ vật và đặt vật của ảnh thật cạnh nền ảnh mô phỏng, giúp vật nhỏ ở xa. Kết quả: 50.9, cao nhất; `person` lên 33.7, `car` gần như không đổi (68.1). Trong `results/thu4_batch.jpg`, các ô ghép vẫn giữ box khớp với người và xe; ô `r046` (ảnh thật) được thu nhỏ và đặt trên nền ảnh mô phỏng, dãy xe đỗ ở xa vẫn còn nhận ra và box vẫn ôm đúng, nhưng các box đã rất nhỏ. Một quan sát phụ: nhiều ảnh mô phỏng có một xe buýt lớn không được gán nhãn (đúng quy tắc bỏ xe buýt) đứng ngay sau người.

**thu5 (nâng cao).** Giả thuyết: đổi màu ảnh mô phỏng theo histogram của ảnh train thật sẽ thu hẹp khác biệt màu sắc. Kết quả: 47.0, thấp hơn thu3 1.7 điểm, tức không giúp. `results/thu5_augmented.jpg` cho thấy lý do: với ảnh mô phỏng ban ngày, bản đổi màu trông gần ảnh thật hơn (tương phản cao hơn), nhưng với hai ảnh ban đêm, phép khớp histogram kéo sáng mặt đường thành nhiễu hạt nhiều màu và ám xanh, không giống ảnh thật nào. Người và xe vẫn nhận ra, box không đổi. Quyết định: không dùng `style: hist` khi chưa lọc bỏ ảnh đêm.

**thu6 (kết hợp).** Giả thuyết: giữ `fliplr` + `mosaic` của thu4 và tăng lên 200 ảnh mô phỏng như thu1 sẽ cộng dồn hai phần lợi. Kết quả: 47.2, thấp hơn thu4 3.7 điểm và thấp hơn cả thu1. Giả thuyết bị bác bỏ ở seed này. Một cách giải thích là với cùng 400 iterations, 230 ảnh chỉ chạy khoảng 14 epoch nên giai đoạn tắt mosaic ở cuối chiếm phần lớn hơn và mỗi ảnh thật được xem ít lần hơn. Cũng có thể đây chỉ là nhiễu: khoảng cách thu4–thu6 cho thấy dao động giữa các lượt có thể tới vài điểm.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.9 | 63.9 | 19.9 | 52.7 | 71.1 | 85.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.6 | 43.1 | 20.1 | 27.5 | 81.8 | 97.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 50.9 | 68.1 | 33.7 | 56.5 | 69.8 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 48.9 | 69.4 | 28.4 | 51.1 | 77.0 | 99.6 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 48.7 | 68.7 | 28.6 | 58.0 | 71.0 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 47.8 | 70.2 | 25.4 | 53.4 | 71.4 | 99.8 |
| thu6 | 30+200+0 | 400 | 480 | 10 | 47.2 | 69.4 | 25.0 | 54.2 | 68.3 | 99.8 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 47.0 | 68.8 | 25.1 | 55.7 | 71.6 | 99.6 |

Cấu hình đã chọn: `thu4` (30 ảnh thật + 100 ảnh mô phỏng, `fliplr` 0.5, `mosaic` 0.5). AP50 trên 24 ảnh thật là 50.9, cao hơn `real_only` 9.0 điểm (50.9 − 41.9). Phần tăng chủ yếu ở `person` (+13.8 điểm), còn `car` tăng 4.2 điểm.

Kết luận chắc chắn nhất là trộn ảnh mô phỏng với ảnh thật có ích: cả sáu lượt trộn đều cao hơn `real_only` từ 5.1 đến 9.0 điểm, trong khi chỉ dùng ảnh mô phỏng thì kém `real_only` 10.3 điểm. Các kết luận về từng phép augmentation yếu hơn nhiều: sáu lượt trộn nằm trong khoảng 47.0–50.9, và hai lượt chỉ khác nhau lượng synthetic (thu4 và thu6) đã lệch 3.7 điểm.

Giới hạn: `thu4` được chọn vì có điểm cao nhất trên chính 24 ảnh dùng để so sáu cấu hình, nên con số 50.9 lạc quan hơn thực tế; cấu hình thắng có thể thắng một phần do may mắn trên tập nhỏ này. Tập test chỉ có 25 `person`, nên một vài người được tìm thêm hoặc bỏ sót đã đổi AP50 `person` vài điểm. Mỗi cấu hình mới chạy một seed, chưa đo được độ dao động giữa các lần chạy. Mức cải thiện thật cần được kiểm trên tập chấm riêng, và nên chạy lại `thu4` với vài seed khác trước khi tin vào thứ hạng giữa các lượt trộn.
