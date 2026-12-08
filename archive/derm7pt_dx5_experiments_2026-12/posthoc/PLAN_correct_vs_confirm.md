# Chẩn đoán: sửa concept sai và xác nhận concept đúng, biên lớp thật (ghi TRƯỚC khi chạy, 30/11/2026)

Không train. Validation 203 ca, 3 seed, checkpoint có sẵn, chạy trên Mac. Không đụng test.

## Giao thức can thiệp chính (không đổi)
Mọi nhóm đã xác minh đều cố định về trạng thái thật, dù mô hình đoán đúng hay sai (gồm cả "sửa" và "xác nhận"); hậu
nghiệm tính từ toàn bộ tập bằng chứng, nên kết quả không phụ thuộc thứ tự thao tác. Quy tắc "chỉ cập nhật khi giá trị
concept đổi" chỉ dùng làm đối chứng: báo tỷ lệ tập con không cập nhật gì theo k.

## Mô hình chấm
1. GA-ECBM concept xáo trộn (lượt 1), w = 1 (tắt cổng lúc chấm).
2. Lượt 2: GA-ECBM dùng bảng MLP của ECBM (chuẩn hoá hàng), không cổng; trọng số 1 : 1 : 1.

"Đúng / sai" của một nhóm concept: so argmax p(c_g | x) lúc k = 0 với nhãn thật.

## Đo
**A. Sửa và xác nhận trên cùng nhóm ca.** Với k = 1, 2, 3: ca đủ điều kiện có ≥ k nhóm sai và ≥ k nhóm đúng. Mỗi ca lấy
trung bình trên mọi tập con k nhóm sai (sửa) và mọi tập con k nhóm đúng (xác nhận); rồi trung bình theo ca. Báo
Δ log p(y thật), giúp, gây hại, lợi ròng. k = 1 là kết quả chính. Nhóm xác nhận tách theo xác suất mô hình gán cho trạng
thái được xác nhận (k = 1: < 0.6, 0.6–0.8, ≥ 0.8).

**B. Biên trên ca chẩn đoán sai lúc k = 0.** Biên = log p(y thật) − max log p(y khác). Trước can thiệp tách biên thành phần
nhánh ảnh −w·[E_class(y thật) − E_class(y cạnh tranh)] và phần concept (phần còn lại). Với mỗi lần sửa k nhóm sai
(k = 1 chính): đổi sang đúng / biên tăng nhưng vẫn âm / biên giảm. Biên giảm: đếm theo nhóm concept và cặp lớp.

## Cách đọc (quyết định, trên lượt 2, k = 1, trung bình 3 seed; mỗi ca trọng số như nhau)
- **Đúng hướng nhưng hụt biên:** ≥ 55 % ca sai có Δbiên trung bình > 0 và trung vị Δbiên > 0. Khi đó train lượt 3 (chặn
  gradient qua E_class trong ba loss thêm; giữ giá trị E_class trong hậu nghiệm, loss nền và gradient qua E_concept /
  backbone) **nếu** phép chẩn đoán trọng số ảnh (`PLAN_image_weight.md`) không rơi vào trường hợp "không phải do cân bằng".
  Tiêu chí lượt 3 ghi riêng trước khi train.
- **Biên thường giảm:** ≤ 45 % ca sai có Δbiên > 0. Ưu tiên sửa quan hệ concept → nhãn, không train lượt 3.
- Giữa hai mức, hoặc hai phép chẩn đoán trái nhau: báo số, hỏi user.

Kết quả: `results/correct_vs_confirm.json`.

---

## Kết quả (30/11/2026, ghi SAU khi chạy)

Kiểm lại số của bản phân tích (lượt 1): ca đủ điều kiện 88.5 % (k = 1) / 32.5 % (k = 3); tỷ lệ không cập nhật theo quy
tắc bỏ qua 70.1 / 49.4 / 35.0 % ở k = 1 / 2 / 3. Khớp.

**A. Sửa và xác nhận (k = 1, cùng nhóm ca; trung bình 3 seed)**

| | Δ log p(y thật) | giúp | gây hại | lợi ròng |
|---|---:|---:|---:|---:|
| Lượt 1 (w = 1): sửa | +0.069 | 2.82 % | 1.92 % | +0.90 % |
| Lượt 1 (w = 1): xác nhận | −0.014 | 0.80 % | 1.13 % | −0.33 % |
| Lượt 2: sửa | +0.068 | 2.07 % | 1.71 % | +0.36 % |
| Lượt 2: xác nhận | −0.012 | 0.68 % | 1.02 % | −0.33 % |

Xác nhận theo xác suất mô hình gán cho trạng thái đúng (lượt 2): p < 0.6 giúp 2.31 % / gây hại 2.92 %; 0.6–0.8:
0.59 / 1.05 %; ≥ 0.8: 0.16 / 0.08 %. Khoá cứng một dự đoán còn bất định là nguồn gây hại chính của nhóm xác nhận. Với giao
thức chính, khoảng 70 % lần can thiệp k = 1 là xác nhận, nên lợi ròng 1–3 bị kéo xuống dù sửa có lợi.

**B. Biên trên ca sai (k = 1)**

| | Lượt 1 (w = 1) | Lượt 2 |
|---|---:|---:|
| Ca sai có Δbiên > 0 | 81.8 % | **77.9 %** |
| Trung vị Δbiên | +0.40 | **+0.44** |
| Cặp: đổi đúng / tăng vẫn âm / giảm | 9.6 / 62.6 / 27.8 % | 7.4 / 65.0 / 27.6 % |
| Biên lúc k = 0 của nhóm "tăng vẫn âm": ảnh / concept | −2.87 / −0.75 | −2.91 / −0.76 |
| Ca sai mà phần ảnh âm hơn phần concept | 87 % | 90 % |

Biên giảm tập trung ở pigmentation (45 % lần sửa), regression (49 %), vascular (40 %), blue-whitish veil (30 %); ít ở
pigment network (12 %), streaks (15 %), dots (22 %). Cặp lớp chủ yếu MEL↔NEV, MISC↔NEV.

**Phân tích thêm (ghi sau khi xem B, không phải tiêu chí):** với mỗi lần sửa k = 1, so trạng thái thật với đếm trên 413
ca train: log P(s | y thật) − log P(s | lớp cạnh tranh). Ở các lần **biên giảm**, trạng thái thật nghiêng về lớp cạnh
tranh ở 85 % (lượt 1) / 84 % (lượt 2); ở các lần **biên tăng**, chỉ 4 % / 6 %. Vậy biên giảm chủ yếu là ca không điển hình
(bằng chứng concept thật chỉ sang lớp khác), không phải bảng concept → nhãn ngược chiều dữ liệu.

**Theo cách đọc đã ghi:** biên trên lượt 2 là **"đúng hướng nhưng hụt biên"** (77.9 % ≥ 55 %, trung vị > 0). Nhưng phép
chẩn đoán trọng số ảnh rơi vào **"không phải do cân bằng"** ⇒ hai phép chẩn đoán trái nhau ⇒ **chưa train lượt 3, hỏi
user.** Mã lượt 3 đã viết và kiểm (`PLAN_ga_mlprn_detachcls.md`).
