# ECBM chấm bằng liệt kê chính xác trên Derm7pt 5 lớp: kế hoạch và tiêu chí

Viết ngày 20/12/2026, trước mọi lượt chạy của quy trình này trên các checkpoint dưới đây. Chưa có số nào.

## Câu hỏi

Trong bài báo, trên CelebA, ECBM được chấm bằng posterior chính xác (liệt kê mọi tổ hợp khái niệm) đạt AUC can thiệp
ngang GA-ECBM. Derm7pt có 7 nhóm khái niệm với 3·3·5·4·3·2·8 = 8.640 tổ hợp, cũng liệt kê được. Trên Derm7pt 5 lớp,
ECBM chấm như vậy có đạt mức can thiệp của GA-ECBM không? (Kiểm tra trước câu hội đồng có thể hỏi.)

Ghi chú công khai: ngày 30/11 có một phân tích thử trên validation (cấu hình khác, có hiệu chỉnh) cho thấy ECBM suy luận
chính xác can thiệp ngang hoặc hơn GA-ECBM. Kế hoạch này không dùng lại phân tích đó.

## Thiết kế (cố định trước khi chạy)

- **Mô hình:** checkpoint ECBM của khoá luận, cấu hình EfficientNet-B3 tiền huấn luyện ISIC 2019, ảnh 512, chọn theo
  Macro F1 validation, seed 42, 123, 2026, 7, 99. Không train lại. GA-ECBM, Black-box, CBM dùng kết quả đã có.
- **Chấm `exact`:** với mỗi ảnh và mọi tổ hợp c của 7 nhóm,
  `E(x, c, y) = λ_xy·E_class(x, y) + λ_xc·Σ_g E_g(x, c_g) + λ_cy·E_global(c, y)`, `E_global` là MLP của ECBM (không sửa).
  Nhóm đã xác minh giữ trạng thái thật; `p(y | x, c_S)` tỉ lệ với tổng `exp(−E)` trên các tổ hợp khớp `c_S`; nhãn = argmax.
  Không chuẩn hoá, không nhiệt độ, không thay đổi năng lượng.
- **Trọng số (λ_xy, λ_xc, λ_cy), 4 ứng viên đặt trước:** (1, 1, 0.01) trọng số suy luận chính thức; (1, 1, 1);
  (1, 1, 3) trọng số giữ ảnh; (3, 1, 1) trọng số lúc train. Chọn **một** bộ cho mọi seed và mọi k theo AUC can thiệp
  trung bình trên **validation** (5 seed). Đối chứng phụ (chỉ báo cáo): lịch chính thức, (1, 1, 0.01) khi chưa sửa,
  (0, 0, 3) khi đã sửa.
- **Giao thức:** như chương Derm7pt: 128 tập con của 7 nhóm (kể cả rỗng), `dx5.metrics.score_interventions`; AUC can
  thiệp = diện tích dưới đường độ chính xác theo k = 0..7, chuẩn hoá về [0, 1]; gây hại / sửa đúng k = 1–3 trên toàn
  bộ ca; Macro F1, ROC-AUC khi chưa can thiệp.
- **Tập test:** chấm đúng một lần với bộ trọng số đã chọn, chỉ sau khi lựa chọn được ghi vào file này và người dùng
  đồng ý riêng.
- **Chạy:** CPU của máy (người dùng cho phép ngày 20/12), chỉ suy luận.

## Tiêu chí (cố định trước khi chạy; ngưỡng 0.02 như bài báo)

Δ = AUC can thiệp (GA-ECBM) − AUC can thiệp (ECBM exact) trên test, từng seed và trung bình.
- **Suy luận chính xác giải thích ưu thế can thiệp của GA-ECBM trên Derm7pt:** Δ trung bình < 0.02.
- **Dạng cộng có thêm đóng góp:** Δ trung bình ≥ 0.02 và Δ > 0 ở cả 5 seed.
- Còn lại: **một phần**.

Gây hại k = 1–3, sửa đúng, Macro F1, ROC-AUC báo cáo kèm, không có tiêu chí.

## Lựa chọn trên validation (ghi ngày 20/12/2026, trước mọi lần chấm test)

Bảng ở `ecbm_exact_val.md` (CPU, khoảng 20 phút). AUC can thiệp trung bình 5 seed: (1, 1, 0.01) **0.7603**,
(1, 1, 1) 0.7259, (1, 1, 3) 0.5377, (3, 1, 1) 0.7581; đối chứng phụ (lịch chính thức, liệt kê chính xác) 0.3192.
Tham chiếu validation: GA-ECBM 0.7665, ECBM gốc 0.5142. Bộ được chọn cho test: **(1, 1, 0.01)**.

Ghi chú: với (1, 1, 0.01), số hạng khái niệm–nhãn gần như không có trọng lượng nên việc sửa khái niệm gần như không đổi
dự đoán (sửa đúng 0.06 %, gây hại 0.01 % ở k = 1–3); AUC can thiệp của nó gần bằng độ chính xác khi chưa can thiệp.
Quy tắc chọn theo AUC can thiệp đã cố định trước nên vẫn giữ; các bộ khác chỉ báo cáo trên validation.

## Kết quả test và kết luận (21/12/2026, chấm một lần trên Kaggle CPU, kernel riêng tư `ehehee/dermaxai-test-ecbm-exact-512-cpu`)

Kiểm lại validation trên Kaggle: khớp tuyệt đối với số chạy trên máy ở cả 5 seed (lệch 0.0). Số ở `test/`.

| Test, 5 seed | AUC can thiệp | Gây hại k1–3 | Sửa đúng k1–3 | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|
| ECBM exact (1, 1, 0.01) | 0.7968 ± 0.0135 | 0.01 % | 0.02 % | 0.7305 ± 0.0179 | 0.9488 ± 0.0059 |
| GA-ECBM | 0.8003 ± 0.0162 | 2.05 % | 2.50 % | 0.7272 ± 0.0174 | 0.9460 ± 0.0055 |
| ECBM gốc | 0.5290 ± 0.0331 | 34.46 % | 4.50 % | 0.7283 ± 0.0158 | 0.9318 ± 0.0085 |

Δ = GA-ECBM − ECBM exact từng seed: +0.0244, +0.0117, +0.0250, −0.0043, −0.0391; trung bình +0.0035.
Kết luận theo tiêu chí: **suy luận chính xác giải thích ưu thế can thiệp**. Lưu ý: bộ trọng số được chọn gần như không
phản ứng với khái niệm (sửa đúng 0.02 %), nên AUC can thiệp của nó gần bằng độ chính xác khi chưa can thiệp.
