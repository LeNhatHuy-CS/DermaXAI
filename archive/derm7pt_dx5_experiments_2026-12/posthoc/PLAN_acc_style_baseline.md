# Baseline kiểu ACC-ECBM: concept dự đoán → bảng EBM (không nhánh ảnh)

Ghi ngày 07/12/2026, trước khi chạy. User: "t áp dụng theo như acc-ecbm có đc k" → chọn bản nhanh (a), "ok tiến hành đi".

## Mục đích
Thêm một dòng so sánh với hướng ACC-ECBM của thầy. Trong ACC-ECBM, chẩn đoán chỉ đi qua concept rồi vào Explainable Boosting
Machine, không có nhánh ảnh nối thẳng tới chẩn đoán. Câu hỏi: bỏ nhánh ảnh thì mất bao nhiêu so với Additive không cổng.

Đây là **dòng baseline để báo cáo**, không phải cải tiến, nên không có ĐẠT/KHÔNG ĐẠT.

## Cách làm (hậu kiểm, không train lại)
- Dùng 5 seed 42, 123, 2026, 7, 99 của Additive không cổng (`ga_ecbm_nogate_efficientnet_b3_isic_512_bestf1_paper`):
  `energies_val.pt`, `validation.json`, `ebm_tables.json` (bảng EBM học trên concept thật của train, đã có từ lượt trước).
- Cùng posterior chính xác của mô hình, với trọng số nhánh ảnh w = 0 (bỏ −E_class):
  log p(y | x, c_S) = b_y + Σ_{g∈S}[−E_g(c*) + f_g(y, c*)] + Σ_{g∉S} LSE_s[−E_g(s) + f_g(y, s)] − log Z.
  Concept chưa xác minh được lấy tổng theo xác suất concept dự đoán từ ảnh (E_g). Đây là dạng mềm của "concept dự đoán → EBM".
- Khác ACC-ECBM ở ba điểm: không có hiệu chỉnh tương quan ACC, không có sinh hiệu, EBM học trên concept thật thay vì concept dự đoán.

## Các dòng báo cáo (val, trung bình 5 seed)
1. Additive không cổng: θ cộng nhánh ảnh (w = 1). Chấm lại phải khớp `validation.json` (lệch < 2e-3). Đây là phép kiểm code.
2. Concept → θ: bảng của chính mô hình, w = 0.
3. **Concept → EBM: bảng EBM, w = 0 (baseline kiểu ACC).**

Chỉ số: Acc, Macro F1, ROC-AUC, concept acc, concept F1, int AUC (w như dòng), gây hại k1–3, accuracy khi sửa cả 7 nhóm.

## Dự đoán ghi trước
Dòng 3 có Macro F1 thấp hơn dòng 1 ít nhất 0.05. Concept → chẩn đoán trên Derm7pt chỉ khoảng 0.55–0.60, CBM 5 lớp có F1 0.60.

## Không làm
- Không chọn thêm siêu tham số trên val.
- Không chấm test.
- Không thêm hiệu chỉnh ACC (đó là lượt (b), chưa duyệt).

## Kết quả 07/12 (val, 5 seed, kernel ehehee/dermaxai-acc-style-baseline)
Kiểm khớp qua ở cả 5 seed: dòng 1 khớp `validation.json`, bảng EBM với w = 1 khớp số "ebm" của lượt trước.

| Dòng | Acc | F1 | AUC | concept acc | concept F1 | int AUC | gây hại k1–3 | acc sửa 7 nhóm |
|---|---|---|---|---|---|---|---|---|
| Additive không cổng | 0.769 ± 0.019 | 0.760 ± 0.009 | 0.931 | 0.694 | 0.434 | 0.781 | 1.6% | 0.793 |
| Concept → θ (w = 0) | 0.641 ± 0.101 | 0.561 ± 0.087 | 0.863 | 0.699 | 0.416 | 0.573 | 14.3% | 0.537 |
| **Concept → EBM (w = 0), kiểu ACC** | 0.659 ± 0.061 | **0.565 ± 0.069** | 0.843 | 0.701 | 0.416 | 0.578 | 15.5% | 0.535 |

Dự đoán ghi trước **đúng**: F1 concept → EBM thấp hơn Additive không cổng 0.195 (≥ 0.05).
Dù biết đủ 7 concept thật, đường chỉ có concept chỉ đạt accuracy 0.535. Sửa concept gây hại khoảng 15% ca.
Concept → θ chỉ để tham chiếu: θ được học làm phần bổ sung cho nhánh ảnh, không phải bộ dự đoán độc lập.
