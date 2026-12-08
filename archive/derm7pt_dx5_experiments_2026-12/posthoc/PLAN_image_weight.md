# Chẩn đoán: giảm trọng số nhánh ảnh lúc chấm, trên checkpoint lượt 2 (ghi TRƯỚC khi chạy, 30/11/2026)

## Câu hỏi
Lượt 2 (GA-ECBM dùng bảng MLP của ECBM, chuẩn hoá hàng, không cổng) có Macro F1 0.774 nhưng sửa 1–3 nhóm concept gần như
không đổi chẩn đoán (lợi ròng +0.05 điểm). Có phải do nhánh ảnh E_class quá tự tin so với phần concept không?

## Cách làm (không train, chỉ chấm validation 203 ca, 3 seed)
- Nạp checkpoint lượt 2 vào mô hình ECBM của gói dx5 (cùng tên tham số; bỏ θ, b_y, cổng vì lượt 2 không dùng).
- Posterior chính xác trên 8 640 tổ hợp, bảng MLP chuẩn hoá hàng, trọng số (a, 1, 1) với a = 1.0 / 0.7 / 0.5; dùng chung
  a cho mọi k (một phân phối đồng thời duy nhất).
- a = 1.0 phải khớp validation.json của Kaggle (dự đoán ≥ 99.5 %, F1 / AUC lệch ≤ 0.005).
- Chạy thêm trên checkpoint ECBM để đối chiếu (ECBM không train cho cách suy luận này).

## Cách đọc (trung bình 3 seed)
- **Có cơ sở cho lượt 3** (chặn gradient E_class trong ba loss thêm): ở a = 0.7 hoặc 0.5, lợi ròng 1–3 ≥ +0.5 điểm
  **và** Macro F1 k = 0 ≥ 0.7486 (cùng ngưỡng điều kiện 1 của lượt 2).
- **Đánh đổi:** lợi ròng tăng tới ≥ +0.5 điểm nhưng Macro F1 < 0.7486. Lượt 3 nhiều khả năng cũng chỉ đổi chỗ này; không
  đề xuất train trừ khi user muốn.
- **Không phải do cân bằng:** lợi ròng < +0.5 điểm ở cả hai mức. Bỏ lượt 3.

a chọn trên val **không** dùng làm cấu hình báo cáo; đây chỉ là phép chẩn đoán. Không đụng test.

Kết quả: `results/val_posthoc_image_weight.json`.

---

## Kết quả (30/11/2026, ghi SAU khi chạy)

a = 1.0 khớp validation.json Kaggle 100 % dự đoán ở cả 3 seed (checkpoint lượt 2 nạp đúng vào mô hình ECBM).

| Trung bình 3 seed | Macro F1 | AUC | Concept F1 | giúp / gây hại / lợi ròng 1–3 (từng seed) | acc k7 − k0 | gây hại k7 |
|---|---:|---:|---:|---|---:|---:|
| Lượt 2, a = 1.0 | 0.7742 | 0.9359 | 0.4277 | 1.92 / 1.88 / +0.05 % (+0.15 / −0.11 / +0.10) | +0.016 | 3.9 % |
| Lượt 2, a = 0.7 | 0.7675 | 0.9352 | 0.4293 | 2.28 / 2.30 / −0.02 % (+0.95 / −0.89 / −0.13) | +0.015 | 4.4 % |
| Lượt 2, a = 0.5 | 0.7657 | 0.9342 | 0.4303 | 2.93 / 3.18 / −0.26 % (+0.90 / −1.04 / −0.63) | +0.007 | 6.7 % |
| ECBM, a = 1.0 | 0.7285 | 0.9355 | 0.4382 | 1.99 / 1.21 / +0.79 % | +0.038 | 3.0 % |
| ECBM, a = 0.7 | 0.7245 | 0.9348 | 0.4395 | 2.91 / 1.82 / +1.10 % | +0.043 | 3.9 % |
| ECBM, a = 0.5 | 0.7125 | 0.9336 | 0.4385 | 3.73 / 2.44 / +1.29 % | +0.031 | 5.6 % |

**Theo cách đọc đã ghi: "không phải do cân bằng"** (lợi ròng lượt 2 < +0.5 điểm ở cả a = 0.7 và 0.5; seed 42 tăng, seed
123 và 2026 giảm). Giảm trọng số ảnh trên lượt 2 làm giúp và gây hại cùng tăng. Trên ECBM thì ngược lại: lợi ròng tăng
đều (+0.79 → +1.29) nhưng Macro F1 giảm (0.729 → 0.713). Tức là sau khi train lượt 2, phần concept (E_concept + bảng MLP)
là nguồn bằng chứng kém hơn của ECBM khi được tăng trọng số.
