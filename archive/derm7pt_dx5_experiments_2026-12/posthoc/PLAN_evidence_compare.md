# Chẩn đoán: bằng chứng concept của lượt 2 so với ECBM chuẩn hoá hàng 1 : 1 : 1 (ghi TRƯỚC khi chạy, 30/11/2026)

Không train. Validation 203 ca, 3 seed (mỗi seed so checkpoint lượt 2 với checkpoint ECBM cùng seed), đặc trưng đã trích.
Không đụng test.

## Câu hỏi
Lượt 2 học bằng chứng concept kém hữu ích hơn, hay bằng chứng tương tự đang phải vượt một biên ảnh lớn hơn?

## Đo
- Cả hai mô hình: posterior chính xác trên 8 640 tổ hợp, bảng MLP chuẩn hoá hàng, trọng số 1 : 1 : 1.
- Mỗi (ca, nhóm) ở k = 1. Cặp lớp cố định cho cả hai mô hình: lớp thật y và lớp cạnh tranh r = argmax_{y′ ≠ y} của trung
  bình log p(y′ | x) lúc k = 0 của hai mô hình (cùng seed).
- Bằng chứng concept của một lần can thiệp: Δ = [log p(y) − log p(r)] sau − trước. Trọng số ảnh không đổi nên phần ảnh
  triệt tiêu; Δ chỉ đến từ E_concept và bảng MLP.
- Chia (ca, nhóm) theo dự đoán concept lúc k = 0 của **cả hai** mô hình: cả hai sai (sửa), cả hai đúng (xác nhận), lệch
  nhau (báo riêng).
- Phần ảnh của biên lúc k = 0: −[E_class(y) − E_class(r)], trên các ca mà ít nhất một mô hình chẩn đoán sai.
- Hiệu ghép cặp lượt 2 − ECBM, khoảng tin cậy 95 % bootstrap theo ca (gộp 3 seed, 2 000 lần).

## Cách đọc
- **Bằng chứng concept của lượt 2 yếu hơn rõ rệt:** ở nhóm sửa, Δ trung bình của lượt 2 thấp hơn ECBM ≥ 20 % và khoảng
  tin cậy của hiệu không chứa 0. Khi đó ưu tiên tìm nguyên nhân ở E_concept hoặc bảng MLP.
- **Bằng chứng tương tự, biên ảnh sâu hơn:** ở nhóm sửa, hiệu Δ trong khoảng ±10 % hoặc khoảng tin cậy chứa 0, **và**
  phần ảnh của biên ở lượt 2 âm hơn ECBM (khoảng tin cậy của hiệu không chứa 0). Khi đó có cơ sở cụ thể cho detach E_class.
- Ngoài hai trường hợp trên: báo số, không kết luận.
- Nhóm xác nhận: báo hiệu Δ để biết lượt 2 mất nhiều hơn khi xác nhận hay không.

Kết quả: `results/evidence_compare.json`.

---

## Kết quả (30/11/2026, ghi SAU khi chạy)

| Bằng chứng concept Δ, k = 1, gộp 3 seed | cặp | lượt 2 | ECBM | hiệu (KTC 95 %) | lượt 2 thấp hơn ở |
|---|---:|---:|---:|---|---:|
| Sửa (cả hai đoán sai) | 1 081 | +0.044 | +0.052 | −0.008 [−0.022, +0.007] (−15 %) | 51 % |
| Xác nhận (cả hai đoán đúng) | 2 825 | +0.110 | +0.107 | +0.003 [−0.001, +0.007] (+3 %) | 48 % |
| Lệch nhau | 357 | +0.057 | +0.077 | −0.020 [−0.051, +0.011] | 52 % |

Phần ảnh của biên lúc k = 0 trên 190 ca mà ít nhất một mô hình sai: lượt 2 −1.27, ECBM −1.33, hiệu +0.06
[−0.33, +0.46]; lượt 2 âm hơn ở 49 % ca.

**Theo cách đọc đã ghi: không rơi vào trường hợp nào ⇒ không kết luận.** Bằng chứng concept của lượt 2 không yếu hơn rõ
rệt (khoảng tin cậy chứa 0), và phần ảnh của biên cũng không sâu hơn ECBM trên cùng ca.

**Phân tích thêm (ghi sau khi xem kết quả, không phải tiêu chí):** giúp / gây hại k = 1 theo việc mỗi mô hình đúng hay
sai lúc k = 0 trên cùng ca (gộp 3 seed, số lần trên 7 nhóm × số ca).

| Ca lúc k = 0 | số ca | lượt 2: giúp / gây hại | ECBM: giúp / gây hại |
|---|---:|---|---|
| Cả hai sai | 95 | 32 / 0 | 14 / 0 |
| Lượt 2 sai, ECBM đúng | 38 | 17 / 0 | 0 / 14 |
| Lượt 2 đúng, ECBM sai | 57 | 0 / 25 | 35 / 0 |
| Cả hai đúng | 419 | 0 / 32 | 0 / 23 |
| Tổng (k = 1) | 609 | 1.15 % / 1.34 % | 1.15 % / 0.87 % |

Trên các ca hai mô hình cùng đúng hoặc cùng sai, lượt 2 có lợi ròng 0 (32 / 32), ECBM −9 (14 / 23). Chênh lệch lợi ròng
nghiêng về ECBM đến từ các ca lệch nhau, tức ca nằm sát ranh giới: mô hình nào đoán đúng ca đó lúc k = 0 thì hay mất nó
khi can thiệp. Lượt 2 có nhiều ca như vậy hơn (57 so với 38), nên accuracy k = 0 cao hơn nhưng gây hại cũng nhiều hơn.
Accuracy sau can thiệp của lượt 2 vẫn cao hơn ECBM ở mọi k (k = 1–3: 0.782 so với 0.758; k = 7: 0.798 so với 0.788).
Tiêu chí lợi ròng (so với chính k = 0 của mô hình) vì vậy thiên về mô hình xuất phát thấp hơn.
