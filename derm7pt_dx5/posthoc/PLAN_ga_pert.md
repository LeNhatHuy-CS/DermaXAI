# Lượt train 1 sau hậu kiểm: GA-ECBM học trên concept xáo trộn (ghi TRƯỚC khi train, 30/11/2026)

## Vì sao
Nguyên tắc của user: không sửa mã gốc ECBM, nên muốn so công bằng thì GA-ECBM phải dùng cùng loại concept với ECBM.
ECBM gốc dùng concept đã xáo trộn (cy_augment: 20 % ca, 20 % nhóm) cho L_xc và L_cy. GA-ECBM hiện dùng đúng như vậy ở
loss nền 3 : 1 : 1, nhưng ba loss thêm (posterior, can thiệp, đơn điệu) lại dùng concept **sạch**. Đây là bất đối xứng:
một phần lợi thế concept / can thiệp của GA có thể đến từ nhãn sạch chứ không phải từ mô hình.

## Thay đổi duy nhất
`CONCEPT_TARGETS = "perturbed"`: ba loss thêm dùng **đúng tensor concept đã xáo trộn** của loss nền trong cùng batch
(đích concept của loss biên, giá trị các nhóm "đã xác minh" của loss can thiệp và đơn điệu). Mọi thứ khác giữ nguyên
như GA-ECBM B3-ISIC 512 đã chạy:
- checkpoint ISIC (cùng sha256), ảnh 512;
- SGD, 100 epoch, batch 64, accumulate 8;
- cổng w(k) và các trọng số loss;
- chọn checkpoint theo Macro F1 val (`best_f1`).

Nhóm kết quả: `ga_ecbm_pert_efficientnet_b3_isic_512_bestf1_paper`, seed 42 / 123 / 2026. Train trên Kaggle (T4),
**chỉ chấm validation** (203 ca); không đụng test.

## Mốc: GA-ECBM nhãn sạch hiện có (val, trung bình 3 seed)

| Chỉ số | Giá trị |
|---|---:|
| Macro F1 k = 0 | 0.7682 |
| AUC k = 0 | 0.9347 |
| Concept Macro F1 (posterior) | 0.4322 |
| Concept Macro F1 (E_concept trực tiếp) | 0.3837 |
| giúp / gây hại / lợi ròng khi sửa 1–3 nhóm | 2.41 / 2.18 / +0.23 % |
| acc k = 7 − acc k = 0 | −0.016 |
| Chỉ nhánh ảnh: Macro F1 / AUC | 0.7502 / 0.9350 |
| Chỉ nhánh concept: Macro F1 / AUC | 0.6551 / 0.8690 |

ECBM chính thức (val, 3 seed): Macro F1 0.7586, AUC 0.9105, concept F1 0.4160, gây hại 1–3 32.77 %.

## Cách đọc kết quả (lượt kiểm công bằng, không phải cải tiến)

Lợi thế của GA-ECBM **đứng vững khi dùng concept xáo trộn** nếu GA_pert thoả đủ 4 điều kiện (trung bình 3 seed):

| # | Điều kiện | Ngưỡng |
|---|---|---|
| P1 | Macro F1 k = 0 | ≥ 0.7582 (GA sạch − 0.01) |
| P2 | AUC k = 0 | ≥ 0.9297 (GA sạch − 0.005) |
| P3 | Concept Macro F1 (posterior) | ≥ 0.4222 (GA sạch − 0.01) |
| P4 | gây hại 1–3 | ≤ 3.18 % (GA sạch + 1.0 điểm) |

- **Đủ 4:** lợi thế của GA không phụ thuộc nhãn sạch. Từ nay báo GA_pert làm bản GA chính, vì nó đúng nguyên tắc
  "không sửa mã gốc". Nếu GA_pert hơn hẳn GA sạch thì vẫn báo cả hai.
- **Hụt P3 hoặc P4:** một phần lợi thế concept / can thiệp của GA là do nhãn sạch. Ghi thẳng mức hụt vào khóa luận.
- **Hụt P1 hoặc P2:** nhãn sạch đang giúp cả chẩn đoán. Ghi thẳng.

Báo thêm, không phải tiêu chí:
- so với ECBM chính thức và ECBM tính chính xác chuẩn hoá hàng 1 : 1 : 1 (hậu kiểm 30/11);
- chỉ nhánh ảnh, chỉ nhánh concept, concept đọc thẳng từ E_concept;
- đường can thiệp k = 0…7, gây hại theo cả hai mẫu số;
- chấm lại bằng `posthoc/run_posthoc.py` (`posterior`, `gate_off`) sau khi tải checkpoint về.

## Lượt sau (chỉ làm sau khi có kết quả lượt này, ghi tiêu chí riêng trước khi train)
GA-ECBM thay bảng θ cộng tính bằng MLP E_global chuẩn hoá hàng (log p(y | c)), w(k) ≡ 1, giữ loại concept theo kết
quả lượt này.

---

## Kết quả (30/11/2026 18:20, ghi SAU khi chạy)

Kernel `ehehee/dermaxai-nb-ga-pert-b3isic-512-bestf1` (T4 × 2, 16:24 → 18:19). Kết quả và checkpoint ở
`notebooks/results/derm7pt_dx5/ga_ecbm_pert_efficientnet_b3_isic_512_bestf1_paper/`. Val, `test_evaluated = false`.

| Chỉ số (TB 3 seed) | Concept xáo trộn | Nhãn sạch | Δ |
|---|---:|---:|---:|
| Macro F1 k = 0 | 0.7561 (0.764 / 0.748 / 0.757) | 0.7682 | −0.012 |
| AUC k = 0 | 0.9339 | 0.9347 | −0.001 |
| Accuracy k = 0 | 0.7685 | 0.7734 | −0.005 |
| Concept Macro F1 (posterior) | 0.4402 | 0.4322 | +0.008 |
| Concept Macro F1 (E_concept trực tiếp) | 0.3991 | 0.3837 | +0.015 |
| giúp / gây hại / lợi ròng 1–3 | 2.81 / 2.22 / +0.59 % | 2.41 / 2.18 / +0.23 % | |
| acc k = 7 − acc k = 0 | +0.003 | −0.016 | +0.020 |
| Chỉ nhánh ảnh: Macro F1 / AUC | 0.7295 / 0.9334 | 0.7502 / 0.9350 | |
| Chỉ nhánh concept: Macro F1 / AUC | 0.6121 / 0.8686 | 0.6551 / 0.8690 | |
| Epoch được chọn | 90 / 52 / 48 | 47 / 49 / 47 | |

- P1 Macro F1 ≥ 0.7582: **KHÔNG ĐẠT** (0.7561, hụt 0.002).
- P2 AUC ≥ 0.9297: ĐẠT.
- P3 concept F1 ≥ 0.4222: ĐẠT.
- P4 gây hại 1–3 ≤ 3.18 %: ĐẠT.

**Theo cách đọc đã ghi:** lợi thế concept và can thiệp của GA **không phụ thuộc nhãn sạch** (P3, P4 đạt; concept còn
tăng nhẹ). Nhãn sạch có giúp Macro F1 chẩn đoán khoảng 0.012 (hụt P1), AUC không đổi. Với concept xáo trộn, Macro F1
của GA (0.756) ngang ECBM chính thức (0.759).

**Chấm lại trên Mac** (`run_posthoc.py --models ga_ecbm_pert`): khớp 100 % dự đoán với Kaggle ở cả 3 seed.
- Cổng đã học: gây hại theo k = 1…7 là 1.4 → 2.2 → 3.0 → 3.9 → 4.9 → 6.1 → 7.6 %; acc k = 7 0.772; F1 k = 7 0.692.
- Tắt cổng (w ≡ 1, chỉ lúc chấm): 1.3 → 1.8 → 2.1 → 2.3 → 2.4 → 2.6 → 3.0 %; acc k = 7 0.790; F1 k = 7 0.745; gây hại
  1–3 1.74 %, lợi ròng 1–3 +0.49 %.
- Cùng chiều với GA nhãn sạch: cổng là nguyên nhân gây hại tăng theo k ở Derm7pt.
