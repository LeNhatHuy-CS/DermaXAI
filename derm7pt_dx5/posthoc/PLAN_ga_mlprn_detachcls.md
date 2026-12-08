# Lượt train 3: lượt 2 + chặn gradient qua E_class trong ba loss thêm (ghi TRƯỚC khi train, 30/11/2026)

Chỉ train nếu hai phép chẩn đoán cho phép (`PLAN_correct_vs_confirm.md`, `PLAN_image_weight.md`).

## Thay đổi duy nhất so với lượt 2
`DETACH_CLASS_EXTRA = True`: trong ba loss thêm (posterior, can thiệp, đơn điệu), E_class dùng `e_class.detach()`. Giá
trị E_class trong hậu nghiệm không đổi; loss nền 3 : 1 : 1 (gồm 3·L_xy) vẫn train đầu lớp như ECBM; gradient của ba loss
thêm vẫn đi qua E_concept, bảng MLP E_global và backbone (qua E_concept).

Khác cải tiến #1 ngày 26/11: bản đó còn chặn gradient vào backbone qua nhánh concept, tức một thay đổi rộng hơn.

Lưu ý: embedding lớp (`class_embedding`) dùng chung cho E_class và E_global như mã gốc ECBM, nên vẫn nhận gradient qua
bảng MLP. Kiểm bằng `scratchpad/check_detachcls.py`: loss giống hệt khi tắt / bật cờ; gradient của `class_projection`,
`class_output` khi bật cờ bằng đúng gradient của 3·L_xy.

Giữ nguyên mọi thứ khác của lượt 2: bảng MLP chuẩn hoá hàng, không cổng, concept xáo trộn, B3-ISIC 512, SGD, 100 epoch,
batch 64, accumulate 8, chọn checkpoint theo Macro F1 val. Seed 42 / 123 / 2026, Kaggle T4, chỉ validation.

## Tiêu chí ĐẠT (giữ nguyên 6 điều kiện của lượt 2, trung bình 3 seed)

| # | Điều kiện | Ngưỡng |
|---|---|---|
| 1 | Macro F1 k = 0 | ≥ 0.7486 |
| 2 | AUC k = 0 | ≥ 0.9289 |
| 3 | Concept Macro F1 (posterior) | ≥ 0.4302 |
| 4 | gây hại 1–3 | ≤ 2.0 % |
| 5 | lợi ròng 1–3 | ≥ +1.0 điểm % |
| 6 | acc k = 7 − acc k = 0 | ≥ +0.01 |

So trực tiếp với lượt 2 (0.774 / 0.936 / 0.428 / 1.88 % / +0.05 / +0.016) và ECBM hậu kiểm chuẩn hoá hàng 1 : 1 : 1
(0.729 / 0.936 / 0.438 / 1.21 % / +0.79 / +0.038), cùng giao thức can thiệp. Báo thêm: chỉ nhánh ảnh, biên lớp thật trên ca
sai (chạy lại `correct_vs_confirm.py`).

- **ĐẠT:** mô hình đề xuất; chấm test chỉ khi user đồng ý riêng.
- **KHÔNG ĐẠT:** báo điều kiện hụt; không thử thêm biến thể khi chưa hỏi user.

---

## Kết quả (01/12/2026 00:50, ghi SAU khi chạy)

Kaggle: seed 42 + 123 trên `ehehee/dermaxai-nb-ga-detachcls-512-s42-123c`, seed 2026 trên
`huylenhathehe/dermaxai-nb-ga-detachcls-512-s2026` (T4). Hai lần đẩy đầu bị sai cấu hình (zsh không tách đối số; thư mục
push cũ), dừng ngay ở assert BACKBONE, không train và không chép kết quả. Cả 3 seed: `test_evaluated = false`,
`detach_class_in_added_losses = true`, bảng MLP, ISIC sha256 b4bc11a3. Chấm bằng `grade_run.py ga_ecbm_mlprn_detachcls_pert`.

| Trung bình 3 seed | Lượt 3 (từng seed 42 / 123 / 2026) | Lượt 2 | ECBM hậu kiểm rownorm 1:1:1 |
|---|---|---:|---:|
| Macro F1 k = 0 | **0.786** (0.805 / 0.751 / 0.802) | 0.774 | 0.729 |
| AUC k = 0 | 0.923 (0.930 / 0.911 / 0.927) | 0.936 | 0.936 |
| Concept Macro F1 | 0.416 (0.440 / 0.386 / 0.420) | 0.428 | 0.438 |
| giúp / gây hại / lợi ròng 1–3 | 1.95 / 1.99 / −0.05 % (+0.54 / +0.07 / −0.75) | 1.92 / 1.88 / +0.05 % | 1.99 / 1.21 / +0.79 % |
| acc k = 1–3 | 0.766 | 0.782 | 0.758 |
| acc k = 7 − acc k = 0 | +0.023 | +0.016 | +0.038 |
| gây hại k = 7 | 4.3 % | 3.9 % | 3.0 % |
| Chỉ nhánh ảnh: Macro F1 | 0.756 | 0.762 | — |
| Concept đọc thẳng từ E_concept | 0.384 (0.435 / 0.350 / 0.366) | 0.407 | — |

1. Macro F1 ≥ 0.7486: ĐẠT (0.786).
2. AUC ≥ 0.9289: **KHÔNG ĐẠT** (0.923).
3. Concept Macro F1 ≥ 0.4302: **KHÔNG ĐẠT** (0.416).
4. Gây hại 1–3 ≤ 2.0 %: ĐẠT sát (1.99 %).
5. Lợi ròng 1–3 ≥ +1.0 điểm: **KHÔNG ĐẠT** (−0.05).
6. acc k7 − k0 ≥ +0.01: ĐẠT (+0.023).

**=> KHÔNG ĐẠT (3/6).**

Đọc: chặn gradient qua E_class trong ba loss thêm không làm lợi ích can thiệp tăng (lợi ròng vẫn ≈ 0), mà làm AUC và
concept F1 giảm, và kết quả dao động mạnh giữa các seed (seed 123 thấp ở mọi chỉ số). Macro F1 trung bình cao hơn lượt 2
nhưng do hai seed, khoảng dao động lớn (0.751–0.805). Nhánh ảnh gần như không đổi (0.756 so với 0.762), nên giả thuyết
"loss thêm làm E_class phình lên" không được ủng hộ, khớp với phép so bằng chứng (`PLAN_evidence_compare.md`). Theo plan:
không thử thêm biến thể khi chưa hỏi user.
