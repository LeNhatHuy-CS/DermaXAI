# Lượt train 2: GA-ECBM dùng bảng MLP của ECBM (chuẩn hoá hàng), không cổng (ghi TRƯỚC khi train, 30/11/2026)

## Vì sao
Hậu kiểm 30/11 (`PLAN.md`) cho thấy chính checkpoint ECBM, chỉ đổi sang posterior chính xác với E_global chuẩn hoá hàng
(1 : 1 : 1), thì can thiệp tốt hơn GA-ECBM: gây hại 1–3 1.21 % so với 2.18 %, acc k7 − k0 +0.038 so với −0.016. Tắt
cổng w(k) của GA lúc chấm cũng làm gây hại khi sửa nhiều nhóm giảm (k = 7: 8.4 % → 2.3 %). Nhưng ECBM không train cho
cách suy luận này nên Macro F1 k = 0 giảm (0.729). Lượt này train đầu cuối đúng mô hình mà cách suy luận đó giả định.

## Thay đổi (so với GA-ECBM concept xáo trộn, lượt 1)
`GLOBAL_TABLE = "mlp_rownorm"`:
- Bảng concept → nhãn là **MLP E_global của ECBM** (cùng kiến trúc, cùng khởi tạo), dùng ở dạng chuẩn hoá hàng
  T(c, y) = log softmax_y(−E_global(c, ·)) = log p(y | c), thay cho bảng cộng tính θ.
- Posterior **chính xác** trên đủ 8 640 tổ hợp concept: log p(y, c | x) = −w·E_class(x, y) − Σ_g E_g(x, c_g) + T(c, y).
- **Không cổng:** w ≡ 1 khi chấm và khi train (loss can thiệp vẫn tắt nhánh ảnh ở một nửa số ca như GA).
- Giữ nguyên: loss nền 3 : 1 : 1 của ECBM (L_cy của ECBM không đổi vì log_softmax bất biến với dịch hàng), ba loss thêm
  của GA trên **concept xáo trộn** (theo kết quả lượt 1), SGD, 100 epoch, batch 64, accumulate 8, B3-ISIC 512, chọn
  checkpoint theo Macro F1 val.

Đây là hai thay đổi kiến trúc đi cùng nhau (bảng và cổng), vì posterior chính xác của MLP không có dạng cộng tính để
gắn cổng như GA. Ảnh hưởng riêng của việc bỏ cổng đã có số hậu kiểm (`gate_off`).

Nhóm kết quả: `ga_ecbm_mlprn_pert_efficientnet_b3_isic_512_bestf1_paper`, seed 42 / 123 / 2026. Kaggle T4, **chỉ
validation**. Không chấm test nếu chưa hỏi riêng.

## Mốc (val, trung bình 3 seed)

| | Macro F1 | AUC | Concept F1 | giúp / gây hại / lợi ròng 1–3 | acc k7 − k0 |
|---|---:|---:|---:|---|---:|
| ECBM chính thức | 0.7586 | 0.9105 | 0.4160 | 5.16 / 32.77 / −27.61 % | −0.240 |
| ECBM, hậu kiểm rownorm 1:1:1 (không train) | 0.7285 | 0.9355 | 0.4382 | 1.99 / 1.21 / +0.79 % | +0.038 |
| GA-ECBM concept xáo trộn (lượt 1) | 0.7561 | 0.9339 | 0.4402 | 2.81 / 2.22 / +0.59 % | +0.003 |

## Tiêu chí ĐẠT (đủ cả 6, trung bình 3 seed)

| # | Điều kiện | Ngưỡng |
|---|---|---|
| 1 | Macro F1 k = 0 | ≥ 0.7486 (ECBM chính thức − 0.01) |
| 2 | AUC k = 0 | ≥ 0.9289 (GA lượt 1 − 0.005) |
| 3 | Concept Macro F1 (posterior) | ≥ 0.4302 (GA lượt 1 − 0.01) |
| 4 | gây hại 1–3 | ≤ 2.0 % |
| 5 | lợi ròng 1–3 | ≥ +1.0 điểm % |
| 6 | acc k = 7 − acc k = 0 | ≥ +0.01 |

- **ĐẠT:** đây là cải tiến so với GA-ECBM (cùng loại concept), dùng làm mô hình đề xuất. Chấm test chỉ khi user đồng ý
  riêng.
- **KHÔNG ĐẠT:** báo điều kiện hụt. Nếu ba điều kiện can thiệp (4–6) đạt mà chỉ hụt Macro F1, ghi là "train đầu cuối không kéo lại Macro F1".
  Không thử thêm biến thể khi chưa hỏi user.

Báo thêm, không phải tiêu chí: so với hậu kiểm rownorm 1:1:1 (train có thêm được gì so với chỉ đổi suy luận), chỉ
nhánh ảnh / chỉ nhánh concept, concept đọc thẳng từ E_concept, F1 từng lớp (BCC chỉ 7 ca), đường can thiệp k = 0…7.

---

## Kết quả (30/11/2026 21:11, ghi SAU khi chạy)

Kaggle: seed 42 + 123 trên `khnhdngtrnquc/dermaxai-nb-ga-mlprn-pert-512-s42-123`, seed 2026 trên
`huylenhathehe/dermaxai-nb-ga-mlprn-pert-b3isic-512-bestf1-s2026` (T4). Val, `test_evaluated = false`.
Chấm bằng `python derm7pt_dx5/posthoc/grade_run.py ga_ecbm_mlprn_pert`.

| Chỉ số (TB 3 seed) | Lượt 2 | GA concept xáo trộn (lượt 1) | ECBM chính thức | ECBM hậu kiểm rownorm 1:1:1 |
|---|---:|---:|---:|---:|
| Macro F1 k = 0 | **0.7742** (0.764 / 0.784 / 0.775) | 0.7561 | 0.7586 | 0.7285 |
| AUC k = 0 | 0.9359 | 0.9339 | 0.9105 | 0.9355 |
| Accuracy k = 0 | 0.7816 | 0.7685 | 0.7619 | 0.7504 |
| Concept Macro F1 | 0.4277 | 0.4402 | 0.4160 | 0.4382 |
| giúp / gây hại / lợi ròng 1–3 | 1.92 / 1.88 / +0.05 % | 2.81 / 2.22 / +0.59 % | 5.16 / 32.77 / −27.61 % | 1.99 / 1.21 / +0.79 % |
| acc k = 7 − acc k = 0 | +0.016 | +0.003 | −0.240 | +0.038 |
| gây hại k = 7 | 3.9 % | 7.6 % | 31.9 % | 3.0 % |
| Chỉ nhánh ảnh: Macro F1 | 0.7617 | 0.7295 | — | — |

1. Macro F1 ≥ 0.7486: ĐẠT (0.7742).
2. AUC ≥ 0.9289: ĐẠT (0.9359).
3. Concept Macro F1 ≥ 0.4302: **KHÔNG ĐẠT** (0.4277, hụt 0.0025).
4. Gây hại 1–3 ≤ 2.0 %: ĐẠT (1.88 %).
5. Lợi ròng 1–3 ≥ +1.0 điểm: **KHÔNG ĐẠT** (+0.05; từng seed +0.15 / −0.11 / +0.10).
6. acc k7 − k0 ≥ +0.01: ĐẠT (+0.016).

**=> KHÔNG ĐẠT (4/6).**

Đọc: train đầu cuối kéo Macro F1 lên cao nhất trong các mô hình đã chạy (val, có chọn checkpoint theo F1), và giữ
được gây hại thấp khi sửa nhiều nhóm (k = 7: 3.9 % so với 7.6 % của GA có cổng). Nhưng mô hình trở nên bảo thủ: sửa
1–3 nhóm gần như không đổi chẩn đoán (giúp ≈ gây hại ≈ 1.9 %), nên lợi ròng ≈ 0. Nhánh ảnh mạnh lên (Macro F1 chỉ
ảnh 0.762). So với chỉ đổi suy luận trên ECBM đã train sẵn: chẩn đoán tốt hơn nhiều (+0.046 Macro F1) nhưng lợi ích
can thiệp kém hơn (+0.05 so với +0.79). Theo plan: không thử thêm biến thể khi chưa hỏi user.
