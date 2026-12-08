# Chấm hậu kiểm ECBM / GA-ECBM trên checkpoint có sẵn (ghi TRƯỚC khi chạy, 30/11/2026)

**Phạm vi**
- Cấu hình chính B3-ISIC 512; checkpoint `best.pth` của ECBM và GA-ECBM, seed 42 / 123 / 2026 (nhóm `_bestf1_paper`).
- Không train, chỉ chấm lại trên **validation 203 ca**. Tập test không được đọc: `dx5.data` chỉ nạp train và valid.
- Đặc trưng backbone trích một lần trên Mac (MPS) và lưu ở `derm7pt_dx5/runs/posthoc_cache/` (gitignore, vì suy ra từ
  ảnh Derm7pt). Mọi biến thể chấm trên CPU từ đặc trưng này.

## Biến thể

**ECBM**
| Tên | Vòng 1 (k = 0) | Can thiệp |
|---|---|---|
| `official` | suy luận gradient 1 : 1 : 0.01 | vòng 2 với 0 : 0 : 3 (mã gốc). Chạy lại để kiểm khớp |
| `keep_image` | như `official` | vòng 2 với 1 : 1 : 3: giữ nhánh ảnh, như `keep_image` của bản tái lập CUB / CelebA |
| `exact_raw_111` | posterior chính xác trên đủ 8 640 tổ hợp concept, dùng thẳng −E_global (chưa chuẩn hoá), 1 : 1 : 1 | cố định nhóm đã sửa về trạng thái thật, cộng biên phần còn lại |
| `rownorm_111` | posterior chính xác, E_global chuẩn hoá theo hàng log p(y \| c) = −E_global(c, y) − logsumexp_y′(−E_global(c, y′)), 1 : 1 : 1 | như trên |
| `rownorm_113` | như trên, 1 : 1 : 3 | như trên |

Posterior chính xác: log p(y, c \| x) = −a·E_class(x, y) − b·Σ_g E_concept(x, c_g) + l·T(c, y) + const. Trong đó T là
−E_global hoặc log p_MLP(y \| c). Cộng biên theo c ra p(y \| x, c_S); cộng biên theo y và các nhóm khác ra p(c_g \| x, c_S).
Cách đọc concept: argmax p(c_g \| x).

**GA-ECBM**
| Tên | Ý nghĩa |
|---|---|
| `posterior` | như bản đã báo (cổng w(k) đã học). Chạy lại để kiểm khớp |
| `gate_off` | w(k) = 1 với mọi k (chỉ đổi lúc chấm) |

`exact_raw_111` chỉ để minh hoạ ảnh hưởng của hằng số dịch hàng A(c), vốn lệch 37.9–69.2 logit ở 3 checkpoint ECBM.
Biến thể này không tham gia tiêu chí.

## Kiểm khớp (phải qua trước khi đọc kết quả)

`official` của ECBM và `posterior` của GA, chạy lại trên đặc trưng trích trên Mac, so với `validation.json` (Kaggle,
CUDA) của từng seed:
- Ở k = 0: tỉ lệ dự đoán trùng ≥ 0.995, |Δ Macro F1| ≤ 0.005, |Δ AUC| ≤ 0.005.
- |Δ accuracy sửa 1–3 nhóm| ≤ 0.01.

Không qua thì dừng, báo lại, không đọc các biến thể khác.

## Mốc (val, trung bình 3 seed, lấy từ validation.json trước khi chạy)

| | Macro F1 k=0 | AUC k=0 | Concept Macro F1 | acc k=0 | giúp / gây hại / lợi ròng 1–3 | acc k=7 |
|---|---:|---:|---:|---:|---|---:|
| ECBM official | 0.7586 | 0.9105 | 0.4160 | 0.7619 | 5.16 / 32.77 / −27.61 % | 0.5222 |
| GA-ECBM | 0.7682 | 0.9347 | 0.4322 | 0.7734 | 2.41 / 2.18 / +0.23 % | 0.7570 |

## Tiêu chí ĐẠT cho Hướng A (chuẩn hoá hàng, sau này train đầu cuối)

**Cách chọn biến thể:** trong `rownorm_111` và `rownorm_113`, chọn biến thể có lợi ròng 1–3 cao hơn. Đây là chọn trên
val, và sẽ ghi rõ là như vậy. Báo cả hai biến thể.

ĐẠT khi biến thể được chọn thoả **đủ 6 điều kiện** (trung bình 3 seed):

| # | Điều kiện | Ngưỡng |
|---|---|---|
| A1 | Macro F1 k = 0 | ≥ 0.7486 (ECBM official − 0.01) |
| A2 | AUC k = 0 | ≥ 0.9105 (ECBM official) |
| A3 | gây hại 1–3 | ≤ 2.0 % |
| A4 | lợi ròng 1–3 (giúp − gây hại) | ≥ +1.0 điểm % (GA: +0.23) |
| A5 | acc k = 7 − acc k = 0 | ≥ +0.01 (GA: −0.016) |
| A6 | Concept Macro F1 (k = 0) | ≥ 0.4060 (ECBM official − 0.01) |

**Diễn giải sau khi có kết quả:**
- **ĐẠT** → đề xuất Hướng A: mô hình ECBM chuẩn hoá hàng, train đầu cuối. Chỉ train khi user mở lại GPU.
- **KHÔNG ĐẠT** → báo điều kiện hụt. Hướng B (GA v2) hoặc dừng: hỏi user.

**Diễn giải `keep_image`** (mô tả, không phải tiêu chí ĐẠT của mô hình mới):
- Nếu gây hại 1–3 ≤ gây hại GA + 1.0 điểm **và** lợi ròng 1–3 ≥ lợi ròng GA, thì lợi thế can thiệp của GA so với ECBM
  chủ yếu do giao thức 0 : 0 : 3 của mã gốc.
- Ngược lại, lợi thế của GA vẫn đứng khi so với mốc giữ ảnh.

**`gate_off`:** mô tả mức đóng góp của lịch w(k) cố định. Không có tiêu chí.

Chỉ số và cách tính giúp / gây hại theo `dx5/metrics.py` (mẫu số là toàn bộ 203 ca). Báo thêm gây hại trên số ca vốn đúng.

---

## Kết quả (30/11/2026, ghi SAU khi chạy)

Kiểm khớp: QUA ở cả 3 seed (ECBM `official` và GA `posterior` trùng 100 % dự đoán với `validation.json`).
Số đầy đủ: `results/val_posthoc_summary.json` (`python derm7pt_dx5/posthoc/summarize.py`).

| Biến thể (TB 3 seed) | Macro F1 | AUC | Concept F1 | giúp / gây hại / lợi ròng 1–3 | acc k7 − k0 |
|---|---:|---:|---:|---|---:|
| ECBM official | 0.7586 | 0.9105 | 0.4160 | 5.16 / 32.77 / −27.61 % | −0.240 |
| ECBM keep_image | 0.7586 | 0.9105 | 0.4160 | 4.51 / 8.45 / −3.94 % | −0.005 |
| ECBM exact_raw_111 (minh hoạ) | 0.5545 | 0.9168 | 0.2558 | 10.03 / 1.68 / +8.35 % | +0.181 |
| ECBM rownorm_111 | 0.7285 | 0.9355 | 0.4382 | 1.99 / 1.21 / +0.79 % | +0.038 |
| ECBM rownorm_113 | 0.6974 | 0.9333 | 0.4355 | 4.01 / 3.00 / +1.01 % | +0.023 |
| GA posterior | 0.7682 | 0.9347 | 0.4322 | 2.41 / 2.18 / +0.23 % | −0.016 |
| GA gate_off | 0.7682 | 0.9347 | 0.4322 | 1.77 / 1.64 / +0.13 % | +0.010 |

**Hướng A: KHÔNG ĐẠT.** Biến thể chọn theo lợi ròng là `rownorm_113`: hụt A1 (F1 0.697) và A3 (gây hại 3.00 %).
`rownorm_111` hụt A1 (F1 0.729) và A4 (lợi ròng +0.79).

**keep_image:** lợi thế của GA vẫn đứng (gây hại 8.45 % > 2.18 % + 1; lợi ròng −3.94 < +0.23).

**Ghi chú:** `rownorm_111` không train lại mà ngang hoặc hơn GA ở AUC, concept F1, gây hại, acc k7. Chỉ thua ở Macro F1
k = 0 (−0.040). `gate_off` của GA: gây hại k = 7 8.4 % → 2.3 %.
