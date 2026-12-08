# Additive ECBM không cổng + Explainable Boosting Machine (Derm7pt dx5), ghi TRƯỚC khi chạy — 06/12/2026

User: "ok hãy tiến hành codde và train cho t đi, bỏ hẵn cái cổng ra r".
Sơ đồ: `KLTN/reports/fig_overview/tach/{1_train,2_inference,3_intervention}.png`.
Chỉ dùng validation; **không đụng test**.

## Bản nền
Additive gốc (notebook `derm7pt_dx5_ga_ecbm.ipynb`; B3-ISIC 512, 100 epoch, checkpoint theo Macro F1 val), **không phải vòng 7**. Lý do: vòng 7 không đạt trên CUB/CelebA (`~/Desktop/GA-ECBM/PLAN_r7_cub_celeba.md`).

## Thay đổi A — bỏ cổng (train lại)
- Cờ `NO_GATE`: w(k) = 1 ở mọi k, cả khi train lẫn khi suy luận.
- Loss giữ nguyên, kể cả việc tắt nhánh ảnh ở một nửa số ca của L_int. Đây là định nghĩa `ga_unit_gate` của bản tái lập xmed.
- Dãy số ngẫu nhiên không đổi vì cổng không rút số ngẫu nhiên.
- 9 seed: 42, 123, 2026, 7, 99, 2027, 11, 31, 2028. Mỗi kernel T4×2 chạy 2 seed.
- **So với Additive gốc**, cùng 9 seed, chấm can thiệp w = 1 (`intervention_w1`; seed 42/123/2026 lấy w = 1 từ `ga_ecbm_soup000_*` như `grade_base9.py`). Lấy trung bình 9 seed. **ĐẠT** khi đủ cả 6 điều:
  1. Accuracy ≥ gốc − 0.01;
  2. Macro F1 ≥ gốc − 0.01;
  3. ROC-AUC ≥ gốc − 0.005;
  4. concept accuracy ≥ gốc − 0.005;
  5. int AUC (w = 1, hình thang theo k/7) ≥ gốc − 0.005;
  6. gây hại khi sửa 1–3 nhóm ≤ gốc + 1.0 điểm %.

  ĐẠT thì bản chính là Additive **không cổng**. KHÔNG ĐẠT thì báo thẳng điều nào hỏng; cổng giữ lại khi train.

## Thay đổi B — bảng cộng bằng Explainable Boosting Machine (hậu kiểm, không train lại mạng)
- Trên mô hình không cổng của từng seed: dùng `interpret-core` 0.7.8, `ExplainableBoostingClassifier(interactions=0, feature_types=nominal, random_state=seed)`.
- Học trên (7 tiêu chí thật, chẩn đoán) của tập train, `sample_weight` = nghịch đảo tần suất lớp (như sampler khi train mạng).
- Lấy f_g(y, s) và b_y = intercept. Kiểm tra: bảng dựng lại đúng logit của EBM trên tập train.
- Thay θ, b bằng f, b_y. Giữ E_class, E_g từ năng lượng val đã lưu, cùng công thức posterior chính xác và cùng code chấm. Có kiểm khớp: bảng θ của chính mô hình phải chấm lại ra đúng số trong `validation.json`.
- **So với θ của cùng mô hình**, trung bình 9 seed. **ĐẠT** khi đủ cả 4 điều:
  1. Macro F1 ≥ θ − 0.01;
  2. concept accuracy ≥ θ − 0.005;
  3. int AUC (w = 1) ≥ θ − 0.005;
  4. gây hại 1–3 ≤ θ + 1.0 điểm %.

  Báo kèm Spearman giữa θ và f (mỗi bảng trừ trung bình theo trạng thái).
- ĐẠT thì bảng EBM dùng được thay θ (giải thích glassbox cho demo). KHÔNG ĐẠT thì giữ θ; EBM chỉ là tham chiếu.

## Không làm
- Không chọn thêm siêu tham số trên val.
- Không chạy vòng sửa nếu không đạt.
- Không chấm test (phải hỏi riêng).

## Sửa trước khi có kết quả (06/12 ~22:30): 5 seed thay vì 9
User: "t nghĩ chỉ cần tối đa 5 seed thoi". Chưa seed nào chạy xong, chưa ai thấy số.
- Seed: **42, 123, 2026, 7, 99**.
- So với Additive gốc trên cùng 5 seed. Tiêu chí và ngưỡng của A và B giữ nguyên, lấy trung bình 5 seed.
- Kernel: `ehehee/dermaxai-nb-ga-nogate-512-s42-123` và `huylenhathehe/dermaxai-nb-ga-nogate-512-s2026-7-99-huylenhathehe`. Kernel 7 seed đã xoá.

## Kết quả 07/12 (val, 5 seed 42/123/2026/7/99)
Các phép kiểm trong kernel đều qua: w(k)=1 và cổng không có gradient, khớp checkpoint mốc, dựng lại EBM lệch ~4e-7, khớp θ.

### A. Không cổng so với Additive gốc → **ĐẠT**
| | Acc | F1 | AUC | concept acc | concept F1 | gây hại k1–3 | int AUC (w=1) |
|---|---|---|---|---|---|---|---|
| Additive gốc | 0.7675 | 0.7630 | 0.9307 | 0.6943 | 0.4298 | 1.83% | 0.7728 |
| Không cổng | 0.7685 | 0.7603 | 0.9311 | 0.6943 | 0.4335 | 1.61% | 0.7806 |
| Chênh | +0.0010 | −0.0026 | +0.0005 | +0.0000 | +0.0036 | −0.22 điểm | +0.0079 |
Cả 6 điều kiện đều qua.

### B. Bảng EBM thay θ → **KHÔNG ĐẠT**
| | F1 | concept acc | int AUC | gây hại k1–3 |
|---|---|---|---|---|
| θ của mô hình | 0.7603 | 0.6943 | 0.7806 | 1.61% |
| Bảng EBM | 0.7498 | 0.6947 | 0.7759 | 1.43% |
| Chênh (ngưỡng) | −0.0106 (≥ −0.01) ✗ | +0.0004 ✓ | −0.0048 (≥ −0.005) ✓ | −0.18 điểm ✓ |
F1 giảm ở 3/5 seed (seed 99 −0.032). Spearman(θ, f) = 0.765–0.816, trung bình 0.80.
→ Giữ θ để dự đoán. Bảng EBM chỉ dùng làm tham chiếu giải thích: nó học độc lập trên concept thật của tập train mà xếp hạng gần giống θ.
