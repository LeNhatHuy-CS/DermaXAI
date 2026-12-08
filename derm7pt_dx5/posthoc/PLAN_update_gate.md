# Cổng điều tiết mức cập nhật sau khi sửa concept (Additive ECBM, Derm7pt dx5)

Ghi TRƯỚC khi chạy, 03/12/2026. Chỉ validation (203 ca), không đụng test. Chạy trên Kaggle CPU (notebook private
`notebooks/derm7pt_dx5_additive_update_gate.ipynb`), không chạy trên Mac.

## Câu hỏi
Additive ECBM bỏ cổng w(k) đã cho tỷ lệ đúng → sai thấp (val k = 1: 1.2 %, k = 3: 1.9 %). Một cổng theo từng ca, điều tiết
*mức cập nhật* dự đoán sau khi sửa concept, có giảm thêm được đúng → sai mà không mất sai → đúng không? Và phần "theo từng
ca" có hơn một mức cập nhật cố định không?

## Mô hình
- Năng lượng val đã trích từ checkpoint GA-ECBM B3-ISIC 512 (3 seed: 42, 123, 2026; file `ga_ecbm_energies_seed*.pt`).
- Additive ECBM, w = 1, γ = 1, không cổng. z_S = log p(y | x, c_S) (log-softmax), z₀ = z khi chưa sửa.
- Kiểm khớp: accuracy theo k của mốc A phải trùng đường `ga_ecbm/gate_off` đã lưu (sai lệch ≤ 1e-4).
- Δ = z_S − z₀; ŷ₀ = argmax z₀.
  - m₀ = z₀[ŷ₀] − max_{y≠ŷ₀} z₀[y]: biên trước khi sửa.
  - e = max_{y≠ŷ₀} (Δ_y − Δ_{ŷ₀}): bằng chứng mới nghiêng về lớp cạnh tranh mạnh nhất.
- z_cuối = z₀ + α · Δ. Ở k = 0, Δ = 0 nên dự đoán không đổi.

## Ba mốc
- **A. Cập nhật đầy đủ:** α = 1.
- **B. α cố định:** α ∈ {0, 0.05, …, 1}.
- **C. α theo ca:** α = σ(a + b·m₀ + c·e), với a ∈ {−4, −2, −1, 0, 1, 2, 4, 8} và b, c ∈ {−2, −1, −0.5, 0, 0.5, 1, 2}
  (392 điểm). Khi b = c = 0, C trở về α cố định.

## Chọn
- 5 fold val, numpy `default_rng(0).permutation`, `array_split` (giống các bước trước).
- Trên 4 fold: lấy điểm có accuracy trung bình k = 1–3 cao nhất. Điểm này bằng accuracy k₀ + lợi ròng, vì k₀ không đổi.
- Hoà thì ưu tiên:
  - B: α lớn hơn.
  - C: |b| + |c| nhỏ hơn, rồi a lớn hơn.
- Áp lên fold còn lại, gộp 5 fold.

Chỉ số k = 1–3 (trung bình mọi tập con cùng k, rồi trung bình theo k, tính trên toàn bộ ca):
- giúp = sai ở k₀ → đúng;
- gây hại = đúng ở k₀ → sai;
- lợi ròng = giúp − gây hại.

## Tiêu chí: ĐẠT khi đủ cả 3, trung bình 3 seed, OOF
1. Gây hại(C) ≤ gây hại(A) − 0.5 điểm %.
2. Giúp(C) ≥ giúp(A) − 0.2 điểm %.
3. Lợi ròng(C) − lợi ròng(B) ≥ +0.3 điểm % trung bình, và > 0 ở ít nhất 2/3 seed.

## Cách đọc
- **ĐẠT:** báo, đề xuất kiểm tiếp trên CUB/CelebA (đợt Vast 3) trước khi đưa vào phương pháp.
- **Đạt 1–2 nhưng hụt 3:** phần thích ứng theo ca không có ích. Nếu B hơn A về lợi ròng thì α cố định là ứng viên đơn
  giản hơn. Đây vẫn là thay đổi riêng, phải ghi tiêu chí trước nếu muốn dùng.
- **Hụt 1 hoặc 2:** dừng hướng này.
- Ghi chú trước: dư địa nhỏ, vì gây hại của A đã thấp và 203 ca chỉ có vài ca lật mỗi tập con. Kết quả dễ nhiễu.

## Kết quả (03/12/2026, ghi SAU khi chạy)
Kaggle CPU, kernel private `ehehee/derm7pt-dx5-additive-update-gate` v2. Dataset private
`ehehee/derm7pt-dx5-additive-val-energies` chỉ chứa năng lượng val, không có ảnh. Kết quả ở `results/val_update_gate.json`.
Kiểm khớp mốc A với đường đã lưu: sai lệch ≤ 2.2e-16.

| TB 3 seed, OOF, k = 1–3 (điểm %) | Giúp | Gây hại | Lợi ròng | int AUC |
|---|---:|---:|---:|---:|
| A. Cập nhật đầy đủ | 1.77 | 1.64 | +0.13 | 0.7793 |
| B. α cố định | 0.49 | 1.08 | −0.59 | 0.7679 |
| C. α theo ca | 0.54 | 1.13 | −0.59 | 0.7692 |

- Tiêu chí 1: ✓ (1.13 ≤ 1.14).
- Tiêu chí 2: ✗ (giúp 0.54 so với ngưỡng 1.57).
- Tiêu chí 3: ✗ (C − B = −0.01 / 0.00 / +0.01).

⇒ **KHÔNG ĐẠT. Dừng hướng này.**

Ghi sau khi xem số:
- Tham số chọn giữa các fold rất không ổn định (B: α từ 0 đến 1), nên OOF của B và C đều kém A.
- Ngay cả A cũng chỉ có lợi ròng +0.13 điểm % ở k = 1–3. Đây là trần dữ liệu của Derm7pt dx5.
