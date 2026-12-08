# Điều kiện hoá nhánh ảnh theo concept đã xác minh (Additive ECBM, Derm7pt dx5)

Ghi TRƯỚC khi chạy, 03/12/2026. Chỉ validation (203 ca), không đụng test. Chạy trên Kaggle (notebook private
`notebooks/derm7pt_dx5_additive_conditioning.ipynb`), không chạy trên Mac.

Nguồn: báo cáo `KLTN/reports/Cải thiện cổng can thiệp ECBM.md`, hạng 1. Bản cho CUB/CelebA đã ghi ở
`~/Desktop/GA-ECBM/posthoc_celeba/PLAN.md` (bước tiếp 13), notebook đã sẵn sàng nhưng chưa chạy. Theo user (03/12):
"train trên derm7pt đi cho nhanh", nên Derm7pt chạy trước.

## Câu hỏi
Mọi cổng đã thử chỉ chỉnh *độ lớn* nhánh ảnh. Nếu bỏ đúng phần ý kiến của ảnh dựa trên niềm tin concept đã bị bác sĩ
bác bỏ (đổi *nội dung*), khả năng sửa concept có tốt hơn Additive ECBM w = 1 không?

## Mô hình
- Checkpoint GA-ECBM B3-ISIC 512 (`_bestf1`, 3 seed: 42, 123, 2026), θ và b_y đã train. Additive ECBM w = 1, γ = 1,
  không cổng (quy ước Derm7pt từ 03/12).
- p̂_g = softmax(−E_g): phân phối trạng thái nhóm g theo riêng nhánh ảnh. z₀(y) = −E_class(y), trừ trung bình theo lớp.
- **Trên tập train** (413 ca, năng lượng xuất trên Kaggle, tiền xử lý như val: resize 512×512, không tăng cường):
  ridge z₀ ≈ a + p̂ᵀA, với p̂ ghép đủ 28 trạng thái. λ chọn bằng 5 fold trong train (lưới 10^−4 … 10^2 nhân
  trace(XᵀX)/28, MSE trung bình). Không dùng val để ước lượng A.
- Khi xác minh tập S: shift_S(y) = Σ_{g∈S} Σ_s A[(g, s), y]·(1[s = c*_g] − p̂_g(s)).
- Posterior: −E_class(y) + β·shift_S(y) + b_y + phần concept như Additive ECBM. β = 0 là mốc. S rỗng thì phần dịch bằng
  0, nên **k = 0 giữ nguyên theo cấu trúc**: accuracy, Macro F1, AUC, concept accuracy chưa can thiệp không đổi.

## Chọn β
- β ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2}.
- 5 fold val, numpy `default_rng(0).permutation` + `array_split` (như các bước trước).
- Trên 4 fold: lấy β có int AUC cao nhất; hoà (1e−9) thì β nhỏ hơn. Áp lên fold còn lại, gộp 5 fold.
- int AUC: trung bình accuracy theo k = 0..7 (mọi tập con cùng k), hình thang theo k/7.

## Kiểm khớp (phải qua trước khi đọc kết quả)
1. sha256 của checkpoint tải lên trùng `checkpoint_sha256` trong file năng lượng val đã lưu.
2. Năng lượng val tính lại trên Kaggle so với file đã lưu: nhãn và concept trùng hoàn toàn; argmax −E_class trùng
   ≥ 99 %; tương quan E_class > 0.999. Không qua thì dừng.
3. Mốc β = 0: accuracy theo k trùng đường `ga_ecbm/gate_off` đã lưu (sai lệch ≤ 1e−4).

## Tiêu chí: ĐẠT khi qua đủ 3 bước (TB 3 seed)
1. **Kiểm tín hiệu** (không khớp gì trên val). Xét mọi cặp (ca, nhóm) mà argmax p̂_g ≠ c*_g. Với β = 1:
   Δ = log softmax(z₀ + shift_g)[y_thật] − log softmax(z₀)[y_thật]. Tỷ lệ Δ > 0 phải > 0.5, với cận dưới KTC 95 % bootstrap
   theo ca (2000 lần, seed 0) > 0.5, ở cả 3 seed.
2. **Trần trong mẫu**: chọn β trên toàn val (lạc quan), Δ int AUC so với mốc TB ≥ +0.005.
3. **Ngoài fold** (tiêu chí chính):
   a. Δ int AUC ≥ +0.005 TB, và > 0 ở 3/3 seed;
   b. gây hại (đúng → sai) TB k = 1–3 không cao hơn mốc quá 0.5 điểm %.

Bước 1 hoặc 2 trượt thì KHÔNG ĐẠT; số ngoài fold vẫn in nhưng chỉ để tham khảo. In kèm giúp, gây hại, lợi ròng ở k = 1–3
(chỉ số của khoá luận) và R² ngoài fold của ridge trên train.

## Cách đọc
- **ĐẠT:** chạy tiếp bản CUB/CelebA (notebook đã sẵn) trước khi đưa vào phương pháp bài báo. Với khoá luận, đây là một
  thay đổi riêng, chỉ dùng sau khi CUB/CelebA xác nhận.
- **KHÔNG ĐẠT:** báo thẳng. Báo cáo nghiên cứu đã dự đoán Derm7pt ≈ 0 (concept liên hệ yếu với nhãn, 203 ca). Vì vậy kết
  quả này **không đủ để bác** hướng điều kiện hoá trên CUB/CelebA; có chạy bản đó hay không do user quyết định.

## Ghi chú trước
- 203 ca chỉ có vài ca lật mỗi tập con, kết quả dễ nhiễu (bài học từ cổng điều tiết cập nhật, `PLAN_update_gate.md`).
- A khớp trên 413 ca train, nơi E_class đã quá khớp. Trên train, p̂ có thể gần như trùng concept thật, khiến A ước lượng
  kém. R² được in để thấy điều này.

## Kết quả (03/12/2026, ghi SAU khi chạy)
Kaggle CPU, kernel private `ehehee/derm7pt-dx5-additive-conditioning` v2 (v1 lỗi ngay ở bước tìm ảnh vì gắn nhầm dataset,
chưa tính gì). Kết quả ở `results/val_conditioning.json`. Thời gian 22 phút.

Kiểm khớp đều qua:
- sha256 checkpoint trùng;
- năng lượng val tính lại: argmax trùng 100 %, |Δ| ≤ 1.1e−4;
- đường accuracy theo k của mốc lệch ≤ 2.2e−16.

| seed | Tín hiệu (KTC 95 %) | R² ridge (train, ngoài fold) | int AUC mốc | β = 0.25 | β = 1 | Lợi ròng k1–3 ở β = 0.25 | β chọn OOF |
|---|---|---:|---:|---:|---:|---:|---|
| 42 | 0.239 [0.203, 0.277] | 0.945 | 0.7766 | 0.5951 | 0.4315 | −12.2 điểm % | 0 ở 5/5 fold |
| 123 | 0.242 [0.203, 0.283] | 0.915 | 0.7864 | 0.6062 | 0.4569 | −13.3 điểm % | 0 ở 5/5 fold |
| 2026 | 0.231 [0.191, 0.271] | 0.940 | 0.7749 | 0.5454 | 0.4208 | −15.9 điểm % | 0 ở 5/5 fold |

- Tiêu chí 1 ✗: phần dịch làm *giảm* log p của nhãn thật ở khoảng 76 % số cặp, KTC nằm hẳn dưới 0.5.
- Tiêu chí 2 ✗: trần trong mẫu +0.0000, vì β = 0 thắng ở cả 3 seed.
- Tiêu chí 3a ✗: OOF chọn β = 0 ở mọi fold, Δ = 0.
- Tiêu chí 3b ✓: không đổi.
- k = 0 giữ nguyên với mọi β (đã kiểm).

⇒ **KHÔNG ĐẠT.** Không chỉ không có ích: phần dịch đi ngược hướng một cách có hệ thống.

Ghi sau khi xem số (giải thích khả dĩ, chưa kiểm riêng):
- **R² rất cao trên train (0.92–0.95).** Trên train, điểm ảnh gần như là hàm tuyến tính của niềm tin concept. Hồi quy chỉ
  nắm mối liên quan cắt ngang giữa các ảnh (cùng một đặc trưng "trông giống lớp y" đẩy cả concept lẫn nhãn). Nó không nắm
  được "ảnh sẽ nói gì nếu biết concept thật". β > 0 vì vậy biến nhánh ảnh thành một bộ đoán concept → nhãn, mà trên
  Derm7pt bộ này yếu (0.55–0.60).
- **Lỗi concept của nhánh ảnh nghiêng theo lớp đúng.** Khi đoán sai concept, nhánh ảnh thường đoán trạng thái điển hình
  của lớp mà nó đang đoán đúng. Sửa về giá trị thật kéo điểm ảnh rời khỏi lớp đúng. Đây là trường hợp "ca không điển
  hình" mà báo cáo đã cảnh báo.
- Với Derm7pt: dừng hướng điều kiện hoá. Giữ Additive w = 1, không cổng.
- Với CUB/CelebA: theo cách đọc ghi trước, kết quả này không đủ để bác. Tuy vậy, lỗi ngược hướng có hệ thống là dấu hiệu
  xấu cho cơ chế, và trên CUB w đã gần 0 nên dư địa rất hẹp. Chạy hay không do user quyết định.
