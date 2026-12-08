# Cổng đọc concept theo nhóm (Additive ECBM, Derm7pt dx5)

Ghi TRƯỚC khi chạy, 03/12/2026. Chỉ validation (203 ca), không đụng test. Chạy trên Kaggle CPU (notebook private
`notebooks/derm7pt_dx5_additive_concept_gate.ipynb`), không chạy trên Mac.

## Bối cảnh
User (03/12) muốn một cổng khác hẳn các cổng trước, và "k cần sự tương tác bên ngoài": cổng phải tự chạy trong mô hình,
không cần bác sĩ sửa concept. Trục duy nhất Additive ECBM còn thua ECBM là concept accuracy:

| val, TB 3 seed | Concept acc | Concept Macro F1 |
|---|---:|---:|
| ECBM | 0.7094 | 0.4160 |
| Additive, đọc qua posterior (hiện dùng) | 0.6981 | 0.4322 |
| Additive, đọc trực tiếp argmin E_g | 0.6976 | 0.3837 |

Hai cách đọc ngang nhau khi tính trung bình, nhưng khác nhau nhiều theo từng nhóm. Ví dụ pigment_network: trực tiếp 0.627,
posterior 0.578. blue_whitish_veil: trực tiếp 0.783, posterior 0.865. Chọn đúng cách cho từng nhóm (trong mẫu, lạc quan)
cho khoảng 0.712 / 0.439.

## Mô hình
Checkpoint GA-ECBM B3-ISIC 512 (`_bestf1`, seed 42 / 123 / 2026), Additive w = 1, γ = 1, năng lượng val đã lưu.
- **Đọc qua posterior:** p_post,g(s) = Σ_y p(y | x)·softmax_s(−E_g(s) + θ_g(y, s)). Đây là cách đang dùng: concept bị kéo
  về trạng thái điển hình của lớp mà mô hình đoán.
- **Đọc trực tiếp:** p_dir,g = softmax(−E_g). Đây là niềm tin riêng của nhánh ảnh.
- **Cổng đọc concept:** p_g = λ_g·p_post,g + (1 − λ_g)·p_dir,g, với λ_g ∈ {0, 0.1, …, 1} cho từng nhóm (7 cổng). Concept
  dự đoán = argmax p_g. λ_g = 1 trả về cách đọc hiện tại.
- Không đổi p(y | x), nên **chẩn đoán (accuracy, Macro F1, AUC) giữ nguyên** theo cấu trúc. Can thiệp cũng không đổi.

## Chọn λ_g
- 5 fold val, numpy `default_rng(0).permutation` + `array_split` (như các bước trước).
- Trên 4 fold, mỗi nhóm lấy λ_g có NLL của trạng thái thật thấp nhất. Hoà (1e−9) thì lấy λ lớn hơn, gần cách đọc hiện tại.
  Áp lên fold còn lại, gộp 5 fold.
- Dùng NLL, là quy tắc chấm điểm đúng đắn và ít nhiễu hơn accuracy trên 160 ca. Bản chọn theo accuracy được in kèm, không
  phải tiêu chí.

## Kiểm khớp
Accuracy và F1 concept của hai cách đọc (λ = 1 và λ = 0) tính lại phải trùng `validation.json` đã lưu, sai lệch ≤ 0.005
mỗi seed. Năng lượng đã lưu tính trên Mac, còn validation.json tính trên Kaggle GPU, nên có thể lệch vài ca.

## Tiêu chí: ĐẠT khi đủ cả 3 (OOF, TB 3 seed)
1. Concept accuracy ≥ Additive posterior + 0.5 điểm %, **và** ≥ ECBM (0.7094).
2. Concept Macro F1 (mọi trạng thái) ≥ Additive posterior − 0.5 điểm %.
3. Concept accuracy tăng so với Additive posterior ở ít nhất 2/3 seed.

In kèm: exact match (đúng cả 7 nhóm), từng nhóm, λ chọn theo fold, KTC 95 % bootstrap theo ca của mức tăng accuracy.

## Cách đọc
- **ĐẠT:** cổng đọc concept trở thành cách đọc concept của Additive ECBM trong khoá luận, vì Additive khi đó hơn ECBM ở cả
  chẩn đoán lẫn concept. Áp thử cho CUB/CelebA để bài báo dùng chung. Chấm test phải hỏi riêng.
- **KHÔNG ĐẠT:** báo thẳng. Trình bày Additive hơn ECBM về concept F1, kém về concept accuracy.

## Ghi chú trước
- 7 tham số chọn trên khoảng 160 ca mỗi fold. Các nhóm có chênh lệch lớn (pigment_network, dots_and_globules,
  blue_whitish_veil) dễ chọn ổn định; các nhóm chênh ít thì λ có thể nhảy giữa các fold.
- Cổng này không làm mô hình nhìn concept tốt hơn. Nó chỉ chọn cách kết hợp hai nguồn thông tin đã có cho từng nhóm.

## Kết quả (03/12/2026, ghi SAU khi chạy)
Kaggle CPU, kernel private `ehehee/derm7pt-dx5-additive-concept-gate` v1, chạy một lần, không lỗi. Kết quả ở
`results/val_concept_gate.json`. Kiểm khớp qua: hai cách đọc tính lại trùng `validation.json` ở cả 3 seed, lệch 0.0000.

| seed | posterior acc / F1 | cổng OOF acc / F1 | Δ acc (KTC 95 %) | exact match |
|---|---|---|---|---|
| 42 | 0.6904 / 0.4267 | 0.7030 / 0.4306 | +0.0127 [+0.0028, +0.0218] | 0.103 → 0.099 |
| 123 | 0.6995 / 0.4347 | 0.7094 / 0.4395 | +0.0099 [−0.0007, +0.0197] | 0.128 → 0.123 |
| 2026 | 0.7044 / 0.4352 | 0.7058 / 0.4265 | +0.0014 [−0.0077, +0.0113] | 0.113 → 0.113 |
| **TB** | **0.6981 / 0.4322** | **0.7061 / 0.4322** | **+0.0080** | 0.115 → 0.112 |

ECBM (mốc): 0.7094 / 0.4160.

| Tiêu chí | Kết quả |
|---|---|
| 1. Acc ≥ posterior + 0.5 điểm % | ✓ (+0.8) |
| 1. Acc ≥ ECBM | ✗ (0.7061 < 0.7094, thiếu 0.33 điểm %) |
| 2. F1 không giảm quá 0.5 điểm % | ✓ (giữ nguyên) |
| 3. Acc tăng ≥ 2/3 seed | ✓ (3/3) |

⇒ **KHÔNG ĐẠT** (trượt vế "≥ ECBM" của tiêu chí 1).

- Phần tăng đến từ 3 nhóm:
  - pigment_network: 0.578 → 0.608;
  - dots_and_globules: 0.575 → 0.594;
  - regression_structures: 0.739 → 0.749.
- blue_whitish_veil giữ cách đọc posterior (λ = 1 ở hầu hết fold).
- λ của pigment_network (0.2–0.4) và dots_and_globules (0.1–0.4) ổn định giữa fold và seed. pigmentation và
  regression_structures nhảy nhiều.
- Trần trong mẫu (chọn theo NLL trên toàn val) chỉ 0.7072, cũng dưới ECBM: trộn hai cách đọc này không đủ thông tin để vượt
  ECBM một cách chắc chắn.
- Bản chọn λ theo accuracy (in kèm, KHÔNG phải tiêu chí) cho 0.7103 / 0.4369. Không dùng, vì chọn quy tắc sau khi xem
  kết quả.
- Chẩn đoán và can thiệp không đổi theo cấu trúc.

Ghi sau khi xem số: các cách đọc hậu kiểm trên năng lượng hiện có gần như đã khai thác hết. Muốn concept accuracy vượt ECBM rõ
thì nhánh concept phải nhìn tốt hơn, tức là phải đổi cách train (ví dụ train thẳng cách đọc concept đang dùng để báo cáo).
