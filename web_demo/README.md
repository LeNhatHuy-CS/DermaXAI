# Gói làm web demo: phân loại tổn thương da 5 lớp, sửa được khái niệm

Đọc `he_thong_web_dac_ta.md` trước khi bắt đầu làm web; file này chỉ hướng dẫn cài đặt và gọi mô hình.

Gói này dùng để dựng web demo cho khoá luận của Lê Nhật Huy ("hệ thống phân loại ung thư da có khả năng giải thích").
Gói có 4 mô hình đã train sẵn trên Derm7pt và một file Python (`infer.py`) để web gọi: đưa vào một ảnh soi da, nhận về
chẩn đoán 5 lớp, 7 nhóm khái niệm của thang 7 điểm, và kết quả mới khi bác sĩ sửa khái niệm.

**Gói không chứa ảnh Derm7pt.** Điều khoản của bộ dữ liệu không cho phân phối lại ảnh, nên bạn tự tải (mục 2).

## 1. Trong gói có gì

| File / thư mục | Nội dung |
|---|---|
| `he_thong_web_dac_ta.md` | **Đặc tả hệ thống web đầy đủ**: vai trò, phân quyền, luồng ca khám, use case, màn hình, CSDL, API, kiểm thử, kịch bản demo |
| `LINK_TAI_DERM7PT.txt` | Link tải bộ dữ liệu Derm7pt |
| `infer.py` | Code web gọi: lớp `DermDemo` với `analyze()`, `intervene()`, `explain()`, `sweep()`, `export_case()`, `import_case()`; hàm `load_validation_cases()` |
| `check_kit.py` | Kiểm tra gói nạp đúng mô hình (so với kết quả đã ghi lúc chấm) |
| `checkpoints/` | 4 mô hình (seed 42), bảng thay thế của CBM, `MANIFEST.json` (mã băm, chỉ số validation, cổng w(k)) |
| `dx5/` | Code mô hình, chép từ repo [DermaXAI](https://github.com/LeNhatHuy-CS/DermaXAI) commit `3dd4fd5` |
| `expected/val_seed42.json` | Đầu ra đã ghi của các mô hình trên vài ca validation, để `check_kit.py` so |
| `Derm7pt/` | Để trống, bạn đặt bộ dữ liệu vào đây |

Bốn mô hình đều dùng EfficientNet-B3 (tinh chỉnh trước trên ISIC 2019), ảnh 512 × 512, seed 42, checkpoint có Macro F1
validation cao nhất:

| Mô hình | Vai trò trên web | Macro F1 / ROC-AUC (validation, 203 ca) |
|---|---|---|
| GA-ECBM | Mô hình chính của khoá luận | 0.769 / 0.919 |
| Black-box | Mốc so sánh, không có khái niệm | 0.788 / 0.926 |
| ECBM | Mô hình gốc, để thấy việc sửa khái niệm có thể làm hỏng dự đoán | 0.769 / 0.901 |
| Joint CBM | Mô hình khái niệm cổ điển | 0.602 / 0.895 |

## 2. Tải Derm7pt

Tải bản `release_v0` từ trang chính thức <http://derm.cs.sfu.ca/> và giải nén vào `Derm7pt/` để có
`Derm7pt/release_v0/images/` và `Derm7pt/release_v0/meta/`. Không xin người khác gửi lại ảnh, vì điều khoản không cho
phân phối lại.

## 3. Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Lệnh trên chỉ cài phần mô hình. Để chạy cả web thì cài `dermaxai-web/backend/requirements.txt` (đã gồm phần này), xem
`dermaxai-web/README.md`.

Không cần GPU: chạy được trên CPU, có GPU NVIDIA (CUDA) hoặc Mac (MPS) thì nhanh hơn. Thiết bị được chọn tự động.

## 4. Kiểm tra gói

```bash
python check_kit.py                  # hoặc: python check_kit.py --data /duong/dan/toi/Derm7pt
```

Kết quả phải là `ĐẠT` cho cả 4 mô hình. Trên máy phát triển (Mac, MPS) sai lệch lớn nhất khoảng 1e-6. Nếu `KHÔNG ĐẠT`,
kiểm tra lại phiên bản thư viện và đã giải nén đúng `release_v0` chưa.

Chạy thử một ảnh:

```bash
python infer.py Derm7pt/release_v0/images/<thư mục>/<ảnh>.jpg
python infer.py <ảnh>.jpg --verify pigment_network=atypical blue_whitish_veil=present
```

## 5. Dùng trong code web

```python
from infer import DermDemo, load_validation_cases

demo = DermDemo()                          # nạp 1 lần khi khởi động web (vài giây)
case = demo.analyze("anh.jpg")             # hoặc một PIL.Image; khoảng 0.2–1 giây (xem mục 9)
case.results["ga_ecbm"]                    # kết quả khi chưa sửa

after = demo.intervene(case, {"pigment_network": "absent", "streaks": "irregular"})   # khoảng 0.01 giây
why = demo.explain(case, {"pigment_network": "absent", "streaks": "irregular"})
curve = demo.sweep(case, {"pigment_network": "absent", "streaks": "irregular"}, target="MEL")  # thử sửa lần lượt
saved = demo.export_case(case)             # dict JSON khoảng 33 KB, lưu vào CSDL
case = demo.import_case(saved)             # mở lại ca, không chạy lại backbone; kết quả giống hệt
cases = load_validation_cases("Derm7pt")   # 203 ca validation: đường dẫn ảnh, chẩn đoán, khái niệm thật
```

Giữ đối tượng `case` theo phiên người dùng: mỗi lần bác sĩ đổi một khái niệm chỉ cần gọi lại `intervene()` với toàn bộ
các nhóm đã xác minh, không chạy lại `analyze()`.

**Kết quả của mỗi mô hình** (`case.results[...]` hoặc `after[...]`, chuyển thẳng sang JSON được):

```json
{
  "model": "GA-ECBM",
  "probabilities": {"BCC": 0.009, "NEV": 0.110, "MEL": 0.869, "MISC": 0.006, "SK": 0.006},
  "prediction": "MEL",
  "prediction_vi": "U hắc tố",
  "concepts": {
    "pigment_network": {"prediction": "absent", "verified": true,
                        "scores": {"absent": 1.0, "atypical": 0.0, "typical": 0.0}},
    "...": "..."
  },
  "image_weight_w_k": 0.6246
}
```

- `concepts` là `null` với Black-box.
- GA-ECBM có thêm `image_weight_w_k`: trọng số nhánh ảnh sau khi xác minh k nhóm.
- ECBM có thêm `optimizer_steps`: số bước tối ưu.
- Điểm khái niệm của CBM là sigmoid từng trạng thái, tổng trong nhóm không bằng 1.

**Bảy nhóm khái niệm và các trạng thái** (tên dùng trong `verified`, lấy từ `dx5/schema.py`):

| Nhóm | Trạng thái |
|---|---|
| `pigment_network` | absent, atypical, typical |
| `streaks` | absent, irregular, regular |
| `pigmentation` | absent, diffuse irregular, diffuse regular, localized irregular, localized regular |
| `regression_structures` | absent, blue areas, combinations, white areas |
| `dots_and_globules` | absent, irregular, regular |
| `blue_whitish_veil` | absent, present |
| `vascular_structures` | absent, arborizing, comma, dotted, hairpin, linear irregular, within regression, wreath |

Năm lớp: BCC (ung thư biểu mô tế bào đáy), NEV (nốt ruồi), MEL (u hắc tố), MISC (nhóm khác), SK (dày sừng tiết bã).

**Giải thích của GA-ECBM** (`demo.explain(...)`): log-odds giữa lớp dự đoán và lớp đứng thứ hai được tách chính xác
thành phần ảnh, phần độ lệch nhãn và một phần cho mỗi nhóm khái niệm; các phần cộng lại đúng bằng log-odds. Phần dương
nghiêng về lớp dự đoán. Có thể truyền `target=` và `rival=` để so hai lớp bất kỳ.

```json
{"target": "MEL", "rival": "NEV", "log_odds": 2.07, "image_weight_w_k": 0.6246,
 "terms": [{"name": "image", "value": 1.23},
           {"name": "streaks", "verified": true, "state": "irregular", "value": 0.78},
           {"name": "dots_and_globules", "verified": false, "state": null, "value": 0.77}, "..."]}
```

## 6. Web nên có gì (gợi ý)

Web cần trả lời được hai câu: web làm gì, và bác sĩ can thiệp thế nào. Một luồng tối thiểu trả lời được cả hai:

1. **Chọn ảnh:** tải ảnh lên, hoặc chọn một ca validation mẫu (từ `load_validation_cases`, có sẵn đáp án khái niệm).
2. **Kết quả:** 5 lớp với xác suất của GA-ECBM; các mô hình khác để so sánh.
3. **Khái niệm:** 7 nhóm, mỗi nhóm hiện trạng thái mô hình đoán và điểm. Bác sĩ bấm xác nhận hoặc chọn trạng thái khác,
   web gọi `intervene()` và cập nhật ngay chẩn đoán lẫn các nhóm chưa sửa.
4. **Vì sao:** biểu đồ cột từ `explain()`: phần ảnh và từng nhóm khái niệm đẩy về lớp nào.
5. **So sánh khi sửa:** cùng một lần sửa, đặt kết quả GA-ECBM cạnh ECBM. Ví dụ ca validation u hắc tố đầu tiên: xác nhận
   ba khái niệm đúng thì GA-ECBM vẫn đoán MEL, còn ECBM đổi từ MEL sang BCC.

## 7. Ghi trên web cho đúng với kết quả

- Đây là bản demo nghiên cứu, **không dùng để chẩn đoán thật**.
- Theo chương Derm7pt của khoá luận (tập test, 5 seed, sửa 1–3 nhóm): khi sửa khái niệm, GA-ECBM biến 2.1% tổng số ca từ
  đúng thành sai, ECBM 34.5%, CBM 10.2%. Nhưng mức tăng độ chính xác của GA-ECBM chỉ +0.4 ± 0.6 điểm. Sửa càng nhiều
  nhóm thì tỉ lệ này càng tăng: 7.9% khi sửa cả 7 nhóm.
- Vì vậy nên viết: "sửa 1–3 khái niệm với GA-ECBM an toàn, hiếm khi làm hỏng một dự đoán đúng". **Không viết** "sửa khái
  niệm giúp chẩn đoán chính xác hơn", cũng **không viết** "2.1% số ca đang đúng" (mẫu số là mọi ca, không phải các ca đúng).
- Gói dùng một seed (42), nên kết quả trên từng ca có thể khác trung bình 5 seed trong khoá luận.

## 8. Dữ liệu và bản quyền

- Không đưa ảnh Derm7pt lên GitHub, lên web công khai hay gửi cho người khác. Chạy web trên máy (localhost) cho buổi
  bảo vệ thì dùng ca mẫu được. Nếu đưa web lên mạng, chỉ cho người dùng tải ảnh của chính họ, không kèm ảnh Derm7pt.
- Không đưa các file trong `checkpoints/` lên repo công khai; cần thì liên hệ tác giả.
- Nguồn dữ liệu: J. Kawahara, S. Daneshvar, G. Argenziano, G. Hamarneh, "Seven-Point Checklist and Skin Lesion
  Classification Using Multitask Multimodal Neural Nets", IEEE Journal of Biomedical and Health Informatics, 2019.
  Quyền với ảnh thuộc Dr. Giuseppe Argenziano.

## 9. Chi tiết kỹ thuật

- **Tiền xử lý** (đã có trong `infer.py`): resize cả ảnh về 512 × 512, không cắt; `ToTensor`; chuẩn hoá mean 0.5,
  std 2.0. **Không dùng chuẩn hoá ImageNet**: web vẫn chạy nhưng dự đoán sẽ sai lệch.
- Mỗi mô hình có backbone riêng đã train, nên `analyze()` chạy 4 backbone. Muốn nhanh hơn thì chỉ nạp mô hình cần:
  `DermDemo(models=("ga_ecbm", "ecbm"))`.
- **GA-ECBM:** hậu nghiệm chính xác dạng đóng; nhóm đã xác minh lấy trạng thái bác sĩ chọn, nhóm chưa xác minh được
  cộng trên mọi trạng thái, nhánh ảnh nhân w(k). Với checkpoint này, w(0..7) = 1.000, 0.858, 0.734, 0.625, 0.529,
  0.445, 0.372, 0.308.
- **ECBM:** suy luận bằng tối ưu gradient như mã gốc. Khi sửa, vòng hai chỉ dùng năng lượng khái niệm–nhãn
  (trọng số 0 : 0 : 3), tức là bỏ ảnh. Mã gốc tối ưu theo trung bình cả batch 64 ca, nên kết quả trên một ảnh lẻ có thể
  hơi khác số trong khoá luận.
- **Joint CBM:** nhóm đã xác minh được thay logit bằng phân vị 95 (trạng thái đúng) và 5 (trạng thái khác), theo mã của
  Koh và cộng sự (2020); phân vị lấy trên validation, lưu ở `checkpoints/cbm_replacement_seed42.json`.
- Thời gian đo trên máy phát triển: `analyze()` cả 4 mô hình khoảng 0.2 giây (GPU Mac) hoặc 1 giây (CPU) sau lần chạy
  đầu; `intervene()` khoảng 0.01 giây; `sweep()` 7 bước khoảng 0.1 giây.
