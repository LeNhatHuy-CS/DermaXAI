# Đặc tả hệ thống web hỗ trợ chẩn đoán tổn thương da có giải thích

|               |                                                                                                    |
| ------------- | -------------------------------------------------------------------------------------------------- |
| Dự án       | Khoá luận: hệ thống phân loại ung thư da có khả năng giải thích, dựa trên ECBM      |
| Tài liệu    | Đặc tả yêu cầu và thiết kế cho web demo (bản 1, 19/12/2026)                               |
| Đọc kèm    | `README.md` (cài đặt, cách gọi mô hình), `infer.py` (code AI), `LINK_TAI_DERM7PT.txt` |
| Người đọc | Người làm web, người hướng dẫn, hội đồng (chương "Hệ thống" của khoá luận)       |

Tài liệu này mô tả **phải làm gì**, **ai được làm gì**, **màn hình nào hiện gì**, **API và cơ sở dữ liệu ra sao**, và
**cách chứng minh hệ thống chạy đúng**. Chỗ nào ghi "**phải**" là bắt buộc; "**nên**" là khuyến nghị; "**tuỳ chọn**" làm
khi còn thời gian. Mỗi yêu cầu có mã (UC-, S-, API-, TC-) để tra chéo.

---

## Mục lục

1. Giới thiệu và phạm vi
2. Thuật ngữ
3. Tổng quan hệ thống
4. Mô hình AI: những gì web cần biết
5. Vai trò và phân quyền
6. Vòng đời một ca khám
7. Use case chi tiết
8. Màn hình
9. Cơ sở dữ liệu
10. API
11. Tích hợp AI trong backend
12. Yêu cầu phi chức năng
13. Dữ liệu demo
14. Kiểm thử và tiêu chí nghiệm thu
15. Kế hoạch làm
16. Kịch bản demo khi bảo vệ
17. Phụ lục: số liệu, câu chữ, các điểm cần chốt

---

## 1. Giới thiệu và phạm vi

### 1.1 Bối cảnh

Khoá luận đề xuất **GA-ECBM**, một mô hình phân loại ảnh soi da (dermoscopy) thành 5 lớp, đồng thời dự đoán 7 nhóm
khái niệm của thang 7 điểm (pigment network, streaks, ...). Bác sĩ có thể **xác nhận hoặc sửa** từng khái niệm, và mô
hình **cập nhật chẩn đoán ngay**. So với mô hình gốc ECBM, việc sửa khái niệm ở GA-ECBM an toàn hơn nhiều: trên tập
test, khi sửa 1–3 khái niệm, GA-ECBM chỉ đổi 2.1% tổng số ca từ đúng thành sai, ECBM đổi 34.5%.

Hệ thống phải trả lời được hai câu:

1. Web có chức năng gì, hỗ trợ bác sĩ thế nào?
2. Bác sĩ can thiệp thế nào, mô hình làm gì sau đó?

### 1.2 Mục tiêu

Xây một **hệ thống web hoàn chỉnh có phân quyền** (bệnh nhân, bác sĩ, quản trị), trong đó:

- bệnh nhân gửi yêu cầu khám và nhận kết luận của bác sĩ;
- bác sĩ dùng AI để đọc ảnh soi da, kiểm tra và sửa khái niệm, xem giải thích, rồi tự ra kết luận;
- có chế độ so sánh GA-ECBM với 3 mô hình khác (ECBM, CBM, Black-box) trên từng ca và trên số liệu tổng hợp;
- mọi thao tác quan trọng được ghi nhật ký.

### 1.3 Trong phạm vi

- Đăng ký, đăng nhập, phân quyền 3 vai trò, duyệt tài khoản bác sĩ.
- Quy trình ca khám từ yêu cầu đến kết luận đã ký.
- Tải ảnh, chạy AI, sửa khái niệm, giải thích, so sánh mô hình, thử sửa lần lượt.
- Thông báo trong hệ thống, thống kê, nhật ký.
- Ca mẫu lấy từ tập validation của Derm7pt để demo.

### 1.4 Ngoài phạm vi

- Không phải thiết bị y tế, **không dùng để chẩn đoán thật**.
- Không dùng dữ liệu bệnh nhân thật: mọi bệnh nhân trong hệ thống là người giả.
- Không chạy AI trên ảnh chụp bằng điện thoại (mô hình chỉ được train trên ảnh soi da).
- Không thanh toán, không đặt lịch theo giờ, không gọi video, không kết nối hệ thống bệnh viện.
- Không huấn luyện lại mô hình trên web.

### 1.5 Nguyên tắc thiết kế (phải giữ trong mọi quyết định)

| Mã  | Nguyên tắc                                 | Hệ quả cụ thể                                                                                                                                        |
| ---- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| NT-1 | AI hỗ trợ bác sĩ, không thay bác sĩ   | Bệnh nhân **không** thấy xác suất hay chẩn đoán của AI; chỉ thấy kết luận bác sĩ đã ký                                          |
| NT-2 | Bác sĩ là người quyết định           | Kết luận cuối có thể khác AI; hệ thống ghi lại cả hai                                                                                          |
| NT-3 | Mọi lần sửa khái niệm đều được ghi | Bảng `concept_reviews`; dùng cho thống kê độ đồng ý bác sĩ–AI                                                                              |
| NT-4 | Trung thực với số liệu                   | Trang so sánh ghi rõ Black-box chẩn đoán tốt nhất khi chưa sửa khái niệm; không viết "sửa khái niệm giúp chẩn đoán chính xác hơn" |
| NT-5 | Tôn trọng bản quyền dữ liệu            | Ảnh Derm7pt chỉ dùng trên máy chạy demo (localhost), không đưa lên web công khai hay GitHub                                                   |
| NT-6 | AI chỉ chạy trên ảnh soi da              | Ảnh loại "lâm sàng/điện thoại" chỉ để bác sĩ tham khảo                                                                                      |

---

## 2. Thuật ngữ

| Thuật ngữ                | Nghĩa trong hệ thống                                                                                                            |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Ca khám (case)            | Một lần bệnh nhân yêu cầu khám một tổn thương; có ảnh, kết quả AI, kết luận                                       |
| Ảnh soi da (dermoscopy)   | Ảnh chụp qua máy soi da ở phòng khám; **chỉ loại ảnh này được đưa vào AI**                                   |
| Ảnh lâm sàng (clinical) | Ảnh chụp thường (ví dụ điện thoại); chỉ để tham khảo                                                                  |
| Lớp chẩn đoán          | Một trong 5 lớp: BCC, NEV, MEL, MISC, SK                                                                                         |
| Nhóm khái niệm          | Một trong 7 tiêu chí của thang 7 điểm, mỗi nhóm có 2–8 trạng thái                                                      |
| Xác minh (verify)         | Bác sĩ chốt trạng thái của một nhóm: giữ đúng như AI đoán (*xác nhận*) hoặc chọn trạng thái khác (*sửa*) |
| Can thiệp (intervention)  | Đưa các nhóm đã xác minh vào mô hình để tính lại chẩn đoán                                                        |
| k                          | Số nhóm đã xác minh (0–7)                                                                                                    |
| w(k)                       | Trọng số nhánh ảnh của GA-ECBM khi đã xác minh k nhóm; giảm dần từ 1.0 (k = 0) xuống 0.308 (k = 7)                    |
| Phân rã (explanation)    | Tách chính xác điểm của GA-ECBM thành phần ảnh, độ lệch nhãn và phần của từng nhóm khái niệm                   |
| Gây hại (harm)           | Một lần sửa khái niệm làm một dự đoán đang đúng trở thành sai                                                       |
| Ca mẫu (demo case)        | Ca tạo từ ảnh validation của Derm7pt, có sẵn đáp án (chẩn đoán và khái niệm thật)                                  |
| GA-ECBM                    | Mô hình chính của khoá luận                                                                                                  |
| ECBM                       | Mô hình gốc (Xu và cộng sự, 2024); khi sửa khái niệm, vòng hai bỏ thông tin ảnh                                       |
| Joint CBM                  | Mô hình nút thắt khái niệm cổ điển (Koh và cộng sự, 2020)                                                              |
| Black-box                  | Mạng phân loại thường, không có khái niệm                                                                                 |

Năm lớp (tên tiếng Việt theo chương Derm7pt của khoá luận):

| Mã  | Tên hiển thị                   |
| ---- | --------------------------------- |
| BCC  | Ung thư biểu mô tế bào đáy |
| NEV  | Nốt ruồi                        |
| MEL  | U hắc tố                        |
| MISC | Nhóm khác                       |
| SK   | Dày sừng tiết bã              |

Bảy nhóm khái niệm (mã và trạng thái lấy đúng từ `dx5/schema.py`; **phải** dùng đúng chuỗi này khi gọi API):

| Mã nhóm                 | Tên hiển thị đề xuất theo khoá luận | Trạng thái                                                                            |
| ------------------------- | ------------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| `pigment_network`       | Pigment network (mạng sắc tố)                             | absent, atypical, typical                                                               |
| `streaks`               | Streaks (vệt)                                               | absent, irregular, regular                                                              |
| `pigmentation`          | Pigmentation (sắc tố)                                      | absent, diffuse irregular, diffuse regular, localized irregular, localized regular      |
| `regression_structures` | Regression structures (cấu trúc thoái triển)             | absent, blue areas, combinations, white areas                                           |
| `dots_and_globules`     | Dots and globules (chấm và cầu)                           | absent, irregular, regular                                                              |
| `blue_whitish_veil`     | Blue-whitish veil (màng trắng xanh)                        | absent, present                                                                         |
| `vascular_structures`   | Vascular structures (cấu trúc mạch máu)                  | absent, arborizing, comma, dotted, hairpin, linear irregular, within regression, wreath |

Giao diện **nên** hiện tên tiếng Anh (thuật ngữ chuẩn của thang 7 điểm) kèm tên tiếng Việt trong ngoặc hoặc tooltip.
Tên trạng thái giữ tiếng Anh.

---

## 3. Tổng quan hệ thống

### 3.1 Sơ đồ khối

```text
 ┌─────────────────────────┐        HTTPS/JSON         ┌──────────────────────────────────────────┐
 │  Trình duyệt            │ ────────────────────────► │  Backend API (FastAPI, Python)           │
 │  (React + TypeScript)   │ ◄──────────────────────── │  - xác thực JWT, phân quyền              │
 │  - Bệnh nhân            │                            │  - nghiệp vụ ca khám, kết luận           │
 │  - Bác sĩ               │                            │  - mô-đun AI: infer.DermDemo (nạp 1 lần) │
 │  - Quản trị             │                            └───────┬──────────────┬───────────────────┘
 └─────────────────────────┘                                    │              │
                                                    ┌───────────▼───┐   ┌──────▼─────────────────┐
                                                    │ PostgreSQL    │   │ Thư mục lưu ảnh        │
                                                    │ (SQLite khi   │   │ storage/images/...     │
                                                    │  chạy demo)   │   │ (không public)         │
                                                    └───────────────┘   └────────────────────────┘
```

### 3.2 Công nghệ đề xuất

| Thành phần | Đề xuất                                                                                                | Lý do                                                      | Phương án thay thế                                |
| ------------ | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ----------------------------------------------------- |
| Backend      | Python 3.10+ với FastAPI, SQLAlchemy 2, Alembic, Pydantic                                                | Gọi thẳng `infer.py` (PyTorch) trong cùng tiến trình | Django + Django REST Framework                        |
| CSDL         | PostgreSQL; SQLite khi chạy demo trên một máy                                                         | Có kiểu JSON, ràng buộc khoá ngoại                    | MySQL                                                 |
| Xác thực   | JWT (access token 60 phút), mật khẩu băm bằng bcrypt hoặc argon2                                    | Đơn giản, không cần máy chủ phiên                   | Session cookie                                        |
| Frontend     | React + TypeScript + Vite; thư viện giao diện Ant Design hoặc MUI; biểu đồ Recharts hoặc Chart.js | Nhiều thành phần bảng, form, biểu đồ có sẵn        | Next.js; hoặc Django template nếu không quen React |
| Lưu ảnh    | Thư mục trên máy chủ, đọc qua API có kiểm quyền                                                 | Không cần dịch vụ ngoài                                | MinIO / S3                                            |
| Đóng gói  | Docker Compose (backend, frontend, db)                                                                    | Chạy lại được trên máy khác                         | Chạy tay theo README                                 |

### 3.3 Cấu trúc thư mục dự án đề xuất

```text
dermaxai-web/
├── backend/
│   ├── app/
│   │   ├── main.py              # tạo FastAPI, nạp DermDemo khi khởi động
│   │   ├── config.py            # đọc biến môi trường
│   │   ├── db.py, models/       # SQLAlchemy
│   │   ├── schemas/             # Pydantic (request / response)
│   │   ├── api/                 # auth.py, cases.py, ai.py, reports.py, admin.py, stats.py, demo.py, notifications.py
│   │   ├── services/            # ai_service.py (bọc infer.py), case_service.py, audit.py
│   │   └── security.py          # JWT, băm mật khẩu, kiểm quyền
│   ├── ai_kit/                  # chép nguyên web_demo_kit (infer.py, dx5/, checkpoints/)
│   ├── migrations/              # Alembic
│   ├── scripts/seed_demo.py     # tạo tài khoản và ca mẫu
│   └── tests/
├── frontend/
│   └── src/ (pages/, components/, api/, hooks/, i18n/vi.ts)
├── storage/images/              # không commit
├── docker-compose.yml
└── README.md
```

`ai_kit/checkpoints/`, `storage/` và mọi ảnh Derm7pt **phải** nằm trong `.gitignore`.

---

## 4. Mô hình AI: những gì web cần biết

### 4.1 Bốn mô hình

Cả bốn dùng EfficientNet-B3 (tinh chỉnh trước trên ISIC 2019), ảnh 512 × 512, seed 42. Số liệu validation là của đúng
các checkpoint trong gói; số liệu test là trung bình 5 seed trong khoá luận (xem Phụ lục A).

| Mã          | Tên      | Có khái niệm | Sửa khái niệm được                   | Vai trò trên web                   |
| ------------ | --------- | --------------- | ------------------------------------------ | ------------------------------------ |
| `ga_ecbm`  | GA-ECBM   | có             | có, tính chính xác dạng đóng        | Mô hình chính ở màn hình khám |
| `ecbm`     | ECBM      | có             | có, tối ưu gradient, vòng hai bỏ ảnh | So sánh (chế độ nghiên cứu)    |
| `cbm`      | Joint CBM | có             | có, thay logit bằng phân vị            | So sánh                             |
| `blackbox` | Black-box | không          | không                                     | So sánh                             |

### 4.2 Gọi mô hình (`infer.py`)

```python
from infer import DermDemo, load_validation_cases

demo = DermDemo()                                  # nạp 4 mô hình, khoảng 1–1.5 giây; làm 1 lần khi khởi động
case = demo.analyze("anh_soi_da.jpg")              # Case: case.results = kết quả chưa sửa của 4 mô hình
saved = demo.export_case(case)                     # dict JSON khoảng 33 KB, lưu vào ai_results.case_cache
case = demo.import_case(saved)                     # mở lại ca, không chạy lại backbone (khoảng 20 ms)
after = demo.intervene(case, {"streaks": "irregular", "pigment_network": "absent"})
why = demo.explain(case, {"streaks": "irregular"}, target=None, rival=None)
curve = demo.sweep(case, {"streaks": "irregular", "pigment_network": "absent"}, order=None, target="MEL")
cases = load_validation_cases("Derm7pt")           # 203 ca validation (đường dẫn ảnh, chẩn đoán, khái niệm thật)
```

| Hàm                                          | Vào                                                                        | Ra                         | Ghi chú                                              |
| --------------------------------------------- | --------------------------------------------------------------------------- | -------------------------- | ----------------------------------------------------- |
| `DermDemo(models=..., device="auto")`       | danh sách mô hình cần nạp; thiết bị                                  | đối tượng dùng chung  | `auto` chọn CUDA → MPS → CPU                     |
| `analyze(image)`                            | đường dẫn hoặc `PIL.Image`                                           | `Case`                   | chạy 4 backbone; thêm `analyze_ms` vào kết quả |
| `intervene(case, verified)`                 | `{mã nhóm: trạng thái}`                                               | `{mô hình: kết quả}` | `{}` = chưa sửa; thêm `elapsed_ms`             |
| `explain(case, verified, target, rival)`    | như trên; 2 lớp cần so (mặc định: lớp dự đoán và lớp thứ hai) | phân rã log-odds         | chỉ GA-ECBM; tổng các phần = log-odds (tự kiểm) |
| `sweep(case, states, order, target)`        | trạng thái cần xác minh; thứ tự; lớp theo dõi                       | từng bước k = 0..n      | cho biểu đồ "thử sửa lần lượt"                |
| `export_case(case)` / `import_case(data)` |                                                                             | dict JSON / `Case`       | kết quả sau khi mở lại giống hệt (đã kiểm)   |
| `load_validation_cases(root)`               | thư mục Derm7pt                                                           | danh sách 203 ca          | chỉ validation, **không** dùng tập test     |

Lỗi: tên nhóm hoặc trạng thái sai → `ValueError` với thông báo tiếng Việt; backend **phải** đổi thành HTTP 422.

### 4.3 Định dạng kết quả một mô hình

```json
{
  "model": "GA-ECBM",
  "probabilities": {"BCC": 0.009, "NEV": 0.110, "MEL": 0.869, "MISC": 0.006, "SK": 0.006},
  "prediction": "MEL",
  "prediction_vi": "U hắc tố",
  "concepts": {
    "pigment_network": {"prediction": "absent", "verified": true,
                        "scores": {"absent": 1.0, "atypical": 0.0, "typical": 0.0}},
    "streaks": {"prediction": "irregular", "verified": false,
                "scores": {"absent": 0.31, "irregular": 0.52, "regular": 0.17}}
  },
  "image_weight_w_k": 0.6246,
  "elapsed_ms": 0.45,
  "analyze_ms": 48.1
}
```

Ví dụ minh hoạ định dạng (rút gọn còn 2 nhóm); điểm của `streaks` là số minh hoạ.

- `concepts` là `null` với Black-box.
- `image_weight_w_k` chỉ có ở GA-ECBM; `optimizer_steps` chỉ có ở ECBM.
- Với CBM, `scores` là điểm sigmoid từng trạng thái, **không** phải xác suất (tổng trong nhóm khác 1). Giao diện phải
  ghi "điểm", không ghi "%".
- `analyze_ms` chỉ có trong kết quả của `analyze()`.

### 4.4 Phân rã của GA-ECBM (`explain`)

```json
{"target": "MEL", "rival": "NEV", "log_odds": 2.07, "image_weight_w_k": 0.6246,
 "terms": [
   {"name": "image", "value": 1.23},
   {"name": "streaks", "verified": true, "state": "irregular", "value": 0.78},
   {"name": "dots_and_globules", "verified": false, "state": null, "value": 0.77},
   {"name": "vascular_structures", "verified": false, "state": null, "value": -0.55},
   {"name": "label_bias", "value": 0.16}
 ]}
```

- `value > 0`: đẩy về `target`; `value < 0`: kéo về `rival`. Các `value` cộng lại đúng bằng `log_odds`.
- `log_odds = log p(target) − log p(rival)`; ví dụ 2.07 nghĩa là `p(target)` gấp khoảng e^2.07 ≈ 7.9 lần `p(rival)`.
- `image`: phần đến từ ảnh, đã nhân w(k); `label_bias`: độ lệch sẵn có của mô hình giữa hai lớp.
- Nhóm chưa xác minh (`verified: false`) vẫn có phần đóng góp: mô hình tự cộng trên mọi trạng thái có thể có của nhóm đó.

### 4.5 Mỗi mô hình làm gì khi bác sĩ sửa khái niệm

| Mô hình | Cách tính lại                                                                                                                           | Hệ quả cần biết                                                                                                       |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| GA-ECBM   | Nhóm đã xác minh lấy trạng thái bác sĩ chọn; nhóm chưa xác minh được cộng trên mọi trạng thái; nhánh ảnh nhân w(k) | Chính xác, tức thì; các nhóm chưa xác minh cũng được cập nhật theo                                          |
| ECBM      | Gán logit các nhóm đã xác minh, tối ưu lại với trọng số 0 : 0 : 3, tức là bỏ ảnh                                           | Có thể đổi chẩn đoán dù bác sĩ chỉ xác nhận khái niệm vốn đã đúng; nhóm chưa xác minh giữ nguyên |
| Joint CBM | Thay logit nhóm đã xác minh bằng phân vị 95 (trạng thái đúng) / 5 (còn lại), chạy lại đầu phân loại                     | Nhóm chưa xác minh giữ nguyên                                                                                        |
| Black-box | Không có khái niệm                                                                                                                     | Không đổi                                                                                                              |

ECBM của mã gốc tối ưu theo trung bình cả batch 64 ảnh; khi chạy một ảnh lẻ trên web, kết quả có thể hơi khác số liệu
trong khoá luận. Trang so sánh **phải** có một dòng ghi chú điều này.

### 4.6 Giới hạn của mô hình (phải hiện trên trang "Giới thiệu mô hình")

- Chỉ được train trên ảnh soi da của Derm7pt (413 ca train), 5 lớp; ảnh khác loại có thể cho kết quả sai.
- Không có lớp "không phải tổn thương da"; ảnh bất kỳ vẫn được xếp vào một trong 5 lớp.
- Lớp hiếm (BCC, SK) có ít ca, độ tin cậy thấp hơn.
- Sửa 1–3 nhóm khái niệm với GA-ECBM chỉ tăng độ chính xác rất ít (+0.4 ± 0.6 điểm, tập test). Sửa càng nhiều nhóm thì tỉ
  lệ ca đổi từ đúng thành sai càng tăng: 1.3% khi sửa 1 nhóm, 7.9% khi sửa cả 7 nhóm.

---

## 5. Vai trò và phân quyền

### 5.1 Vai trò

| Vai trò                  | Mô tả                                     | Cách có tài khoản                                                                                    |
| ------------------------- | ------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Bệnh nhân (`patient`) | Người có tổn thương da cần khám     | Tự đăng ký, dùng ngay                                                                               |
| Bác sĩ (`doctor`)     | Bác sĩ da liễu đọc ảnh và kết luận | Tự đăng ký kèm số chứng chỉ hành nghề, **chờ quản trị duyệt**; hoặc quản trị tạo |
| Quản trị (`admin`)    | Người vận hành hệ thống               | Tạo bằng script khi cài đặt                                                                         |

Trạng thái tài khoản: `pending` (chờ duyệt, chỉ bác sĩ), `active`, `locked`, `rejected`. Chỉ `active` mới đăng nhập được.

### 5.2 Ma trận quyền

| Chức năng                                       |               Bệnh nhân               |                Bác sĩ                |      Quản trị      |
| ------------------------------------------------- | :--------------------------------------: | :------------------------------------: | :-------------------: |
| Tạo yêu cầu khám                              |             ✓ (của mình)             |                                        |                      |
| Tải ảnh lâm sàng                              | ✓ (ca của mình, khi chưa kết luận) |                   ✓                   |                      |
| Tải ảnh soi da (chạy AI)                       |                                          |          ✓ (ca được giao)          |                      |
| Xem danh sách ca                                 |             ✓ (của mình)             |   ✓ (được giao + ca chờ nhận)   |     ✓ (tất cả)     |
| Nhận ca chờ                                     |                                          |                   ✓                   |                      |
| Giao ca cho bác sĩ                              |                                          |                                        |          ✓          |
| Xem kết quả AI                                  |                    ✗                    |                   ✓                   |     ✓ (chỉ xem)     |
| Sửa khái niệm                                  |                                          | ✓ (ca được giao, chưa kết luận) |                      |
| Xem giải thích, so sánh, thử sửa lần lượt |                                          |                   ✓                   |          ✓          |
| Viết và ký kết luận                          |                                          |          ✓ (ca được giao)          |                      |
| Xem kết luận                                    |          ✓ (chỉ khi đã ký)          |                   ✓                   |          ✓          |
| Huỷ yêu cầu                                    |        ✓ (khi còn `pending`)        |                                        |          ✓          |
| Duyệt / khoá tài khoản                        |                                          |                                        |          ✓          |
| Thống kê độ đồng ý                         |                                          |            ✓ (của mình)            | ✓ (toàn hệ thống) |
| Trang tổng hợp so sánh mô hình               |                                          |                   ✓                   |          ✓          |
| Nhật ký hệ thống                              |                                          |                                        |          ✓          |
| Tạo ca mẫu từ Derm7pt                          |                                          |                   ✓                   |          ✓          |

### 5.3 Quy tắc truy cập dữ liệu (backend phải kiểm, không chỉ ẩn trên giao diện)

- R-1: Bệnh nhân chỉ đọc được ca có `patient_id` = mình.
- R-2: Bệnh nhân **không bao giờ** nhận được trường của AI (`ai_results`, `concept_reviews`, xác suất, phân rã). API trả
  403 nếu bệnh nhân gọi endpoint AI.
- R-3: Bệnh nhân chỉ thấy `reports` có `status = signed`.
- R-4: Bác sĩ chỉ sửa ca có `doctor_id` = mình và `status` khác `finalized`, `cancelled`.
- R-5: Ảnh chỉ trả qua API có kiểm quyền theo R-1/R-4; thư mục ảnh không được phục vụ tĩnh công khai.
- R-6: Đáp án của ca mẫu (`demo_ground_truth`) chỉ hiện trong chế độ so sánh cho bác sĩ / quản trị.
- R-7: Mọi lần từ chối quyền (403) được ghi vào `audit_logs`.

---

## 6. Vòng đời một ca khám

### 6.1 Trạng thái

| Mã           | Tên hiển thị     | Ý nghĩa                                                                           |
| ------------- | ------------------- | ----------------------------------------------------------------------------------- |
| `pending`   | Chờ tiếp nhận    | Bệnh nhân vừa gửi yêu cầu                                                     |
| `assigned`  | Đã tiếp nhận    | Có bác sĩ phụ trách, chưa có ảnh soi da                                     |
| `analyzed`  | AI đã phân tích | Đã có ảnh soi da và kết quả AI, bác sĩ chưa sửa gì                      |
| `reviewing` | Đang đánh giá   | Bác sĩ đã xác minh ít nhất một khái niệm hoặc đã lưu nháp kết luận |
| `finalized` | Đã kết luận     | Kết luận đã ký; ca bị khoá                                                   |
| `cancelled` | Đã huỷ           | Bệnh nhân hoặc quản trị huỷ                                                   |

### 6.2 Chuyển trạng thái

| Từ                                       | Sang           | Ai                                       | Điều kiện / hành động                                                                                  |
| ----------------------------------------- | -------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| (mới)                                    | `pending`    | Bệnh nhân                              | UC-04 tạo yêu cầu                                                                                         |
| `pending`                               | `assigned`   | Bác sĩ (nhận) hoặc quản trị (giao) | Bác sĩ `active`                                                                                          |
| `pending`                               | `cancelled`  | Bệnh nhân, quản trị                  |                                                                                                              |
| `assigned`                              | `analyzed`   | Bác sĩ                                 | Tải ảnh soi da, AI chạy thành công                                                                      |
| `analyzed`                              | `reviewing`  | Bác sĩ                                 | Lưu bảng khái niệm hoặc nháp kết luận                                                                |
| `analyzed`, `reviewing`               | `analyzed`   | Bác sĩ                                 | Tải ảnh soi da mới: AI chạy lại, bảng khái niệm đặt lại (lần sửa cũ vẫn còn trong nhật ký) |
| `analyzed`, `reviewing`               | `finalized`  | Bác sĩ                                 | Ký kết luận (UC-11)                                                                                       |
| `assigned`, `analyzed`, `reviewing` | (không đổi) | Quản trị                               | Chuyển ca sang bác sĩ khác: giữ kết quả AI và các khái niệm đã xác minh để bác sĩ mới làm tiếp |
| `finalized`                             | (không đổi) |                                          | Muốn sửa phải tạo ca mới; tuỳ chọn: "bổ sung kết luận" có ghi nhật ký                           |

### 6.3 Luồng chính

```text
Bệnh nhân            Hệ thống                     Bác sĩ                         Quản trị
   │ tạo yêu cầu ──────► ca pending ─────────────► thấy trong "Ca chờ"
   │                     thông báo cho bác sĩ       │ nhận ca → assigned
   │ ◄── thông báo "đã tiếp nhận"                   │ tải ảnh soi da
   │                     AI analyze, lưu kết quả ◄──┘
   │                     → analyzed                 │ xác nhận / sửa khái niệm
   │                     intervene + explain ──────►│ (mỗi lần sửa: lưu nhật ký,
   │                                                │  chẩn đoán cập nhật ngay)
   │                                                │ xem so sánh mô hình (tuỳ ý)
   │                                                │ viết kết luận, ký → finalized
   │ ◄── thông báo "đã có kết luận"                 │
   │ xem kết luận của bác sĩ                                                      thống kê, nhật ký
```

### 6.4 Trình tự khi bác sĩ sửa một khái niệm

```text
Trình duyệt                Backend                                   Mô-đun AI           CSDL
 │ PUT /cases/12/concepts   │                                          │                  │
 │ {verified: {...}} ──────►│ kiểm quyền (R-4), kiểm tên nhóm/trạng thái│                  │
 │                          │ lấy case_cache từ RAM, hoặc ─────────────┼─────────────────►│ ai_results
 │                          │   import_case(case_cache) ──────────────►│                  │
 │                          │ intervene(case, verified) ──────────────►│ (≈ 10 ms)        │
 │                          │ explain(case, verified) ────────────────►│                  │
 │                          │ so với current_verified cũ, ghi từng thay đổi ──────────────►│ concept_reviews
 │                          │ cập nhật cases.current_verified, status ────────────────────►│ cases
 │ ◄──── 200 {results, explanation}                                    │                  │
```

---

## 7. Use case chi tiết

Mỗi use case: tác nhân, tiền điều kiện, luồng chính, luồng thay thế (A), hậu điều kiện.

**UC-01 Đăng ký bệnh nhân.** Tác nhân: khách.

1. Khách mở trang đăng ký, chọn "Bệnh nhân".
2. Nhập họ tên, email, mật khẩu (≥ 8 ký tự), ngày sinh, giới tính, số điện thoại (tuỳ chọn).
3. Hệ thống kiểm email chưa dùng, băm mật khẩu, tạo tài khoản `active`, chuyển tới trang đăng nhập.

- A1: email đã có → báo "Email đã được sử dụng". A2: mật khẩu yếu → báo yêu cầu.
- Hậu điều kiện: có `users` (role `patient`) và `patient_profiles`.

**UC-02 Đăng nhập, đăng xuất, đổi mật khẩu.** Tác nhân: mọi người dùng.

1. Nhập email và mật khẩu. 2. Đúng và `active` → nhận JWT, vào trang chủ theo vai trò.

- A1: sai 5 lần trong 15 phút từ cùng một địa chỉ IP → khoá đăng nhập email đó từ địa chỉ ấy 15 phút. A2: `pending` → báo "Tài khoản đang chờ duyệt".
  A3: `locked`/`rejected` → báo lý do.
- Đổi mật khẩu: nhập mật khẩu cũ và mới; ghi `audit_logs`.

**UC-03 Bác sĩ đăng ký và được duyệt.** Tác nhân: khách, quản trị.

1. Khách chọn "Bác sĩ", nhập thêm số chứng chỉ hành nghề, chuyên khoa, nơi công tác.
2. Tài khoản tạo với trạng thái `pending`; quản trị nhận thông báo.
3. Quản trị mở S-12, xem thông tin, bấm Duyệt hoặc Từ chối (bắt buộc nhập lý do).
4. Bác sĩ nhận thông báo (hiện khi đăng nhập lần sau) và đăng nhập được nếu được duyệt.

- Ghi chú: hệ thống demo không kiểm chứng chứng chỉ với cơ quan nào; quản trị duyệt thủ công.

**UC-04 Bệnh nhân tạo yêu cầu khám.** Tiền điều kiện: bệnh nhân đã đăng nhập.

1. Nhập: vị trí tổn thương (danh sách: đầu-cổ, thân, chi trên, chi dưới, lòng bàn tay/chân, sinh dục, khác), thời gian
   xuất hiện, triệu chứng (ngứa, chảy máu, thay đổi kích thước/màu, đau), mô tả thêm.
2. Tuỳ chọn tải 1–3 ảnh lâm sàng (JPG/PNG, ≤ 10 MB mỗi ảnh).
3. Hệ thống tạo ca `pending`, mã ca dạng `CA-2026-0001`, thông báo cho các bác sĩ `active`.

- Ảnh lâm sàng **không** được đưa vào AI (NT-6).

**UC-05 Bác sĩ nhận ca.** 1. Bác sĩ mở tab "Ca chờ" ở S-06. 2. Bấm "Nhận ca". 3. Ca sang `assigned`, bệnh nhân nhận
thông báo. - A1: ca vừa bị bác sĩ khác nhận → báo "Ca đã có người nhận", làm mới danh sách (backend phải khoá dòng
hoặc cập nhật có điều kiện `WHERE status='pending'`).

**UC-06 Tải ảnh soi da và AI phân tích.** Tiền điều kiện: ca `assigned`/`analyzed`/`reviewing` của bác sĩ này.

1. Bác sĩ tải ảnh, chọn loại "Ảnh soi da".
2. Backend kiểm định dạng (JPG/PNG), kích thước (≤ 10 MB, cạnh ngắn ≥ 224 px).
3. Gọi `analyze()` khi chưa ghi gì vào CSDL, để người khác không phải chờ. Chạy xong thì đọc lại ca, lưu file, sha256,
   `export_case()` và `case.results` vào `ai_results`; ca sang `analyzed`.
4. Màn hình S-07 hiện kết quả. Thời gian mục tiêu: dưới 3 giây trên CPU.

- A1: file không phải ảnh → 422. A2: lỗi mô hình → ca giữ trạng thái cũ, không lưu ảnh, báo "AI tạm thời lỗi", ghi `audit_logs`.
- A3: tải ảnh soi da thứ hai → AI chạy lại trên ảnh mới, bảng khái niệm đặt lại; giao diện hỏi xác nhận trước.
- A4: trong lúc AI chạy, ca bị huỷ (409) hoặc chuyển bác sĩ (403) → không lưu gì vào ca.

**UC-07 Xác nhận / sửa khái niệm.** Tiền điều kiện: ca có kết quả AI, chưa kết luận.

1. Với mỗi nhóm, bác sĩ chọn: *Đúng* (giữ trạng thái AI đoán), *Sửa* (chọn trạng thái khác trong danh sách), hoặc
   *Chưa xem* (bỏ xác minh).
2. Mỗi lần đổi, giao diện gọi API-AI-02; chẩn đoán, các nhóm chưa xem, w(k) và biểu đồ giải thích cập nhật ngay.
3. Backend ghi một dòng `concept_reviews` cho mỗi nhóm thay đổi.

- A1: bác sĩ bấm "Đặt lại" → bỏ mọi xác minh (vẫn ghi nhật ký).
- Hậu điều kiện: `cases.current_verified` là bảng khái niệm hiện tại.

**UC-08 Xem giải thích GA-ECBM.** 1. Biểu đồ mặc định so lớp dự đoán với lớp đứng thứ hai. 2. Bác sĩ có thể chọn hai lớp
bất kỳ. 3. Hiện câu tóm tắt sinh theo mẫu (Phụ lục B.3).

**UC-09 So sánh mô hình trên ca.** 1. Bác sĩ mở tab "So sánh mô hình" (S-08). 2. Thấy 4 cột, cùng bảng khái niệm đang
xác minh. 3. Có thể thử bảng khái niệm khác trong tab này **mà không lưu** (API-AI-03). 4. Với ca mẫu, mỗi chẩn đoán có
dấu ✓/✗ so với đáp án.

**UC-10 Thử sửa lần lượt.** 1. Trong S-08, bấm "Thử sửa lần lượt". 2. Ca mẫu: dùng khái niệm thật, theo dõi xác suất
lớp đúng. Ca thật: dùng các nhóm bác sĩ đã xác minh, theo dõi lớp bác sĩ chọn (hoặc lớp GA-ECBM dự đoán). 3. Chọn thứ
tự: mặc định (thứ tự 7 nhóm), ngẫu nhiên, hoặc kéo thả. 4. Hiện biểu đồ đường: trục ngang k = 0..n, trục dọc xác suất
lớp theo dõi, mỗi mô hình một đường; bảng bên dưới ghi dự đoán từng bước. 5. Không lưu vào CSDL.

**UC-11 Kết luận và ký.** 1. Bác sĩ chọn chẩn đoán cuối (5 lớp hoặc "Khác" kèm ghi rõ), mô tả, lời dặn, ngày tái khám
(tuỳ chọn). 2. Lưu nháp được nhiều lần. 3. Bấm "Ký kết luận" → hộp xác nhận "Sau khi ký, ca sẽ bị khoá". 4. Hệ thống
lưu ảnh chụp trạng thái: bảng khái niệm, kết quả GA-ECBM trước và sau khi sửa, chẩn đoán của bác sĩ. 5. Ca sang
`finalized`, bệnh nhân nhận thông báo.

- A1: chẩn đoán bác sĩ khác GA-ECBM → **không chặn**, chỉ hỏi "Chẩn đoán khác với gợi ý của AI, bạn chắc chắn?" và lưu
  cờ `disagrees_with_ai`.

**UC-12 Bệnh nhân xem kết quả.** 1. Bệnh nhân mở ca `finalized`. 2. Thấy: chẩn đoán bằng lời (tên tiếng Việt), mô tả và
lời dặn của bác sĩ, tên bác sĩ, ngày ký, ảnh của ca. 3. Không thấy xác suất, khái niệm hay so sánh mô hình (R-2).

**UC-13 Thông báo.** Sự kiện tạo thông báo: ca mới (bác sĩ), ca được nhận (bệnh nhân), có kết luận (bệnh nhân), tài
khoản được duyệt/từ chối (bác sĩ), bác sĩ đăng ký mới (quản trị). Biểu tượng chuông có số chưa đọc; bấm vào mở ca.

**UC-14 Quản lý người dùng.** Quản trị: tìm, lọc theo vai trò/trạng thái, khoá/mở khoá, tạo bác sĩ trực tiếp, đặt lại
mật khẩu (sinh mật khẩu tạm; người dùng phải đổi ở lần đăng nhập sau mới dùng tiếp được). Không xoá cứng người dùng có ca khám.

**UC-15 Trang tổng hợp so sánh mô hình.** Hiện số liệu khoá luận (Phụ lục A), hai biểu đồ theo k, câu đọc kết quả
(Phụ lục B.2), giới hạn mô hình (mục 4.6).

**UC-16 Thống kê độ đồng ý bác sĩ–AI.** Từ các ca `finalized`:

- Theo nhóm khái niệm: tỉ lệ *Đúng* = số lần xác nhận / (xác nhận + sửa), chỉ tính lần chốt cuối của mỗi nhóm trong mỗi ca.
- Theo chẩn đoán: tỉ lệ chẩn đoán bác sĩ = dự đoán GA-ECBM ban đầu; và = dự đoán GA-ECBM sau khi sửa.
- Số nhóm trung bình bác sĩ xác minh mỗi ca; thời gian trung bình từ nhận ca đến ký.
- Lọc theo bác sĩ, khoảng ngày, ca thật / ca mẫu.

**UC-17 Nhật ký hệ thống.** Quản trị xem `audit_logs`, lọc theo người, hành động, ngày; xuất CSV (tuỳ chọn).

**UC-18 Tạo ca mẫu từ Derm7pt.** Tác nhân: bác sĩ, quản trị.

1. Mở S-14, danh sách 203 ca validation (lọc theo lớp), hiện mã ca và lớp, ảnh thu nhỏ chỉ khi chạy trên máy demo.
2. Chọn ca và bệnh nhân giả → hệ thống tạo ca với `is_demo = true`, chép ảnh vào `storage/`, lưu đáp án vào
   `demo_ground_truth`, giao cho bác sĩ đang thao tác, chạy AI → `analyzed`.

- Chức năng này **phải** tắt được bằng biến môi trường `DEMO_MODE=false` (khi đưa lên mạng).

**UC-19 Xuất kết luận PDF (tuỳ chọn).** Bác sĩ và bệnh nhân tải PDF của kết luận đã ký; PDF không có số liệu AI.

---

## 8. Màn hình

Quy ước chung:

- Toàn bộ giao diện tiếng Việt; số thập phân dùng dấu chấm như khoá luận.
- Đầu mọi trang có dải thông báo cố định: *"Hệ thống demo phục vụ nghiên cứu khoá luận. Kết quả AI chỉ hỗ trợ bác sĩ,
  không thay thế chẩn đoán y khoa. Dữ liệu bệnh nhân là dữ liệu giả."*
- Màu mô hình cố định ở mọi biểu đồ: GA-ECBM xanh dương `#257de0`, ECBM cam `#f47230`, CBM vàng đất `#b8860b`, Black-box
  tím `#6b3fa0`. Luôn kèm tên hoặc chú thích, không phân biệt chỉ bằng màu.
- Xác suất hiện dạng phần trăm một chữ số thập phân; lớp cao nhất in đậm.
- Trạng thái rỗng, đang tải, lỗi: mỗi màn hình phải có.

| Mã  | Màn hình                                              | Đường dẫn                     | Ai xem                                        |
| ---- | ------------------------------------------------------- | --------------------------------- | --------------------------------------------- |
| S-01 | Đăng nhập                                            | `/login`                        | khách                                        |
| S-02 | Đăng ký (bệnh nhân / bác sĩ)                     | `/register`                     | khách                                        |
| S-03 | Trang chủ bệnh nhân: danh sách ca của tôi         | `/patient`                      | bệnh nhân                                   |
| S-04 | Tạo yêu cầu khám                                    | `/patient/cases/new`            | bệnh nhân                                   |
| S-05 | Chi tiết ca (bệnh nhân)                              | `/patient/cases/:id`            | bệnh nhân                                   |
| S-06 | Danh sách ca (bác sĩ): tab "Ca của tôi", "Ca chờ" | `/doctor`                       | bác sĩ                                      |
| S-07 | Màn hình khám                                        | `/doctor/cases/:id`             | bác sĩ (quản trị chỉ xem)                |
| S-08 | Tab so sánh mô hình (trong S-07)                     | `/doctor/cases/:id?tab=compare` | bác sĩ, quản trị                          |
| S-09 | Tab kết luận (trong S-07)                             | `/doctor/cases/:id?tab=report`  | bác sĩ                                      |
| S-10 | Tổng hợp so sánh mô hình                           | `/models`                       | bác sĩ, quản trị                          |
| S-11 | Thống kê                                              | `/stats`                        | bác sĩ (của mình), quản trị             |
| S-12 | Quản lý người dùng, duyệt bác sĩ                | `/admin/users`                  | quản trị                                    |
| S-13 | Nhật ký                                               | `/admin/audit`                  | quản trị                                    |
| S-14 | Ca mẫu Derm7pt                                         | `/demo-cases`                   | bác sĩ, quản trị (chỉ khi `DEMO_MODE`) |
| S-15 | Thông báo                                             | `/notifications`                | mọi người                                  |
| S-16 | Hồ sơ cá nhân, đổi mật khẩu                     | `/profile`                      | mọi người                                  |

### S-03 Trang chủ bệnh nhân

- Nút "Gửi yêu cầu khám mới".
- Bảng ca: mã ca, ngày gửi, vị trí tổn thương, trạng thái (nhãn màu), bác sĩ phụ trách, nút "Xem".
- Ca `finalized` có nhãn "Đã có kết luận".

### S-05 Chi tiết ca (bệnh nhân)

- Thông tin đã gửi, ảnh của ca (cả ảnh soi da bác sĩ tải, xem phóng to).
- Thanh tiến trình trạng thái: Chờ tiếp nhận → Đã tiếp nhận → Đang khám → Đã kết luận.
- Khi `finalized`: khung kết luận (chẩn đoán tiếng Việt, mô tả, lời dặn, ngày tái khám, bác sĩ, ngày ký), nút tải PDF
  (tuỳ chọn), dòng *"Kết luận do bác sĩ đưa ra."*
- Khi chưa `finalized`: *"Bác sĩ đang xem xét. Bạn sẽ nhận thông báo khi có kết luận."*

### S-06 Danh sách ca (bác sĩ)

- Tab "Ca của tôi": lọc trạng thái, tìm theo mã ca / tên bệnh nhân, sắp xếp theo ngày. Cột: mã ca, bệnh nhân, ngày
  gửi, trạng thái, gợi ý GA-ECBM (nếu có), ca mẫu (biểu tượng).
- Tab "Ca chờ": ca `pending`, nút "Nhận ca".
- Số đếm theo trạng thái ở đầu trang.

### S-07 Màn hình khám (quan trọng nhất)

```text
┌──────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ CA-2026-0012 · Nguyễn Văn A (giả) · 45 tuổi · Nam · Lưng · 6 tháng   [Đang đánh giá]  [Khám][So sánh][Kết luận] │
├──────────────────────┬───────────────────────────────────────────────┬───────────────────────────────┤
│ ẢNH                  │ GỢI Ý CỦA GA-ECBM                             │ VÌ SAO (phân rã)              │
│ [ảnh soi da, zoom]   │ U hắc tố (MEL)       86.9% ███████████        │ MEL so với NEV: log-odds +2.07│
│ [ảnh lâm sàng nhỏ]   │ Nốt ruồi (NEV)       11.0% ██                 │ ảnh (w=0.62)        +1.23 ███ │
│                      │ Ung thư BM TB đáy     0.9%                    │ streaks ✓irregular  +0.78 ██  │
│ Triệu chứng:         │ ...                                           │ dots and globules   +0.77 ██  │
│ ngứa, đổi màu        │ Trọng số ảnh w(k) = 0.625 (k = 3/7)           │ vascular structures −0.55 █   │
│                      │                                               │ blue-whitish veil   −0.48 █   │
│                      │ 7 NHÓM KHÁI NIỆM                              │ ...                           │
│                      │ pigment network   AI: absent (86%)            │ Câu tóm tắt theo mẫu B.3      │
│                      │   [Đúng✓] [Sửa ▾] [Chưa xem]                  │                               │
│                      │ streaks           AI: irregular (52%) ✓đã sửa │ So lớp: [MEL ▾] với [NEV ▾]   │
│                      │ ... (7 dòng)                                  │                               │
│                      │ [Đặt lại]          Đã xác minh: 3/7           │                               │
├──────────────────────┴───────────────────────────────────────────────┴───────────────────────────────┤
│ Gợi ý của AI chỉ để tham khảo. Bác sĩ chịu trách nhiệm kết luận.          Lịch sử sửa khái niệm (n) ▸ │
└──────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Số trong khung là minh hoạ bố cục, không phải kết quả của một ca cụ thể.

Chi tiết:

- Mỗi dòng khái niệm hiện: tên nhóm, trạng thái AI đoán **ban đầu** (lúc chưa sửa) kèm điểm, trạng thái hiện tại, và
  nhãn "đã xác nhận" / "đã sửa" / "AI tự suy".
- Khi chưa xác minh, trạng thái hiện tại của nhóm có thể thay đổi sau khi bác sĩ sửa nhóm khác (GA-ECBM tự cập nhật);
  giao diện **nên** làm nổi bật nhóm vừa đổi trong 2 giây.
- Thanh xác suất có hiệu ứng chuyển khi cập nhật để bác sĩ thấy thay đổi.
- "Lịch sử sửa khái niệm" mở danh sách từ `concept_reviews`: thời gian, nhóm, từ → sang, hành động.
- Ca `finalized`: mọi nút sửa bị vô hiệu, hiện kết luận đã ký.
- Quản trị mở S-07: chế độ chỉ xem.

### S-08 Tab so sánh mô hình

- Dòng ghi chú đầu tab: *"Chế độ nghiên cứu: so sánh 4 mô hình trên cùng ảnh và cùng bảng khái niệm. Thử ở đây không lưu
  vào ca."*
- Bảng khái niệm thử nghiệm (khởi tạo bằng `current_verified` của ca), có nút "Dùng đáp án" (chỉ ca mẫu) và "Về bảng
  của ca".
- 4 cột mô hình (GA-ECBM, ECBM, CBM, Black-box), mỗi cột: chẩn đoán, 5 thanh xác suất, 7 khái niệm (Black-box: "Không có
  khái niệm"), thời gian xử lý (`analyze_ms`, `elapsed_ms`), và với ca mẫu dấu ✓/✗ so với đáp án.
- Khi bảng khái niệm đổi: cột nào đổi chẩn đoán so với lúc chưa sửa thì viền đỏ và ghi "Đổi: MEL → BCC"; nếu là ca mẫu
  và đổi từ đúng sang sai thì ghi rõ **"Đúng → Sai"**.
- Khối "Thử sửa lần lượt" (UC-10): chọn thứ tự, nút chạy, biểu đồ đường 4 mô hình, bảng từng bước.
- Chân tab: ghi chú về ECBM một ảnh lẻ (mục 4.5).

### S-09 Tab kết luận

- Bản tóm tắt tự động (không sửa được): gợi ý GA-ECBM ban đầu, gợi ý sau khi sửa, số nhóm đã xác minh.
- Form: chẩn đoán cuối (6 lựa chọn: 5 lớp + "Khác"), ô chi tiết khi chọn "Khác", mô tả, lời dặn, ngày tái khám.
- Nút "Lưu nháp", "Ký kết luận" (UC-11).

### S-10 Tổng hợp so sánh mô hình

- Bảng chính (Phụ lục A.1) và bảng can thiệp (A.2), ghi nguồn: *"Chương Derm7pt của khoá luận, tập test 395 ca, trung
  bình 5 seed."*
- Hai biểu đồ đường theo k = 0..7 từ A.3: độ chính xác và tỉ lệ đúng → sai (%), 3 mô hình có khái niệm.
- Khung "Đọc kết quả" với câu ở Phụ lục B.2 (bắt buộc giữ ý).
- Bảng nhỏ "Checkpoint đang chạy trên web" từ `checkpoints/MANIFEST.json` (validation seed 42).
- Mục "Giới hạn" (mục 4.6).

### S-11 Thống kê

- Thẻ số: tổng ca, ca theo trạng thái, ca đã kết luận, tỉ lệ bác sĩ đồng ý chẩn đoán GA-ECBM.
- Biểu đồ cột: tỉ lệ xác nhận theo 7 nhóm khái niệm.
- Bảng: chẩn đoán bác sĩ × chẩn đoán GA-ECBM (ma trận 5 × 6).
- Bộ lọc: bác sĩ, khoảng ngày, gồm / không gồm ca mẫu.

### S-12 Quản lý người dùng

- Tab "Chờ duyệt" (bác sĩ `pending`): thông tin đăng ký, nút Duyệt / Từ chối (lý do).
- Tab "Tất cả": tìm, lọc, khoá/mở khoá, đặt lại mật khẩu, tạo bác sĩ.

### S-13 Nhật ký

- Bảng: thời gian, người, vai trò, hành động, đối tượng, chi tiết (JSON rút gọn), IP. Lọc và phân trang.

### S-14 Ca mẫu Derm7pt

- Bảng 203 ca: mã (`source_index`), lớp đúng, số trạng thái khái niệm khác `absent`; lọc theo lớp.
- Nút "Tạo ca" (chọn bệnh nhân giả). Gợi ý sẵn một số ca đáng xem (ví dụ ca u hắc tố ở Phụ lục B.4).

---

## 9. Cơ sở dữ liệu

### 9.1 Sơ đồ quan hệ

```text
users 1─1 patient_profiles
users 1─1 doctor_profiles
users(patient) 1─n cases n─1 users(doctor)
cases 1─n case_images
cases 1─n ai_results n─1 case_images
cases 1─n concept_reviews n─1 ai_results
cases 1─1 reports
users 1─n notifications
users 1─n audit_logs
```

### 9.2 Bảng

**users**

| Cột                                  | Kiểu                                   | Ràng buộc / ghi chú                                   |
| ------------------------------------- | --------------------------------------- | -------------------------------------------------------- |
| id                                    | BIGINT                                  | khoá chính                                             |
| email                                 | VARCHAR(255)                            | duy nhất, chữ thường                                 |
| password_hash                         | VARCHAR(255)                            | bcrypt/argon2                                            |
| full_name                             | VARCHAR(255)                            |                                                          |
| role                                  | ENUM(patient, doctor, admin)            |                                                          |
| status                                | ENUM(pending, active, locked, rejected) | bệnh nhân mặc định `active`, bác sĩ `pending` |
| created_at, updated_at, last_login_at | TIMESTAMP                               |                                                          |

**patient_profiles**: user_id (PK, FK users), date_of_birth DATE, sex ENUM(male, female, other), phone VARCHAR(20),
medical_history TEXT, is_fake BOOLEAN (mặc định true trong demo).

**doctor_profiles**: user_id (PK, FK users), license_no VARCHAR(50), specialty VARCHAR(100), workplace VARCHAR(255),
reviewed_by (FK users), reviewed_at TIMESTAMP, reject_reason TEXT.

**cases**

| Cột                                              | Kiểu                                                              | Ghi chú                                          |
| ------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------- |
| id                                                | BIGINT                                                             | khoá chính                                      |
| code                                              | VARCHAR(20)                                                        | duy nhất, `CA-YYYY-NNNN`                       |
| patient_id                                        | FK users                                                           |                                                   |
| doctor_id                                         | FK users, NULL                                                     |                                                   |
| status                                            | ENUM(pending, assigned, analyzed, reviewing, finalized, cancelled) | chỉ mục                                         |
| lesion_location                                   | VARCHAR(50)                                                        |                                                   |
| duration_text                                     | VARCHAR(100)                                                       |                                                   |
| symptoms                                          | JSON                                                               | danh sách mã triệu chứng                      |
| patient_note                                      | TEXT                                                               |                                                   |
| current_verified                                  | JSON                                                               | `{mã nhóm: trạng thái}`, mặc định `{}` |
| is_demo                                           | BOOLEAN                                                            |                                                   |
| demo_source_index                                 | INT, NULL                                                          | chỉ số ca Derm7pt                               |
| demo_ground_truth                                 | JSON, NULL                                                         | `{"label": "MEL", "concepts": {...}}`           |
| created_at, assigned_at, finalized_at, updated_at | TIMESTAMP                                                          |                                                   |

**case_images**: id, case_id (FK), uploaded_by (FK users), image_type ENUM(dermoscopy, clinical), file_path, original_name,
mime_type, width, height, size_bytes, sha256, created_at.

**ai_results**

| Cột              | Kiểu          | Ghi chú                                   |
| ----------------- | -------------- | ------------------------------------------ |
| id                | BIGINT         |                                            |
| case_id           | FK cases       |                                            |
| image_id          | FK case_images | ảnh soi da đã phân tích               |
| model_version     | VARCHAR(50)    | ví dụ `dx5-b3isic512-seed42`           |
| checkpoint_sha256 | JSON           | lấy từ `MANIFEST.json`                 |
| case_cache        | JSON           | kết quả `export_case()`, khoảng 33 KB |
| initial_results   | JSON           | `case.results` (4 mô hình, chưa sửa) |
| is_current        | BOOLEAN        | chỉ một kết quả hiện hành mỗi ca    |
| created_at        | TIMESTAMP      |                                            |

**concept_reviews**

| Cột                             | Kiểu                         | Ghi chú                                                               |
| -------------------------------- | ----------------------------- | ---------------------------------------------------------------------- |
| id                               | BIGINT                        |                                                                        |
| case_id, ai_result_id, doctor_id | FK                            |                                                                        |
| group_name                       | VARCHAR(40)                   | một trong 7 mã nhóm                                                 |
| ai_state                         | VARCHAR(40)                   | trạng thái GA-ECBM đoán ban đầu                                  |
| previous_state                   | VARCHAR(40), NULL             | trạng thái đã xác minh trước lần này (NULL = chưa xác minh) |
| new_state                        | VARCHAR(40), NULL             | NULL = bỏ xác minh                                                   |
| action                           | ENUM(confirm, correct, unset) | confirm: new_state = ai_state                                          |
| created_at                       | TIMESTAMP                     |                                                                        |

**reports**

| Cột                        | Kiểu                                | Ghi chú                                |
| --------------------------- | ------------------------------------ | --------------------------------------- |
| id                          | BIGINT                               |                                         |
| case_id                     | FK cases, duy nhất                  |                                         |
| doctor_id                   | FK users                             |                                         |
| final_diagnosis             | ENUM(BCC, NEV, MEL, MISC, SK, OTHER) |                                         |
| other_diagnosis             | VARCHAR(255), NULL                   | khi OTHER                               |
| description, recommendation | TEXT                                 |                                         |
| follow_up_date              | DATE, NULL                           |                                         |
| ai_prediction_initial       | VARCHAR(10)                          | GA-ECBM chưa sửa                      |
| ai_prediction_after         | VARCHAR(10)                          | GA-ECBM với bảng khái niệm lúc ký |
| verified_snapshot           | JSON                                 | `current_verified` lúc ký           |
| ga_result_snapshot          | JSON                                 | kết quả GA-ECBM lúc ký              |
| disagrees_with_ai           | BOOLEAN                              | final_diagnosis ≠ ai_prediction_after  |
| status                      | ENUM(draft, signed)                  |                                         |
| signed_at, updated_at       | TIMESTAMP                            |                                         |

**notifications**: id, user_id, type VARCHAR(40), title, body, case_id NULL, is_read BOOLEAN, created_at.

**audit_logs**: id, user_id NULL, action VARCHAR(60) (ví dụ `login_success`, `login_failed`, `case_create`, `image_upload`,
`ai_analyze`, `concept_update`, `report_sign`, `user_approve`, `permission_denied`), target_type, target_id, detail JSON,
ip VARCHAR(45), created_at.

Chỉ mục nên có: `cases(status)`, `cases(doctor_id, status)`, `cases(patient_id)`, `concept_reviews(case_id)`,
`notifications(user_id, is_read)`, `audit_logs(created_at)`.

---

## 10. API

Quy ước:

- Tiền tố `/api/v1`; JSON UTF-8; thời gian ISO 8601.
- Xác thực: header `Authorization: Bearer <JWT>`; JWT chứa `sub` (user id), `role`, `exp`.
- Phân trang: `?page=1&page_size=20`, trả `{"items": [...], "total": n, "page": 1, "page_size": 20}`.
- Lỗi: `{"error": {"code": "FORBIDDEN", "message": "Bạn không có quyền xem ca này"}}` với mã HTTP 400 / 401 / 403 / 404 /
  409 (xung đột trạng thái) / 413 (file lớn) / 422 (dữ liệu sai) / 500.

### 10.1 Xác thực

| Mã       | Phương thức, đường dẫn  | Quyền            | Vào                                                   | Ra                             |
| --------- | ------------------------------ | ----------------- | ------------------------------------------------------ | ------------------------------ |
| API-AU-01 | POST `/auth/register`        | khách            | email, password, full_name, date_of_birth, sex, phone? | 201, user                      |
| API-AU-02 | POST `/auth/register-doctor` | khách            | + license_no, specialty, workplace                     | 201, user (`pending`)        |
| API-AU-03 | POST `/auth/login`           | khách            | email, password                                        | access_token, expires_in, user |
| API-AU-04 | GET `/auth/me`               | đã đăng nhập |                                                        | user + profile                 |
| API-AU-05 | PUT `/auth/password`         | đã đăng nhập | old_password, new_password                             | 204                            |

### 10.2 Ca khám và ảnh

| Mã       | Phương thức, đường dẫn             | Quyền                                | Ghi chú                                                                        |
| --------- | ----------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------- |
| API-CA-01 | POST `/cases`                           | bệnh nhân                           | tạo ca `pending`                                                             |
| API-CA-02 | GET `/cases?status=&scope=mine\|pool&q=` | mọi vai trò                         | lọc theo R-1/R-4; `scope=pool` chỉ bác sĩ                                 |
| API-CA-03 | GET `/cases/{id}`                       | theo R-1/R-4                          | bệnh nhân: không có trường AI                                             |
| API-CA-04 | POST `/cases/{id}/claim`                | bác sĩ                              | 409 nếu không còn `pending`                                                |
| API-CA-05 | POST `/cases/{id}/assign`               | quản trị                            | `{doctor_id}`                                                                 |
| API-CA-06 | POST `/cases/{id}/cancel`               | bệnh nhân (`pending`), quản trị |                                                                                 |
| API-IM-01 | POST `/cases/{id}/images`               | bệnh nhân (clinical), bác sĩ      | multipart: `file`, `image_type`; `dermoscopy` → chạy AI, trả kết quả |
| API-IM-02 | GET `/images/{id}`                      | theo R-5                              | trả file ảnh                                                                  |
| API-IM-03 | GET `/images/{id}/thumbnail`            | theo R-5                              | ảnh 256 px                                                                     |

### 10.3 AI (chỉ bác sĩ, quản trị chỉ đọc)

| Mã       | Phương thức, đường dẫn   | Vào                                                                                                           | Ra                                                                                    | Lưu gì                                          |
| --------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------- |
| API-AI-01 | GET `/cases/{id}/ai`          |                                                                                                                | initial_results, current_verified, kết quả hiện tại của 4 mô hình, explanation |                                                   |
| API-AI-02 | PUT `/cases/{id}/concepts`    | `{"verified": {...}}` (bảng đầy đủ)                                                                     | results (4 mô hình), explanation                                                    | `concept_reviews`, `current_verified`, status |
| API-AI-03 | POST `/cases/{id}/ai/preview` | `{"verified": {...}, "models": [...]?}`                                                                      | results                                                                               | không lưu                                       |
| API-AI-04 | POST `/cases/{id}/ai/explain` | `{"verified": {...}, "target"?, "rival"?}`                                                                   | phân rã                                                                             | không lưu                                       |
| API-AI-05 | POST `/cases/{id}/ai/sweep`   | `{"states"?, "order"?, "target"?}`; bỏ trống: ca mẫu dùng đáp án, ca thật dùng `current_verified` | các bước k                                                                         | không lưu                                       |
| API-AI-06 | GET `/models`                 |                                                                                                                | thông tin 4 mô hình (MANIFEST) và số liệu tổng hợp (Phụ lục A)              |                                                   |

Ví dụ API-AI-02:

```http
PUT /api/v1/cases/12/concepts
{"verified": {"pigment_network": "absent", "streaks": "irregular", "blue_whitish_veil": "absent"}}
```

```json
{
  "case_status": "reviewing",
  "verified_count": 3,
  "results": {"ga_ecbm": {"prediction": "MEL", "probabilities": {"MEL": 0.869, "...": 0}, "image_weight_w_k": 0.6246,
                          "concepts": {"...": {}}},
              "ecbm": {"prediction": "BCC", "...": 0}, "cbm": {"...": 0}, "blackbox": {"...": 0}},
  "explanation": {"target": "MEL", "rival": "NEV", "log_odds": 2.07, "terms": [{"name": "image", "value": 1.23}]},
  "changes_logged": [{"group": "streaks", "action": "correct", "from": null, "to": "irregular"}]
}
```

Màn hình khám (S-07) chỉ cần hiện `results.ga_ecbm`; các mô hình khác dùng cho S-08. Backend có thể trả cả 4 vì chi phí
tính rất nhỏ (khoảng 10 ms).

### 10.4 Kết luận, thông báo, thống kê, quản trị, ca mẫu

| Mã       | Phương thức, đường dẫn                                  | Quyền                              | Ghi chú                                                         |
| --------- | -------------------------------------------------------------- | ----------------------------------- | ---------------------------------------------------------------- |
| API-RP-01 | PUT `/cases/{id}/report`                                     | bác sĩ phụ trách                | lưu nháp                                                       |
| API-RP-02 | POST `/cases/{id}/report/sign`                               | bác sĩ phụ trách                | ca → `finalized`, chụp trạng thái, thông báo bệnh nhân |
| API-RP-03 | GET `/cases/{id}/report`                                     | theo R-3                            |                                                                  |
| API-RP-04 | GET `/cases/{id}/report/pdf`                                 | theo R-3                            | tuỳ chọn                                                       |
| API-NT-01 | GET `/notifications?unread=true`                             | mọi người                        |                                                                  |
| API-NT-02 | POST `/notifications/{id}/read`, `/notifications/read-all` | mọi người                        |                                                                  |
| API-ST-01 | GET `/stats/overview`                                        | bác sĩ (của mình), quản trị   | số ca theo trạng thái                                         |
| API-ST-02 | GET `/stats/agreement?doctor_id=&from=&to=&include_demo=`    | bác sĩ (của mình), quản trị   | UC-16                                                            |
| API-AD-01 | GET `/admin/users?role=&status=&q=`                          | quản trị                          |                                                                  |
| API-AD-02 | POST `/admin/users`                                          | quản trị                          | tạo bác sĩ / quản trị                                       |
| API-AD-03 | PATCH `/admin/users/{id}`                                    | quản trị                          | `{status}`, đặt lại mật khẩu                              |
| API-AD-04 | POST `/admin/doctors/{id}/approve`, `/reject`              | quản trị                          | reject cần `reason`                                           |
| API-AD-05 | GET `/admin/audit-logs`                                      | quản trị                          |                                                                  |
| API-DM-01 | GET `/demo/cases?label=`                                     | bác sĩ, quản trị; `DEMO_MODE` | 203 ca validation                                                |
| API-DM-02 | POST `/demo/cases/{source_index}`                            | bác sĩ, quản trị; `DEMO_MODE` | `{patient_id}`; tạo ca và chạy AI                           |

---

## 11. Tích hợp AI trong backend

- **Nạp một lần:** tạo `DermDemo` khi ứng dụng khởi động (sự kiện lifespan của FastAPI), giữ trong biến toàn cục. Không
  nạp lại theo từng request.
- **Một tiến trình:** chạy uvicorn với 1 worker (mỗi worker nạp một bản mô hình, khoảng 200 MB checkpoint). Lưu lượng
  demo nhỏ nên đủ.
- **Khoá:** bọc mọi lời gọi `analyze/intervene/explain/sweep/import_case` bằng một `threading.Lock` và chạy trong
  threadpool (`run_in_threadpool`) để không chặn vòng lặp sự kiện.
- **Bộ nhớ đệm ca:** giữ `Case` của khoảng 50 ca gần nhất trong RAM (LRU, khoá là `ai_result_id`); nếu không có thì
  `import_case(ai_results.case_cache)` (khoảng 20 ms).
- **Phiên bản:** mỗi `ai_results` ghi `model_version` và sha256 checkpoint; khi đổi mô hình, ca cũ vẫn đọc được bản cũ.
- **Kiểm tra khi khởi động:** chạy `check_kit.py` một lần khi triển khai (không phải mỗi lần khởi động); log thiết bị
  đang dùng (CUDA / MPS / CPU).
- **Kiểm ảnh đầu vào:** JPG/PNG, ≤ 10 MB, mở được bằng Pillow, cạnh ngắn ≥ 224 px. Không tự sửa ảnh; tiền xử lý đã có
  trong `infer.py`.
- **Không dùng chuẩn hoá ImageNet** hay bất kỳ tiền xử lý nào khác ngoài `infer.py`.
- **Thời gian đo được** (máy phát triển, sau khi khởi động xong):

| Việc                           |                            GPU Mac (MPS) |               CPU |
| ------------------------------- | ---------------------------------------: | ----------------: |
| Nạp 4 mô hình                |                        khoảng 1.4 giây | khoảng 0.8 giây |
| `analyze()` cả 4 mô hình   |                        khoảng 0.2 giây |   khoảng 1 giây |
| `intervene()` cả 4 mô hình | khoảng 10 ms (ECBM chiếm khoảng 9 ms) |     khoảng 10 ms |
| `sweep()` 7 bước            |                        khoảng 0.1 giây | khoảng 0.1 giây |
| `import_case()`               |                            khoảng 20 ms |     khoảng 20 ms |
| `export_case()`               |                       khoảng 33 KB JSON |                   |

---

## 12. Yêu cầu phi chức năng

| Mã   | Yêu cầu                | Mức chấp nhận                                                                                                        |
| ----- | ------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| NF-01 | Hiệu năng AI           | Tải ảnh soi da đến khi có kết quả < 3 giây trên CPU; sửa khái niệm đến khi giao diện cập nhật < 300 ms |
| NF-02 | Hiệu năng trang        | Danh sách ca 100 dòng tải < 1 giây                                                                                  |
| NF-03 | Bảo mật mật khẩu     | Băm bcrypt/argon2; không log mật khẩu; mật khẩu ≥ 8 ký tự                                                      |
| NF-04 | Phiên                   | JWT hết hạn sau 60 phút; đăng xuất xoá token phía trình duyệt                                                 |
| NF-05 | Phân quyền             | Kiểm ở backend cho mọi endpoint (mục 5.3); có test tự động cho R-1 đến R-6                                    |
| NF-06 | Tệp tải lên           | Kiểm loại tệp bằng nội dung, không chỉ phần mở rộng; tên tệp lưu là UUID                                  |
| NF-07 | Chống dò mật khẩu    | Khoá 15 phút sau 5 lần sai, tính theo cặp email và địa chỉ IP                                              |
| NF-08 | Riêng tư               | Chỉ dữ liệu giả; ảnh không phục vụ công khai; HTTPS nếu đưa lên mạng                                      |
| NF-09 | Bản quyền dữ liệu    | `DEMO_MODE=false` khi đưa lên mạng: tắt ca mẫu Derm7pt và không có ảnh Derm7pt trên máy chủ              |
| NF-10 | Truy vết                | Mọi hành động trong danh sách `audit_logs` được ghi                                                           |
| NF-11 | Trình duyệt            | Chrome, Edge, Firefox bản mới; màn hình ≥ 1366 px cho S-07; trang bệnh nhân dùng được trên điện thoại    |
| NF-12 | Ngôn ngữ               | Tiếng Việt; chuỗi giao diện gom vào một file (`i18n/vi.ts`)                                                     |
| NF-13 | Cài đặt lại          | `docker compose up` (hoặc README) dựng được hệ thống trên máy mới trong < 30 phút                          |
| NF-14 | Không phụ thuộc mạng | Chạy được hoàn toàn trên một máy không có Internet (cho buổi bảo vệ)                                      |

---

## 13. Dữ liệu demo

Script `scripts/seed_demo.py` tạo:

| Tài khoản                                            | Vai trò             | Ghi chú         |
| ------------------------------------------------------ | -------------------- | ---------------- |
| admin@demo.local                                       | quản trị           |                  |
| bs.an@demo.local, bs.binh@demo.local                   | bác sĩ `active`  |                  |
| bs.cho.duyet@demo.local                                | bác sĩ `pending` | để demo duyệt |
| bn.mot@demo.local, bn.hai@demo.local, bn.ba@demo.local | bệnh nhân giả     | hồ sơ giả     |

Mật khẩu mẫu đặt qua biến môi trường, không ghi trong code. Script cũng tạo:

- 3 ca `pending` (chỉ thông tin, chưa ảnh);
- 5 ca mẫu từ Derm7pt validation (mỗi lớp một ca), đã chạy AI;
- 2 ca `finalized` để trang thống kê có số.

Ảnh Derm7pt lấy từ thư mục `Derm7pt/` người chạy tự tải (`LINK_TAI_DERM7PT.txt`), không đưa vào repo.

---

## 14. Kiểm thử và tiêu chí nghiệm thu

### 14.1 Mô hình

- `python check_kit.py` phải báo ĐẠT cả 4 mô hình (so với kết quả đã ghi lúc chấm; kiểm cả lưu/mở lại ca và sửa lần lượt).

### 14.2 Ca kiểm thử chức năng

| Mã   | Kiểm tra                                                      | Kết quả mong đợi                                                                               |
| ----- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| TC-01 | Bệnh nhân đăng ký, đăng nhập                           | Vào S-03                                                                                          |
| TC-02 | Bác sĩ đăng ký, đăng nhập trước khi duyệt           | Báo "đang chờ duyệt"                                                                           |
| TC-03 | Quản trị duyệt bác sĩ, bác sĩ đăng nhập              | Vào S-06                                                                                          |
| TC-04 | Bệnh nhân tạo ca kèm ảnh lâm sàng                       | Ca `pending`; AI không chạy                                                                    |
| TC-05 | Hai bác sĩ cùng nhận một ca                               | Một người thành công, người kia nhận 409                                                   |
| TC-06 | Bác sĩ tải ảnh soi da                                      | Ca `analyzed`, kết quả GA-ECBM hiện < 3 giây                                                 |
| TC-07 | Tải file không phải ảnh / > 10 MB                          | 422 / 413, ca không đổi                                                                         |
| TC-08 | Sửa một khái niệm                                          | Chẩn đoán và giải thích cập nhật; có 1 dòng `concept_reviews`                          |
| TC-09 | Tổng các phần trong phân rã                               | Bằng log-odds (sai lệch < 0.001)                                                                 |
| TC-10 | Xác minh đủ 7 nhóm                                         | w(k) = 0.3083; mọi nhóm hiện "đã xác nhận/đã sửa"                                        |
| TC-11 | Tab so sánh, thử bảng khác                                 | Không ghi `concept_reviews`; `current_verified` không đổi                                  |
| TC-12 | Ca mẫu u hắc tố ở Phụ lục B.4, "Dùng đáp án" 3 nhóm | GA-ECBM giữ MEL (✓); ECBM đổi sang BCC (Đúng → Sai)                                         |
| TC-13 | Thử sửa lần lượt                                          | Bước 0 = kết quả chưa sửa; bước cuối = kết quả khi xác minh đủ các nhóm đã chọn |
| TC-14 | Bác sĩ ký kết luận khác AI                               | Có hỏi xác nhận; lưu `disagrees_with_ai = true`                                             |
| TC-15 | Sau khi ký, gọi PUT `/concepts`                            | 409, ca không đổi                                                                               |
| TC-16 | Bệnh nhân gọi GET `/cases/{id}/ai`                        | 403, có dòng `permission_denied`                                                               |
| TC-17 | Bệnh nhân A mở ca của bệnh nhân B                        | 403 / 404                                                                                          |
| TC-18 | Bệnh nhân xem ca chưa ký                                   | Không thấy kết luận nháp                                                                      |
| TC-19 | Mở lại ca sau khi khởi động lại máy chủ                | Kết quả giống hệt trước (import_case)                                                        |
| TC-20 | `DEMO_MODE=false`                                            | S-14 và API-DM trả 404                                                                           |
| TC-21 | Đăng nhập sai 5 lần                                        | Khoá 15 phút với email đó từ địa chỉ IP đó; địa chỉ khác vẫn đăng nhập được                      |
| TC-22 | Trang thống kê sau 2 ca đã ký                             | Số khớp với dữ liệu trong CSDL                                                                |

### 14.3 Tiêu chí nghiệm thu (đủ để bảo vệ)

1. Chạy trọn kịch bản mục 16 không lỗi, trên một máy không có Internet.
2. TC-01 đến TC-18 đạt.
3. `check_kit.py` đạt.
4. Không có ảnh Derm7pt, checkpoint hay mật khẩu nào trong repo mã nguồn.

---

## 15. Kế hoạch làm

Làm theo thứ tự; mỗi giai đoạn xong phải chạy được.

| Giai đoạn      | Việc                                                                                            | Kết quả                                                    |
| ---------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------ |
| G1. Nền         | Dựng repo, FastAPI, CSDL, Alembic, React; đăng ký/đăng nhập; 3 vai trò; seed tài khoản | Đăng nhập được theo vai trò                           |
| G2. Ca khám     | UC-04, UC-05, tải ảnh, S-03, S-05, S-06; thông báo cơ bản                                  | Bệnh nhân gửi, bác sĩ nhận                             |
| G3. AI           | Bọc `infer.py`, UC-06, UC-07, UC-08, S-07, API-AI-01/02/04                                    | Bác sĩ sửa khái niệm, thấy cập nhật và giải thích |
| G4. Kết luận   | UC-11, UC-12, S-09                                                                               | Trọn luồng một ca                                         |
| G5. So sánh     | UC-09, UC-10, UC-15, S-08, S-10, API-AI-03/05/06, ca mẫu (UC-18, S-14)                          | Chế độ nghiên cứu                                       |
| G6. Quản trị   | UC-03, UC-14, UC-16, UC-17, S-11, S-12, S-13                                                     | Duyệt bác sĩ, thống kê, nhật ký                       |
| G7. Hoàn thiện | Test mục 14, Docker, script seed, README, tập dượt kịch bản                                | Sẵn sàng bảo vệ                                          |

**Bắt buộc cho bảo vệ:** G1–G5 và phần duyệt bác sĩ của G6. **Tuỳ chọn:** PDF, xuất CSV nhật ký, giao diện điện thoại
cho bác sĩ, email.

---

## 16. Kịch bản demo khi bảo vệ (khoảng 5–7 phút)

| Bước | Thao tác                                                                      | Nói gì                                                                                                                                                         |
| -----: | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|      1 | Quản trị duyệt `bs.cho.duyet`                                             | Hệ thống có 3 vai trò; bác sĩ phải được duyệt                                                                                                         |
|      2 | Bệnh nhân gửi yêu cầu khám (vị trí, triệu chứng, ảnh điện thoại) | Bệnh nhân chỉ gửi thông tin; ảnh điện thoại không đưa vào AI                                                                                        |
|      3 | Bác sĩ nhận ca, tải ảnh soi da (ca u hắc tố ở Phụ lục B.4)           | AI trả chẩn đoán 5 lớp và 7 khái niệm trong khoảng 1 giây                                                                                              |
|      4 | Bác sĩ xác nhận 3 khái niệm, sửa 1 khái niệm                          | Chẩn đoán, các khái niệm chưa xem và giải thích cập nhật ngay; mọi lần sửa được ghi lại                                                       |
|      5 | Mở phân rã, chỉ phần ảnh và từng khái niệm                           | Mô hình giải thích chính xác vì sao chọn lớp này thay vì lớp kia                                                                                     |
|      6 | Mở tab so sánh, "Dùng đáp án"                                            | Cùng lần sửa đúng, ECBM đổi từ đúng sang sai, GA-ECBM giữ đúng; Black-box không sửa được                                                       |
|      7 | Bấm "Thử sửa lần lượt"                                                   | Đường của từng mô hình khi sửa thêm từng khái niệm                                                                                                   |
|      8 | Mở trang tổng hợp                                                           | Trên tập test: GA-ECBM gây hại 2.1% so với ECBM 34.5%; Black-box chẩn đoán tốt nhất khi chưa sửa, nhưng không giải thích và không sửa được |
|      9 | Bác sĩ ký kết luận                                                        | Bác sĩ quyết định cuối cùng                                                                                                                               |
|     10 | Bệnh nhân đăng nhập xem kết luận                                        | Bệnh nhân chỉ thấy kết luận của bác sĩ, không thấy số liệu AI                                                                                       |
|     11 | Quản trị mở thống kê, nhật ký                                           | Thống kê độ đồng ý bác sĩ–AI theo từng khái niệm                                                                                                    |

Chuẩn bị trước: chạy seed, mở sẵn 3 cửa sổ trình duyệt (3 vai trò, dùng cửa sổ ẩn danh hoặc 3 trình duyệt), kiểm tra
`check_kit.py`, tắt Wi-Fi thử một lần.

---

## 17. Phụ lục

### A. Số liệu cho trang tổng hợp (chương Derm7pt, tập test 395 ca, trung bình ± độ lệch chuẩn 5 seed)

**A.1 Chẩn đoán khi chưa sửa khái niệm**

| Mô hình |       Accuracy |       Macro F1 |        ROC-AUC | Concept accuracy | Concept Macro F1 |
| --------- | -------------: | -------------: | -------------: | ---------------: | ---------------: |
| Black-box | 0.812 ± 0.014 | 0.745 ± 0.016 | 0.947 ± 0.004 |               — |               — |
| Joint CBM | 0.756 ± 0.012 | 0.590 ± 0.010 | 0.926 ± 0.004 |   0.547 ± 0.023 |   0.292 ± 0.027 |
| ECBM      | 0.795 ± 0.013 | 0.728 ± 0.016 | 0.932 ± 0.008 |   0.710 ± 0.016 |   0.416 ± 0.039 |
| GA-ECBM   | 0.796 ± 0.015 | 0.727 ± 0.017 | 0.946 ± 0.005 |   0.701 ± 0.006 |   0.438 ± 0.012 |

**A.2 Khi sửa khái niệm về đúng (trung bình k = 1–3; % trên toàn bộ ca test)**

| Mô hình | Accuracy (k = 1–3) | Sai → đúng (%) | Đúng → sai (%) | Thay đổi accuracy (điểm %) | Accuracy (k = 7) |
| --------- | ------------------: | ----------------: | ----------------: | -----------------------------: | ---------------: |
| Joint CBM |      0.690 ± 0.004 |        3.6 ± 0.7 |       10.2 ± 1.3 |                   −6.5 ± 1.2 |   0.565 ± 0.020 |
| ECBM      |      0.495 ± 0.058 |        4.5 ± 0.4 |       34.5 ± 6.2 |                  −30.0 ± 6.3 |   0.537 ± 0.013 |
| GA-ECBM   |      0.800 ± 0.014 |        2.5 ± 0.8 |        2.1 ± 0.9 |                    +0.4 ± 0.6 |   0.793 ± 0.022 |

**A.3 Theo số nhóm được sửa k (trung bình 5 seed)**

| k | CBM acc | ECBM acc | GA-ECBM acc | CBM đúng→sai (%) | ECBM đúng→sai (%) | GA-ECBM đúng→sai (%) |
| -: | ------: | -------: | ----------: | ------------------: | -------------------: | ----------------------: |
| 0 |   0.756 |    0.795 |       0.796 |                  — |                   — |                      — |
| 1 |   0.725 |    0.490 |       0.799 |                 6.0 |                 34.3 |                     1.3 |
| 2 |   0.690 |    0.495 |       0.800 |                10.3 |                 34.5 |                     2.1 |
| 3 |   0.657 |    0.502 |       0.803 |                14.1 |                 34.6 |                     2.8 |
| 4 |   0.627 |    0.509 |       0.804 |                17.4 |                 34.7 |                     3.8 |
| 5 |   0.601 |    0.517 |       0.804 |                20.2 |                 34.8 |                     4.9 |
| 6 |   0.580 |    0.525 |       0.799 |                22.5 |                 34.8 |                     6.3 |
| 7 |   0.565 |    0.537 |       0.793 |                24.1 |                 34.5 |                     7.9 |

**A.4 Checkpoint chạy trên web (validation 203 ca, seed 42; từ `checkpoints/MANIFEST.json`)**

| Mô hình | Accuracy | Macro F1 | ROC-AUC |
| --------- | -------: | -------: | ------: |
| GA-ECBM   |    0.768 |    0.769 |   0.919 |
| Black-box |    0.778 |    0.788 |   0.926 |
| ECBM      |    0.749 |    0.769 |   0.901 |
| Joint CBM |    0.690 |    0.602 |   0.895 |

### B. Câu chữ hiển thị

**B.1 Dải cảnh báo (mọi trang):** *"Hệ thống demo phục vụ nghiên cứu khoá luận. Kết quả AI chỉ hỗ trợ bác sĩ, không thay
thế chẩn đoán y khoa. Dữ liệu bệnh nhân là dữ liệu giả."*

**B.2 Đọc kết quả (trang tổng hợp, phải giữ ý):** *"Khi chưa sửa khái niệm, mô hình Black-box có Macro F1 cao nhất
(0.745); GA-ECBM đạt 0.727 và ROC-AUC 0.946, gần bằng. Ưu điểm của GA-ECBM là giải thích được từng quyết định và cho phép
bác sĩ sửa khái niệm an toàn: khi sửa 1–3 khái niệm về đúng, chỉ 2.1% tổng số ca test bị đổi từ đúng thành sai, so với 34.5% ở
ECBM và 10.2% ở CBM. Việc sửa khái niệm không làm GA-ECBM chẩn đoán chính xác hơn đáng kể (+0.4 điểm)."*

Không được viết: "GA-ECBM chẩn đoán tốt hơn các mô hình khác", "sửa khái niệm giúp chẩn đoán chính xác hơn".

**B.3 Câu tóm tắt phân rã (sinh theo mẫu, không dùng mô hình ngôn ngữ):**
*"GA-ECBM nghiêng về {tên target} hơn {tên rival} ({p_target}% so với {p_rival}%). Đẩy về {target} mạnh nhất:
{2 phần dương lớn nhất, dạng "tên (+giá trị)"}. Kéo về {rival}: {tối đa 2 phần âm lớn nhất}. Đã xác minh {k}/7 nhóm,
trọng số ảnh hiện là {w}."* Phần ảnh gọi là "đặc điểm trong ảnh"; nhóm đã xác minh ghi kèm trạng thái ("streaks =
irregular, đã xác minh").

**B.4 Ca mẫu nên dùng khi demo:** ca u hắc tố đầu tiên trong danh sách validation (lọc lớp MEL trong
`load_validation_cases`, lấy phần tử đầu). Với checkpoint seed 42, khi xác nhận đúng 3 nhóm pigment network, streaks và
blue-whitish veil theo đáp án, GA-ECBM vẫn đoán MEL, ECBM đổi từ MEL sang BCC. Người làm web **phải** chạy lại để xác
nhận trước khi đưa vào kịch bản.

**B.5 Trang bệnh nhân:** dùng tên tiếng Việt của lớp, không dùng mã; không có xác suất; luôn ghi tên bác sĩ và ngày ký.
Không tự sinh lời khuyên y khoa; chỉ hiện lời dặn bác sĩ đã viết.

### C. Các điểm cần chốt

1. Hạn hoàn thành web và ngày bảo vệ.
2. Web chỉ chạy trên máy khi bảo vệ, hay đưa lên mạng (nếu đưa lên: `DEMO_MODE=false`, không có ảnh Derm7pt)?
3. Tên tiếng Việt chính thức của 7 nhóm khái niệm (cột đề xuất ở mục 2 cần chốt theo khoá luận).
4. Frontend dùng React hay công nghệ người làm web quen hơn.
5. Có cần xuất PDF kết luận không.

### D. Dùng cho chương "Hệ thống" của khoá luận

Các mục sau chuyển thành hình/bảng của chương: sơ đồ khối (3.1), ma trận quyền (5.2), vòng đời ca (6.1–6.2), sơ đồ tuần
tự khi sửa khái niệm (6.4), sơ đồ quan hệ CSDL (9.1), màn hình S-07 và S-08 (ảnh chụp thật khi làm xong), kết quả kiểm
thử (14.2).
