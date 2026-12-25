# DermaXAI · Web demo GA-ECBM

Web minh hoạ cho khoá luận: bác sĩ xem gợi ý của GA-ECBM trên ảnh soi da, xác nhận hoặc sửa 7 nhóm khái niệm
của thang 7 điểm, xem chẩn đoán và phần giải thích cập nhật ngay, so sánh với ECBM, Joint CBM và Black-box, rồi ký kết luận.
Làm theo `../he_thong_web_dac_ta.md`.

> Hệ thống demo phục vụ nghiên cứu. Kết quả AI chỉ hỗ trợ bác sĩ, không thay thế chẩn đoán y khoa. Dữ liệu bệnh nhân là dữ liệu giả.

## Cài đặt (một lần)

Cần Python 3.11 trở lên và Node.js 20.19+ hoặc 22.12+. Trong thư mục `web_demo/`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r dermaxai-web/backend/requirements.txt
```

Trên Windows:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r dermaxai-web\backend\requirements.txt
```

Hai thư mục không có trong repo, tự đặt vào `web_demo/`:

- `checkpoints/`: 4 mô hình đã train và `MANIFEST.json`. Thiếu thì web vẫn mở được nhưng phần AI không chạy.
- `Derm7pt/`: tự tải theo `../LINK_TAI_DERM7PT.txt`. Cần cho ca mẫu.

## Chạy

| | Windows (PowerShell) | macOS, Linux |
|---|---|---|
| Lần đầu: build giao diện, tạo tài khoản và ca mẫu, chạy máy chủ | `.\run.ps1 -Seed` | `./run.sh --seed` |
| Các lần sau | `.\run.ps1` | `./run.sh` |
| Sau khi kéo code mới: build lại giao diện rồi chạy | `.\run.ps1 -Build` | `./run.sh --build` |

Tuỳ chọn seed **xoá CSDL demo cũ** trước khi tạo lại.

Mở http://127.0.0.1:8000. Mật khẩu chung của các tài khoản demo nằm ở `storage/seed_accounts.txt`
(sinh ngẫu nhiên, hoặc đặt trước bằng biến môi trường `SEED_PASSWORD`).

| Tài khoản | Vai trò |
|---|---|
| admin@demo.local | Quản trị |
| bs.an@demo.local, bs.binh@demo.local | Bác sĩ |
| bs.cho.duyet@demo.local | Bác sĩ chờ duyệt |
| bn.mot / bn.hai / bn.ba @demo.local | Bệnh nhân giả |

Script tự tìm Python ở `web_demo/.venv` và Derm7pt ở `web_demo/Derm7pt` hoặc `Derm7pt/` ở gốc repo. Muốn chỉ định:
`.\run.ps1 -Python C:\...\python.exe -Derm7pt D:\Derm7pt` hoặc `./run.sh --python ... --derm7pt ...`.

## Cấu trúc

```
backend/   FastAPI + SQLAlchemy + SQLite. app/ai_service.py gọi DermDemo của ../infer.py
  tests/   pytest: TC-01..TC-22 với AI giả; test_real_ai.py chạy TC-12 với mô hình thật
frontend/  React 19 + TypeScript + Vite, không dùng thư viện giao diện
storage/   CSDL, ảnh tải lên, khoá JWT, mật khẩu demo (không đưa lên repo)
```

## Kiểm thử

```bash
source ../.venv/bin/activate                    # trong dermaxai-web/; Windows: ..\.venv\Scripts\activate
cd backend
python -m pytest tests                          # 57 test với AI giả, khoảng một phút
```

TC-12 chạy với mô hình thật, cần `checkpoints/` và Derm7pt:

```bash
REAL_AI=1 DERM7PT_DIR=/duong/dan/Derm7pt python -m pytest tests/test_real_ai.py
# Windows: $env:REAL_AI="1"; $env:DERM7PT_DIR="D:\Derm7pt"; python -m pytest tests/test_real_ai.py
```

## Biến môi trường chính

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DEMO_MODE` | `true` | `false` khi đưa lên mạng: tắt trang ca mẫu Derm7pt và ẩn mọi ca mẫu đã tạo, kể cả ảnh (trả 404) |
| `SHOW_RESET_LINK` | `false` | `true`: trang Quên mật khẩu hiện luôn liên kết đặt lại, chỉ để tự thử trên máy. Mặc định liên kết chỉ nằm trong nhật ký máy chủ. Không có tác dụng khi `DEMO_MODE=false` |
| `DERM7PT_DIR` | `../Derm7pt` | Bản Derm7pt tự tải, chỉ dùng cho ca mẫu |
| `AI_DEVICE` | tự chọn | `cuda` hoặc `cpu` |
| `AI_FAKE` | `false` | AI giả để chạy test, không cần checkpoint |
| `JWT_SECRET` | sinh ngẫu nhiên vào `storage/.jwt_secret` | Khoá ký token |
| `DATABASE_URL` | `sqlite:///storage/dermaxai.db` | CSDL |

## Lưu ý bảo mật

- Không đưa ảnh Derm7pt, thư mục `checkpoints/` hay `storage/` lên GitHub hoặc web công khai.
- `DEMO_MODE=false` ẩn ca mẫu nhưng tệp ảnh vẫn nằm trong `storage/images/`. Máy chủ công khai nên trỏ `STORAGE_DIR` tới một
  thư mục mới, chưa từng tạo ca mẫu.
- Bệnh nhân không bao giờ thấy dữ liệu AI (xác suất, khái niệm, gợi ý); chỉ thấy kết luận bác sĩ đã ký.
- Mọi lần sửa khái niệm, ký kết luận và truy cập bị từ chối đều ghi vào nhật ký.
