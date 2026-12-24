# DermaXAI · Web demo GA-ECBM

Web minh hoạ cho khoá luận: bác sĩ xem gợi ý của GA-ECBM trên ảnh soi da, xác nhận hoặc sửa 7 nhóm khái niệm
của thang 7 điểm, xem chẩn đoán và phần giải thích cập nhật ngay, so sánh với ECBM, Joint CBM và Black-box, rồi ký kết luận.
Làm theo `../he_thong_web_dac_ta.md`.

> Hệ thống demo phục vụ nghiên cứu. Kết quả AI chỉ hỗ trợ bác sĩ, không thay thế chẩn đoán y khoa. Dữ liệu bệnh nhân là dữ liệu giả.

## Chạy nhanh (Windows)

```powershell
.\run.ps1 -Seed      # lần đầu: build giao diện, tạo tài khoản + ca mẫu, chạy máy chủ
.\run.ps1            # các lần sau
```

Mở http://127.0.0.1:8000. Mật khẩu chung của các tài khoản demo nằm ở `storage/seed_accounts.txt`
(sinh ngẫu nhiên, hoặc đặt trước bằng biến môi trường `SEED_PASSWORD`).

| Tài khoản | Vai trò |
|---|---|
| admin@demo.local | Quản trị |
| bs.an@demo.local, bs.binh@demo.local | Bác sĩ |
| bs.cho.duyet@demo.local | Bác sĩ chờ duyệt |
| bn.mot / bn.hai / bn.ba @demo.local | Bệnh nhân giả |

`run.ps1` tự tìm Python ở `../../train AI/.venv` (cần torch + numpy < 2) và Derm7pt ở `../Derm7pt` hoặc `../../KLTN/Derm7pt`.
Có thể chỉ định: `.\run.ps1 -Python C:\...\python.exe -Derm7pt D:\Derm7pt`.

## Cấu trúc

```
backend/   FastAPI + SQLAlchemy + SQLite. app/ai_service.py gọi DermDemo của ../infer.py
  tests/   pytest: TC-01..TC-22 với AI giả; test_real_ai.py chạy TC-12 với mô hình thật
frontend/  React 19 + TypeScript + Vite, không dùng thư viện giao diện
storage/   CSDL, ảnh tải lên, khoá JWT, mật khẩu demo (không đưa lên repo)
```

## Kiểm thử

```powershell
cd backend
& "..\..\..\train AI\.venv\Scripts\python.exe" -m pytest tests          # 21 test, AI giả, ~25 giây
$env:REAL_AI="1"; $env:DERM7PT_DIR="...\KLTN\Derm7pt"
& "..\..\..\train AI\.venv\Scripts\python.exe" -m pytest tests/test_real_ai.py   # TC-12, mô hình thật
```

## Biến môi trường chính

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DEMO_MODE` | `true` | `false` khi đưa lên mạng: tắt ca mẫu Derm7pt (trang và API trả 404) |
| `DERM7PT_DIR` | `../Derm7pt` | Bản Derm7pt tự tải, chỉ dùng cho ca mẫu |
| `AI_DEVICE` | tự chọn | `cuda` hoặc `cpu` |
| `AI_FAKE` | `false` | AI giả để chạy test, không cần checkpoint |
| `JWT_SECRET` | sinh ngẫu nhiên vào `storage/.jwt_secret` | Khoá ký token |
| `DATABASE_URL` | `sqlite:///storage/dermaxai.db` | CSDL |

## Lưu ý bảo mật

- Không đưa ảnh Derm7pt, thư mục `checkpoints/` hay `storage/` lên GitHub hoặc web công khai.
- Bệnh nhân không bao giờ thấy dữ liệu AI (xác suất, khái niệm, gợi ý); chỉ thấy kết luận bác sĩ đã ký.
- Mọi lần sửa khái niệm, ký kết luận và truy cập bị từ chối đều ghi vào nhật ký.
