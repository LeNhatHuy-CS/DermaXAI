"""Tạo dữ liệu demo (mục 13 của đặc tả): tài khoản, 3 ca chờ, 5 ca mẫu Derm7pt (mỗi lớp 1 ca), 2 ca đã kết luận.

Chạy:  python scripts/seed_demo.py [--reset]
Mật khẩu: đặt biến môi trường SEED_PASSWORD; không đặt thì sinh ngẫu nhiên và ghi vào storage/seed_accounts.txt
(file này không được commit). Mọi thao tác đi qua API thật nên nhật ký, thông báo và kết quả AI đều đúng như khi dùng web.
"""
import argparse
import os
import secrets
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="xoá CSDL và ảnh đã lưu trước khi tạo")
    args = parser.parse_args()

    db_file = config.STORAGE_DIR / "dermaxai.db"
    if args.reset:
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_file) + suffix).unlink(missing_ok=True)
        shutil.rmtree(config.IMAGE_DIR, ignore_errors=True)

    from fastapi.testclient import TestClient
    from sqlalchemy import select

    from app.db import SessionLocal, init_db
    from app.main import app
    from app.models import DoctorProfile, PatientProfile, User
    from app.security import hash_password

    init_db()
    password = os.environ.get("SEED_PASSWORD") or f"{secrets.token_urlsafe(8)}{secrets.randbelow(90) + 10}"
    with SessionLocal() as db:
        if db.scalar(select(User).limit(1)):
            print("CSDL đã có dữ liệu. Dùng --reset để tạo lại từ đầu.")
            return
        accounts = [
            ("admin@demo.local", "Quản trị hệ thống", "admin", "active", None),
            ("bs.an@demo.local", "BS. Trần Minh An", "doctor", "active", ("CCHN-001234", "Da liễu", "Phòng khám Da liễu A")),
            ("bs.binh@demo.local", "BS. Lê Thu Bình", "doctor", "active", ("CCHN-004321", "Da liễu", "Bệnh viện B")),
            ("bs.cho.duyet@demo.local", "BS. Phạm Chờ Duyệt", "doctor", "pending", ("CCHN-009999", "Da liễu", "Phòng khám C")),
            ("bn.mot@demo.local", "Nguyễn Văn Một (giả)", "patient", "active", ("1980-03-12", "male", "Không")),
            ("bn.hai@demo.local", "Trần Thị Hai (giả)", "patient", "active", ("1992-07-25", "female", "Dị ứng penicillin")),
            ("bn.ba@demo.local", "Lê Văn Ba (giả)", "patient", "active", ("1975-11-02", "male", "Tăng huyết áp")),
        ]
        from datetime import date
        for email, name, role, status, extra in accounts:
            user = User(email=email, password_hash=hash_password(password), full_name=name, role=role, status=status)
            db.add(user)
            db.flush()
            if role == "doctor":
                db.add(DoctorProfile(user_id=user.id, license_no=extra[0], specialty=extra[1], workplace=extra[2]))
            if role == "patient":
                db.add(PatientProfile(user_id=user.id, date_of_birth=date.fromisoformat(extra[0]), sex=extra[1],
                                      medical_history=extra[2], is_fake=True))
        db.commit()

    lines = [f"Mật khẩu chung cho mọi tài khoản demo: {password}", ""] + [f"{a[0]:28s} {a[2]:8s} {a[3]}" for a in accounts]
    out_file = config.STORAGE_DIR / "seed_accounts.txt"
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with TestClient(app) as client:
        def login(email):
            r = client.post("/api/v1/auth/login", json={"email": email, "password": password})
            r.raise_for_status()
            return {"Authorization": f"Bearer {r.json()['access_token']}"}

        def ok(r):
            if r.status_code >= 400:
                raise SystemExit(f"Lỗi {r.status_code}: {r.text}")
            return r.json()

        p1, p2, p3 = login("bn.mot@demo.local"), login("bn.hai@demo.local"), login("bn.ba@demo.local")
        an, binh = login("bs.an@demo.local"), login("bs.binh@demo.local")

        pending = [
            (p1, {"lesion_location": "trunk", "duration_text": "6 tháng", "symptoms": ["color_change", "size_change"],
                  "patient_note": "Nốt ở lưng to dần, màu sẫm hơn."}),
            (p2, {"lesion_location": "upper_limb", "duration_text": "1 năm", "symptoms": ["itching"],
                  "patient_note": "Nốt ở cánh tay, thỉnh thoảng ngứa."}),
            (p3, {"lesion_location": "head_neck", "duration_text": "3 tháng", "symptoms": ["bleeding"],
                  "patient_note": "Nốt ở cổ, chảy máu khi cạo râu."}),
        ]
        for headers, body in pending:
            ok(client.post("/api/v1/cases", json=body, headers=headers))

        health = ok(client.get("/api/v1/health"))
        if not health["ai_ready"] or not config.DEMO_MODE:
            print("Bỏ qua ca mẫu: AI chưa nạp hoặc DEMO_MODE=false.", health.get("ai_error"))
        else:
            demo = ok(client.get("/api/v1/demo/cases", headers=an))["items"]
            patients = ok(client.get("/api/v1/demo/patients", headers=an))
            chosen = []
            for label in ("MEL", "NEV", "BCC", "SK", "MISC"):
                pick = next((c for c in demo if c["label"] == label and (label != "MEL" or c["suggested"])), None)
                if pick:
                    chosen.append(pick)
            created = []
            for i, item in enumerate(chosen):
                headers = an if i % 2 == 0 else binh
                case = ok(client.post(f"/api/v1/demo/cases/{item['source_index']}",
                                      json={"patient_id": patients[i % len(patients)]["id"]}, headers=headers))
                created.append((case, item, headers))
                print(f"Ca mẫu {case['code']}: {item['label']} (source_index {item['source_index']})")

            # 2 ca đã kết luận cho trang thống kê: dùng ca NEV và SK, xác minh 3 nhóm theo đáp án rồi ký.
            for case, item, headers in created:
                if item["label"] not in ("NEV", "SK"):
                    continue
                groups = ["pigment_network", "dots_and_globules", "vascular_structures"]
                verified = {g: item["concepts"][g] for g in groups}
                after = ok(client.put(f"/api/v1/cases/{case['id']}/concepts", json={"verified": verified},
                                      headers=headers))
                diagnosis = item["label"]
                ok(client.post(f"/api/v1/cases/{case['id']}/report/sign", headers=headers, json={
                    "final_diagnosis": diagnosis,
                    "description": "Ca mẫu để minh hoạ thống kê. Kết luận theo đáp án của bộ dữ liệu.",
                    "recommendation": "Theo dõi định kỳ, tái khám khi tổn thương thay đổi."}))
                print(f"Đã ký {case['code']}: bác sĩ {diagnosis}, GA-ECBM sau sửa {after['results']['ga_ecbm']['prediction']}")

    print(f"\nĐã tạo dữ liệu demo. Tài khoản và mật khẩu: {out_file}")


if __name__ == "__main__":
    main()
