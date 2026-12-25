"""Hồ sơ bệnh án: quyền theo vai trò, tạo cho bệnh nhân có sẵn / bệnh nhân mới, sửa, xuất Word / Excel, tìm nhanh."""
import io
import zipfile

from conftest import create_case, make_admin, register_doctor, register_patient

API = "/api/v1"


def me(client, h):
    return client.get(f"{API}/auth/me", headers=h).json()


def test_doctor_creates_record_only_for_own_patients(client):
    p, _ = register_patient(client)
    d, _ = register_doctor(client)
    other, _ = register_doctor(client)
    pid = me(client, p)["id"]
    cid = create_case(client, p)["id"]
    client.post(f"{API}/cases/{cid}/claim", headers=d)
    assert client.post(f"{API}/records", headers=other, json={"patient_id": pid}).status_code == 403
    assert pid in [c["id"] for c in client.get(f"{API}/records/candidates", headers=d).json()]
    r = client.post(f"{API}/records", headers=d, json={"patient_id": pid, "data": {
        "chief_complaint": "Nốt ruồi to ra", "skin_type": "III", "abcde_a": True, "lesion_size": "7", "icd10": "D22"}})
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["record_no"].startswith("BA-") and rec["data"]["lesion_size"] == 7.0 and rec["cases"][0]["id"] == cid
    assert client.post(f"{API}/records", headers=d, json={"patient_id": pid}).status_code == 409
    assert client.get(f"{API}/records/{rec['id']}", headers=other).status_code == 403
    # bệnh nhân xem được hồ sơ của mình, không sửa được
    mine = client.get(f"{API}/records/mine", headers=p).json()
    assert mine["id"] == rec["id"] and mine["can_edit"] is False
    assert client.put(f"{API}/records/{rec['id']}", headers=p, json={"data": {}}).status_code == 403


def test_invalid_values_rejected(client):
    admin = make_admin(client)
    r = client.post(f"{API}/records", headers=admin, json={"new_patient": {"full_name": "Khách vãng lai"},
                                                          "data": {"skin_type": "IX"}})
    assert r.status_code == 422


def test_walk_in_patient_update_export_delete(client):
    admin = make_admin(client)
    r = client.post(f"{API}/records", headers=admin, json={
        "new_patient": {"full_name": "Nguyễn Thị Khám (giả)", "sex": "female", "date_of_birth": "1980-05-02"},
        "data": {"chief_complaint": "Mảng sẫm màu ở lưng", "follow_up_date": "2027-01-15"}})
    assert r.status_code == 201, r.text
    rid = r.json()["id"]
    assert r.json()["patient"]["email"] is None
    up = client.put(f"{API}/records/{rid}", headers=admin, json={"data": {"dx_final": "Dày sừng tiết bã", "icd10": "L82"},
                                                               "patient": {"full_name": "Nguyễn Thị Khám (giả)", "phone": "0900000001"}})
    assert up.json()["data"] == {"dx_final": "Dày sừng tiết bã", "icd10": "L82"}
    assert up.json()["patient"]["phone"] == "0900000001"
    for fmt, part in (("docx", "word/document.xml"), ("xlsx", "xl/worksheets/sheet1.xml")):
        f = client.get(f"{API}/records/{rid}/export", headers=admin, params={"format": fmt})
        assert f.status_code == 200 and "attachment" in f.headers["content-disposition"]
        z = zipfile.ZipFile(io.BytesIO(f.content))
        assert z.testzip() is None and "Dày sừng tiết bã" in z.read(part).decode("utf-8")
    en = client.get(f"{API}/records/{rid}/export", headers=admin, params={"format": "docx", "lang": "en"})
    assert "DERMATOLOGY OUTPATIENT RECORD" in zipfile.ZipFile(io.BytesIO(en.content)).read("word/document.xml").decode()
    lst = client.get(f"{API}/records/export", headers=admin)
    assert lst.status_code == 200 and zipfile.ZipFile(io.BytesIO(lst.content)).testzip() is None
    assert client.get(f"{API}/search", headers=admin, params={"q": "Khám (giả)"}).json()["records"][0]["id"] == rid
    assert client.delete(f"{API}/records/{rid}", headers=admin).status_code == 200


def test_case_export_permissions(client):
    p, _ = register_patient(client)
    d, _ = register_doctor(client)
    assert client.get(f"{API}/export/cases", headers=p).status_code == 403
    f = client.get(f"{API}/export/cases", headers=d)
    assert f.status_code == 200 and zipfile.ZipFile(io.BytesIO(f.content)).testzip() is None
    # File ghi chữ hiển thị, không ghi mã nội bộ của trạng thái và vị trí.
    cid = create_case(client, p)["id"]
    client.post(f"{API}/cases/{cid}/claim", headers=d)
    for lang, seen in (("vi", ("Đã tiếp nhận", "Chi trên")), ("en", ("Accepted", "Upper limb"))):
        f = client.get(f"{API}/export/cases", headers=d, params={"lang": lang})
        z = zipfile.ZipFile(io.BytesIO(f.content))
        text = "".join(z.read(n).decode() for n in z.namelist() if n.endswith(".xml"))
        assert all(x in text for x in seen) and "upper_limb" not in text and "assigned" not in text


def test_exports_use_local_time(client):
    """Ca gửi và ký lúc 00:30 (giờ máy) phải mang ngày hôm nay trong tệp xuất, dù theo UTC ở Việt Nam vẫn là hôm qua."""
    from datetime import datetime, time, timezone

    from app.db import SessionLocal
    from app.models import Case, PatientRecord, Report
    p, _ = register_patient(client)
    d, _ = register_doctor(client)
    cid = create_case(client, p)["id"]
    client.post(f"{API}/cases/{cid}/claim", headers=d)
    rid = client.post(f"{API}/records", headers=d, json={"patient_id": me(client, p)["id"], "data": {}}).json()["id"]
    today = datetime.now().date()
    stamp = datetime.combine(today, time(0, 30)).astimezone(timezone.utc).replace(tzinfo=None)
    with SessionLocal() as db:
        db.get(Case, cid).created_at = stamp
        db.add(Report(case_id=cid, doctor_id=me(client, d)["id"], status="signed", final_diagnosis="NEV", signed_at=stamp))
        db.get(PatientRecord, rid).updated_at = stamp
        db.commit()
    texts = []
    for url, params in (("/export/cases", {}), (f"/records/{rid}/export", {"format": "docx"}), (f"/records/{rid}/export", {"format": "xlsx"}), ("/records/export", {})):
        z = zipfile.ZipFile(io.BytesIO(client.get(API + url, headers=d, params=params).content))
        texts.append("".join(z.read(n).decode() for n in z.namelist() if n.endswith(".xml") and "docProps" not in n))
    cases, docx, xlsx, records = texts
    assert f"{today} 00:30" in cases and cases.count(str(today)) == 2                     # ngày gửi và ngày ký
    assert f"{today} 00:30" in docx and docx.count(str(today)) == 3 and "UTC" not in docx  # ngày gửi, ngày ký, lần sửa cuối
    assert xlsx.count(str(today)) == 2 and f"{today} 00:30" in records


def test_dashboard_per_role(client):
    p, _ = register_patient(client)
    d, _ = register_doctor(client)
    admin = make_admin(client)
    cid = create_case(client, p)["id"]
    client.post(f"{API}/cases/{cid}/claim", headers=d)
    for h, role in ((p, "patient"), (d, "doctor"), (admin, "admin")):
        r = client.get(f"{API}/dashboard", headers=h)
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["role"] == role and len(j["series"]["created"]) == 14
    assert "pool" not in client.get(f"{API}/dashboard", headers=p).json()
    assert client.get(f"{API}/dashboard", headers=d).json()["active"] == 1
    assert "users" in client.get(f"{API}/dashboard", headers=admin).json()


def test_follow_up_names_the_other_side(client):
    """Lịch tái khám: bác sĩ thấy tên bệnh nhân, bệnh nhân thấy tên bác sĩ (không lặp mã ca hai lần)."""
    from datetime import date, timedelta

    from app.db import SessionLocal
    from app.models import Report
    p, _ = register_patient(client)
    d, _ = register_doctor(client)
    cid = create_case(client, p)["id"]
    client.post(f"{API}/cases/{cid}/claim", headers=d)
    with SessionLocal() as db:
        db.add(Report(case_id=cid, doctor_id=me(client, d)["id"], status="signed", follow_up_date=date.today() + timedelta(days=3)))
        db.commit()
    for viewer, other in ((p, d), (d, p)):
        row = client.get(f"{API}/dashboard", headers=viewer).json()["agenda"][0]
        assert row["title"] == me(client, other)["full_name"] and row["sub"] != row["title"]
