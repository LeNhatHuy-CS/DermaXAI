"""Kiểm thử API theo bảng TC-01..TC-22 của đặc tả (AI giả, AI_FAKE=true).

TC-12 (ca mẫu Phụ lục B.4) cần mô hình thật: xem test_real_ai.py.
"""
import uuid

from conftest import create_case, jpeg, make_admin, register_doctor, register_patient, upload

API = "/api/v1"


def analyzed_case(client):
    """Bệnh nhân tạo ca, bác sĩ nhận và tải ảnh soi da -> (patient, doctor, case_id)."""
    p, _ = register_patient(client)
    d, _ = register_doctor(client)
    cid = create_case(client, p)["id"]
    assert client.post(f"{API}/cases/{cid}/claim", headers=d).status_code == 200
    r = upload(client, d, cid)
    assert r.status_code == 201, r.text
    return p, d, cid


def first_state(client, d, cid, group, other_than_ai=True):
    ai = client.get(f"{API}/cases/{cid}/ai", headers=d).json()
    from app.ai_service import CONCEPT_STATES
    pred = ai["initial_results"]["ga_ecbm"]["concepts"][group]["prediction"]
    if not other_than_ai:
        return pred
    return next(s for s in CONCEPT_STATES[group] if s != pred)


def test_TC01_patient_register_login(client):
    h, _ = register_patient(client)
    me = client.get(f"{API}/auth/me", headers=h).json()
    assert me["role"] == "patient"


def test_TC02_pending_doctor_cannot_login(client):
    email = f"d-{uuid.uuid4().hex}@example.test"
    r = client.post(f"{API}/auth/register-doctor", json={"email": email, "password": "password123", "full_name": "D",
                                                         "license_no": "L", "specialty": "S", "workplace": "W"})
    assert r.status_code == 201
    r = client.post(f"{API}/auth/login", json={"email": email, "password": "password123"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "ACCOUNT_PENDING"


def test_TC03_approved_doctor_login(client):
    h, _ = register_doctor(client)
    assert client.get(f"{API}/auth/me", headers=h).json()["role"] == "doctor"


def test_TC04_patient_case_with_clinical_images_no_ai(client):
    p, _ = register_patient(client)
    c = create_case(client, p)
    assert c["status"] == "pending"
    r = upload(client, p, c["id"], typ="clinical")
    assert r.status_code == 201, r.text
    # bệnh nhân không được tải ảnh soi da, và AI không chạy trên ảnh lâm sàng
    assert upload(client, p, c["id"], typ="dermoscopy").status_code == 403
    d, _ = register_doctor(client)
    assert client.get(f"{API}/cases/{c['id']}", headers=d).json()["status"] == "pending"


def test_TC05_two_doctors_claim_same_case(client):
    p, _ = register_patient(client)
    d1, _ = register_doctor(client)
    d2, _ = register_doctor(client)
    cid = create_case(client, p)["id"]
    codes = [client.post(f"{API}/cases/{cid}/claim", headers=h).status_code for h in (d1, d2)]
    assert sorted(codes) == [200, 409]


def test_TC06_dermoscopy_upload_runs_ai(client):
    _, d, cid = analyzed_case(client)
    case = client.get(f"{API}/cases/{cid}", headers=d).json()
    assert case["status"] == "analyzed"
    ai = client.get(f"{API}/cases/{cid}/ai", headers=d).json()
    assert set(ai["results"]) == {"ga_ecbm", "blackbox", "ecbm", "cbm"}


def test_TC07_bad_files_rejected(client):
    p, _ = register_patient(client)
    d, _ = register_doctor(client)
    cid = create_case(client, p)["id"]
    client.post(f"{API}/cases/{cid}/claim", headers=d)
    r = upload(client, d, cid, data=b"not an image at all", name="x.jpg")
    assert r.status_code == 422
    big = b"\xff\xd8" + b"0" * (10 * 1024 * 1024 + 10)
    assert upload(client, d, cid, data=big).status_code == 413
    assert upload(client, d, cid, data=jpeg((100, 100))).status_code == 422   # cạnh ngắn < 224
    assert client.get(f"{API}/cases/{cid}", headers=d).json()["status"] == "assigned"


def test_TC08_one_concept_change(client):
    _, d, cid = analyzed_case(client)
    state = first_state(client, d, cid, "pigment_network")
    r = client.put(f"{API}/cases/{cid}/concepts", headers=d, json={"verified": {"pigment_network": state}})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["case_status"] == "reviewing"
    assert out["results"]["ga_ecbm"]["concepts"]["pigment_network"]["verified"] is True
    assert len(out["changes_logged"]) == 1 and out["changes_logged"][0]["action"] == "correct"
    assert len(out["history"]) == 1


def test_TC09_decomposition_sums_to_log_odds(client):
    _, d, cid = analyzed_case(client)
    for verified in ({}, {"streaks": first_state(client, d, cid, "streaks")}):
        ex = client.post(f"{API}/cases/{cid}/ai/explain", headers=d, json={"verified": verified}).json()
        assert abs(sum(t["value"] for t in ex["terms"]) - ex["log_odds"]) < 1e-3


def test_TC10_all_seven_groups(client):
    from app.ai_service import CONCEPT_NAMES
    _, d, cid = analyzed_case(client)
    verified = {g: first_state(client, d, cid, g, other_than_ai=False) for g in CONCEPT_NAMES}
    out = client.put(f"{API}/cases/{cid}/concepts", headers=d, json={"verified": verified}).json()
    ga = out["results"]["ga_ecbm"]
    assert abs(ga["image_weight_w_k"] - 0.3083) < 1e-3
    assert all(c["verified"] for c in ga["concepts"].values())
    assert {c["action"] for c in out["changes_logged"]} == {"confirm"}


def test_TC11_preview_does_not_save(client):
    _, d, cid = analyzed_case(client)
    state = first_state(client, d, cid, "dots_and_globules")
    r = client.post(f"{API}/cases/{cid}/ai/preview", headers=d, json={"verified": {"dots_and_globules": state}})
    assert r.status_code == 200
    ai = client.get(f"{API}/cases/{cid}/ai", headers=d).json()
    assert ai["current_verified"] == {} and ai["history"] == []
    assert ai["case_status"] == "analyzed"


def test_TC13_sweep(client):
    from app.ai_service import CONCEPT_NAMES
    _, d, cid = analyzed_case(client)
    states = {g: first_state(client, d, cid, g) for g in CONCEPT_NAMES[:3]}
    sw = client.post(f"{API}/cases/{cid}/ai/sweep", headers=d, json={"states": states, "target": "MEL"}).json()
    assert [s["k"] for s in sw["steps"]] == [0, 1, 2, 3]
    ai = client.get(f"{API}/cases/{cid}/ai", headers=d).json()
    assert sw["steps"][0]["models"]["ga_ecbm"]["prediction"] == ai["initial_results"]["ga_ecbm"]["prediction"]
    full = client.post(f"{API}/cases/{cid}/ai/preview", headers=d, json={"verified": states}).json()["results"]
    for m in ("ga_ecbm", "blackbox", "ecbm", "cbm"):
        assert abs(sw["steps"][-1]["models"][m]["p_target"] - full[m]["probabilities"]["MEL"]) < 1e-6


def sign(client, d, cid, dx):
    return client.post(f"{API}/cases/{cid}/report/sign", headers=d,
                       json={"final_diagnosis": dx, "description": "Mô tả", "recommendation": "Theo dõi"})


def test_TC14_sign_disagreeing_with_ai(client):
    _, d, cid = analyzed_case(client)
    ai_dx = client.get(f"{API}/cases/{cid}/ai", headers=d).json()["results"]["ga_ecbm"]["prediction"]
    other = next(c for c in ("BCC", "NEV", "MEL", "MISC", "SK") if c != ai_dx)
    r = sign(client, d, cid, other)
    assert r.status_code == 200, r.text
    assert r.json()["disagrees_with_ai"] is True


def test_TC15_locked_after_sign(client):
    _, d, cid = analyzed_case(client)
    ai_dx = client.get(f"{API}/cases/{cid}/ai", headers=d).json()["results"]["ga_ecbm"]["prediction"]
    assert sign(client, d, cid, ai_dx).status_code == 200
    r = client.put(f"{API}/cases/{cid}/concepts", headers=d,
                   json={"verified": {"streaks": first_state(client, d, cid, "streaks")}})
    assert r.status_code == 409
    ai = client.get(f"{API}/cases/{cid}/ai", headers=d).json()
    assert ai["current_verified"] == {} and ai["case_status"] == "finalized"


def test_TC16_patient_cannot_read_ai(client):
    p, _, cid = analyzed_case(client)
    assert client.get(f"{API}/cases/{cid}/ai", headers=p).status_code == 403
    admin = make_admin(client)
    logs = client.get(f"{API}/admin/audit-logs", headers=admin, params={"action": "permission_denied"}).json()
    assert any(row["target_id"] == cid for row in logs["items"])


def test_TC17_patient_cannot_open_other_case(client):
    a, _ = register_patient(client)
    b, _ = register_patient(client)
    cid = create_case(client, a)["id"]
    assert client.get(f"{API}/cases/{cid}", headers=b).status_code in (403, 404)


def test_TC18_patient_sees_no_draft_or_ai(client):
    p, d, cid = analyzed_case(client)
    client.put(f"{API}/cases/{cid}/report", headers=d, json={"final_diagnosis": "NEV", "description": "nháp"})
    case = client.get(f"{API}/cases/{cid}", headers=p).json()
    assert case.get("report") is None
    assert "ai_suggestion" not in case or case["ai_suggestion"] is None
    assert client.get(f"{API}/cases/{cid}/report", headers=p).json() is None
    assert sign(client, d, cid, "NEV").status_code == 200
    rep = client.get(f"{API}/cases/{cid}", headers=p).json()["report"]
    assert rep["final_diagnosis"] == "NEV"
    assert not any(k.startswith("ai_") for k in rep)          # bệnh nhân không thấy dữ liệu AI


def test_TC19_same_result_after_restart(client):
    from app.ai_service import ai
    _, d, cid = analyzed_case(client)
    verified = {"pigment_network": first_state(client, d, cid, "pigment_network")}
    before = client.post(f"{API}/cases/{cid}/ai/preview", headers=d, json={"verified": verified}).json()
    ai.cases.clear()                                          # như khởi động lại: import_case từ CSDL
    after = client.post(f"{API}/cases/{cid}/ai/preview", headers=d, json={"verified": verified}).json()
    for m in before["results"]:
        for c, p in before["results"][m]["probabilities"].items():
            assert abs(p - after["results"][m]["probabilities"][c]) < 1e-9


def test_TC20_demo_mode_off(client, monkeypatch):
    from app import config
    d, _ = register_doctor(client)
    monkeypatch.setattr(config, "DEMO_MODE", False)
    assert client.get(f"{API}/demo/cases", headers=d).status_code == 404
    assert client.post(f"{API}/demo/cases/1", headers=d, json={}).status_code == 404


def test_TC21_login_lockout(client):
    _, email = register_patient(client)
    for _ in range(5):
        assert client.post(f"{API}/auth/login", json={"email": email, "password": "wrong-pass"}).status_code == 401
    r = client.post(f"{API}/auth/login", json={"email": email, "password": "password123"})
    assert r.status_code == 429 and r.json()["error"]["code"] == "LOGIN_LOCKED"


def test_TC22_stats_match_database(client):
    from app.db import SessionLocal
    from app.models import Report
    d, _ = register_doctor(client)
    for dx in ("NEV", "BCC"):
        p, _ = register_patient(client)
        cid = create_case(client, p)["id"]
        client.post(f"{API}/cases/{cid}/claim", headers=d)
        assert upload(client, d, cid).status_code == 201
        assert sign(client, d, cid, dx).status_code == 200
    me = client.get(f"{API}/auth/me", headers=d).json()
    stats = client.get(f"{API}/stats/agreement", headers=d).json()
    with SessionLocal() as db:
        signed = db.query(Report).filter_by(doctor_id=me["id"], status="signed").count()
    assert signed == 2
    assert stats["finalized"] == signed
