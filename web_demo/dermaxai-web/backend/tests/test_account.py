"""Tài khoản: quên mật khẩu, đổi mật khẩu, đăng xuất mọi thiết bị, ảnh đại diện, cài đặt, xoá; quản trị CRUD."""
from conftest import bad_images, create_case, jpeg, make_admin, register_doctor, register_patient

API = "/api/v1"


def login(client, email, password="password123", **extra):
    return client.post(f"{API}/auth/login", json={"email": email, "password": password, **extra})


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_password_policy(client):
    r = client.post(f"{API}/auth/register", json={"email": "weak@example.test", "password": "onlyletters",
                                                  "full_name": "Weak"})
    assert r.status_code == 422


def test_reset_link_never_leaves_the_server_by_default(client, monkeypatch):
    """Người lạ nhập email của người khác không được nhận liên kết (nếu không sẽ chiếm được cả tài khoản quản trị)."""
    from app import config
    _, email = register_patient(client)
    known = client.post(f"{API}/auth/forgot-password", json={"email": email}).json()
    unknown = client.post(f"{API}/auth/forgot-password", json={"email": "nobody@example.test"}).json()
    assert known == unknown and set(known) == {"message"}
    # web công khai: dù bật nhầm SHOW_RESET_LINK cũng không trả liên kết
    monkeypatch.setattr(config, "SHOW_RESET_LINK", True)
    monkeypatch.setattr(config, "DEMO_MODE", False)
    assert set(client.post(f"{API}/auth/forgot-password", json={"email": email}).json()) == {"message"}


def test_forgot_and_reset_password(client, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "SHOW_RESET_LINK", True)
    _, email = register_patient(client)
    r = client.post(f"{API}/auth/forgot-password", json={"email": email})
    assert r.status_code == 200
    token = r.json()["demo_reset_url"].split("token=")[1]
    # email không tồn tại: cùng câu trả lời, không có liên kết
    other = client.post(f"{API}/auth/forgot-password", json={"email": "nobody@example.test"}).json()
    assert other["message"] == r.json()["message"] and "demo_reset_url" not in other
    assert client.get(f"{API}/auth/reset-password/{token}").status_code == 200
    assert client.post(f"{API}/auth/reset-password", json={"token": token, "new_password": "newpass456"}).status_code == 200
    assert login(client, email).status_code == 401
    assert login(client, email, "newpass456").status_code == 200
    # dùng lại mã: bị từ chối
    assert client.post(f"{API}/auth/reset-password", json={"token": token, "new_password": "again789x"}).status_code == 400


def test_change_password_revokes_other_sessions(client):
    h, email = register_patient(client)
    other = bearer(login(client, email).json()["access_token"])
    r = client.put(f"{API}/auth/password", headers=h, json={"old_password": "password123", "new_password": "fresh2024pw"})
    assert r.status_code == 200
    assert client.get(f"{API}/auth/me", headers=other).status_code == 401
    assert client.get(f"{API}/auth/me", headers=bearer(r.json()["access_token"])).status_code == 200


def test_change_password_clears_temporary_flag(client):
    admin = make_admin(client)
    email = "temp.pw@example.test"
    client.post(f"{API}/admin/users", headers=admin, json={"email": email, "password": "start1234", "full_name": "Tạm",
                                                              "role": "patient"})
    first = login(client, email, "start1234").json()
    assert first["user"]["settings"]["must_change_password"] is True
    r = client.put(f"{API}/auth/password", headers=bearer(first["access_token"]),
                   json={"old_password": "start1234", "new_password": "fresh2024pw"})
    me = client.get(f"{API}/auth/me", headers=bearer(r.json()["access_token"])).json()
    assert me["settings"]["must_change_password"] is False


def test_temporary_password_must_be_changed_first(client):
    """Mật khẩu tạm chỉ dùng để đăng nhập và đổi mật khẩu; đổi xong mới xem được ca, hồ sơ, thông báo."""
    admin = make_admin(client)
    made = client.post(f"{API}/admin/users", headers=admin, json={"email": "first.day@example.test", "password": "start1234",
                                                                    "full_name": "BS mới", "role": "doctor"}).json()

    def blocked(h):
        codes = {client.get(API + path, headers=h).status_code for path in ("/cases", "/records", "/notifications", "/dashboard")}
        assert len(codes) == 1
        return codes == {403}

    first = bearer(login(client, "first.day@example.test", "start1234").json()["access_token"])
    assert blocked(first) and client.get(f"{API}/auth/me", headers=first).status_code == 200
    assert client.get(f"{API}/cases", headers=first).json()["error"]["code"] == "PASSWORD_CHANGE_REQUIRED"
    r = client.put(f"{API}/auth/password", headers=first, json={"old_password": "start1234", "new_password": "fresh2024pw"})
    assert r.status_code == 200 and not blocked(bearer(r.json()["access_token"]))
    # quản trị đặt lại mật khẩu: phiên cũ hết hiệu lực, lần đăng nhập sau lại phải đổi
    temp = client.patch(f"{API}/admin/users/{made['id']}", headers=admin, json={"reset_password": True}).json()["temporary_password"]
    assert client.get(f"{API}/auth/me", headers=bearer(r.json()["access_token"])).status_code == 401
    assert blocked(bearer(login(client, "first.day@example.test", temp).json()["access_token"]))


def test_logout_all(client):
    h, _ = register_patient(client)
    new = client.post(f"{API}/auth/logout-all", headers=h).json()["access_token"]
    assert client.get(f"{API}/auth/me", headers=h).json()["error"]["code"] == "TOKEN_REVOKED"
    assert client.get(f"{API}/auth/me", headers=bearer(new)).status_code == 200


def test_remember_me_longer_token(client):
    _, email = register_patient(client)
    short = login(client, email).json()["expires_in"]
    long = login(client, email, remember=True).json()["expires_in"]
    assert long > short


def test_avatar_upload_and_delete(client):
    h, _ = register_patient(client)
    r = client.post(f"{API}/auth/avatar", headers=h, files={"file": ("a.jpg", jpeg((400, 300)), "image/jpeg")})
    assert r.status_code == 200, r.text
    url = r.json()["avatar_url"]
    img = client.get(f"{API}{url}", headers=h)
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.delete(f"{API}/auth/avatar", headers=h).json()["avatar_url"] is None


def test_bad_avatar_rejected(client):
    h, _ = register_patient(client)
    for name, data in bad_images().items():
        r = client.post(f"{API}/auth/avatar", headers=h, files={"file": ("a.png", data, "image/png")})
        assert r.status_code == 422, (name, r.text)


def test_settings_mute_case_notifications(client):
    p, _ = register_patient(client)
    d, _ = register_doctor(client)
    out = client.put(f"{API}/auth/settings", headers=p, json={"notify_cases": False}).json()
    assert out["settings"]["notify_cases"] is False
    cid = create_case(client, p)["id"]
    client.post(f"{API}/cases/{cid}/claim", headers=d)
    items = client.get(f"{API}/notifications", headers=p).json()["items"]
    assert not any(n["case_id"] == cid for n in items)


def test_patient_deletes_own_account(client):
    h, email = register_patient(client)
    cid = create_case(client, h)["id"]
    assert client.post(f"{API}/auth/delete-account", headers=h, json={"password": "wrong"}).status_code == 400
    assert client.post(f"{API}/auth/delete-account", headers=h, json={"password": "password123"}).status_code == 200
    assert login(client, email).status_code == 401
    admin = make_admin(client)
    assert client.get(f"{API}/cases/{cid}", headers=admin).json()["status"] == "cancelled"


def test_admin_crud_users(client):
    admin = make_admin(client)
    r = client.post(f"{API}/admin/users", headers=admin, json={
        "email": "new.patient@example.test", "password": "start1234", "full_name": "Bệnh nhân mới", "role": "patient",
        "sex": "female", "phone": "0900000000"})
    assert r.status_code == 201, r.text
    uid = r.json()["id"]
    assert r.json()["settings"]["must_change_password"] is True
    r = client.patch(f"{API}/admin/users/{uid}", headers=admin, json={"full_name": "Tên đã sửa", "phone": None})
    assert r.json()["full_name"] == "Tên đã sửa" and r.json()["patient_profile"]["phone"] is None
    locked = client.patch(f"{API}/admin/users/{uid}", headers=admin, json={"status": "locked"})
    assert locked.json()["status"] == "locked"
    assert client.get(f"{API}/admin/users/{uid}", headers=admin).json()["delete_blocker"] is None
    assert client.delete(f"{API}/admin/users/{uid}", headers=admin).status_code == 200
    listed = client.get(f"{API}/admin/users", headers=admin, params={"q": "Tên đã sửa"}).json()
    assert listed["total"] == 0                               # đã xoá: ẩn khỏi danh sách mặc định


def test_admin_cannot_delete_doctor_with_open_cases(client):
    admin = make_admin(client)
    p, _ = register_patient(client)
    d, demail = register_doctor(client)
    cid = create_case(client, p)["id"]
    client.post(f"{API}/cases/{cid}/claim", headers=d)
    did = client.get(f"{API}/auth/me", headers=d).json()["id"]
    r = client.delete(f"{API}/admin/users/{did}", headers=admin)
    assert r.status_code == 409 and r.json()["error"]["code"] == "CANNOT_DELETE"
