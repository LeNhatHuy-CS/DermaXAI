"""Mật khẩu, JWT, lỗi chuẩn, nhật ký và kiểm quyền dùng chung cho mọi API."""
from datetime import timedelta

import bcrypt
import jwt
from fastapi import Depends, Request
from sqlalchemy.orm import Session

from . import config
from .db import SessionLocal, get_db, utcnow
from .models import AuditLog, Notification, User


class ApiError(Exception):
    """Lỗi trả về dạng {"error": {"code", "message"}} (mục 10)."""

    def __init__(self, status, code, message, extra=None):
        super().__init__(message)
        self.status, self.code, self.message, self.extra = status, code, message, extra or {}


def bad_request(message, code="BAD_REQUEST"):
    return ApiError(400, code, message)


def not_found(message="Không tìm thấy"):
    return ApiError(404, "NOT_FOUND", message)


def conflict(message, code="CONFLICT"):
    return ApiError(409, code, message)


def invalid(message):
    return ApiError(422, "VALIDATION_ERROR", message)


# ---------------------------------------------------------------- mật khẩu, token
def hash_password(password):
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def verify_password(password, password_hash):
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except ValueError:
        return False


def create_token(user, remember=False):
    minutes = config.JWT_REMEMBER_MINUTES if remember else config.JWT_EXPIRE_MINUTES
    expires = utcnow() + timedelta(minutes=minutes)
    payload = {"sub": str(user.id), "role": user.role, "exp": expires, "tv": user.token_version or 0}
    return jwt.encode(payload, config.jwt_secret(), algorithm=config.JWT_ALGORITHM)


def client_ip(request):
    return request.client.host if request and request.client else None


# ---------------------------------------------------------------- nhật ký, thông báo
def audit(action, user_id=None, target_type=None, target_id=None, detail=None, ip=None, db=None):
    """Ghi một dòng audit_logs. Không truyền db thì ghi bằng phiên riêng và commit ngay (dùng khi sắp báo lỗi)."""
    entry = AuditLog(user_id=user_id, action=action, target_type=target_type, target_id=target_id,
                     detail=detail, ip=ip)
    if db is not None:
        db.add(entry)
        return entry
    own = SessionLocal()
    try:
        own.add(entry)
        own.commit()
    finally:
        own.close()
    return entry


def notify(db, user_ids, type_, title, body=None, case_id=None):
    """Thêm thông báo trong hệ thống, bỏ qua người đã tắt loại thông báo này ở trang Cài đặt."""
    key = "notify_cases" if type_.startswith("case") else "notify_account"
    for user_id in set(user_ids):
        target = db.get(User, user_id)
        if target is None or target.status == "deleted" or (target.settings or {}).get(key) is False:
            continue
        db.add(Notification(user_id=user_id, type=type_, title=title, body=body, case_id=case_id))


# ---------------------------------------------------------------- người dùng hiện tại, phân quyền
# Hai API duy nhất dùng được khi tài khoản còn mang mật khẩu tạm.
TEMPORARY_PASSWORD_PATHS = ("/auth/me", "/auth/password")


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        raise ApiError(401, "UNAUTHORIZED", "Bạn cần đăng nhập")
    try:
        payload = jwt.decode(header[7:], config.jwt_secret(), algorithms=[config.JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise ApiError(401, "TOKEN_EXPIRED", "Phiên đăng nhập đã hết hạn, vui lòng đăng nhập lại")
    except jwt.InvalidTokenError:
        raise ApiError(401, "UNAUTHORIZED", "Token không hợp lệ")
    user = db.get(User, int(payload["sub"]))
    if user is None or user.status != "active":
        raise ApiError(401, "UNAUTHORIZED", "Tài khoản không còn hoạt động")
    if payload.get("tv", 0) != (user.token_version or 0):      # đã "đăng xuất mọi thiết bị" hoặc đổi mật khẩu
        raise ApiError(401, "TOKEN_REVOKED", "Phiên đăng nhập đã kết thúc, vui lòng đăng nhập lại")
    # Quản trị viên biết mật khẩu tạm, nên chủ tài khoản phải đổi trước khi xem hay ký bất cứ thứ gì.
    if (user.settings or {}).get("must_change_password") and not request.url.path.endswith(TEMPORARY_PASSWORD_PATHS):
        raise ApiError(403, "PASSWORD_CHANGE_REQUIRED", "Hãy đổi mật khẩu tạm trước khi dùng các chức năng khác")
    request.state.user = user
    return user


def forbid(request, user, message="Bạn không có quyền thực hiện thao tác này", target_type=None, target_id=None):
    """Ghi permission_denied (R-7) rồi trả lỗi 403."""
    audit("permission_denied", user.id if user else None, target_type, target_id,
          {"path": request.url.path, "method": request.method, "role": user.role if user else None},
          client_ip(request))
    return ApiError(403, "FORBIDDEN", message)


def require_roles(*roles):
    def dependency(request: Request, user: User = Depends(current_user)) -> User:
        if user.role not in roles:
            case_id = request.path_params.get("case_id")   # ghi rõ ca bị truy cập trái phép (TC-16)
            raise forbid(request, user, target_type="case" if case_id else None,
                         target_id=int(case_id) if case_id else None)
        return user
    return dependency
