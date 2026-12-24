"""Tài khoản cá nhân: quên / đặt lại mật khẩu, ảnh đại diện, cài đặt, đăng xuất mọi thiết bị, nhật ký đăng nhập,
xoá tài khoản. Xoá = ẩn danh hoá (giữ hồ sơ ca khám để không mất dữ liệu y khoa đã ký)."""
import hashlib
import io
import logging
import secrets
import uuid
from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .. import config
from ..db import get_db, utcnow
from ..models import AuditLog, Case, LoginAttempt, PasswordResetToken, User
from ..security import ApiError, audit, client_ip, conflict, create_token, current_user, hash_password, invalid, \
    not_found, verify_password
from ..services import DEFAULT_SETTINGS, iso, user_json, user_settings
from .auth import check_password

router = APIRouter(tags=["account"])
log = logging.getLogger("dermaxai.account")
OPEN_CASE = ("pending", "assigned", "analyzed", "reviewing")
AVATAR_DIR = config.STORAGE_DIR / "avatars"


def _hash(token):
    return hashlib.sha256(token.encode("ascii")).hexdigest()


# ---------------------------------------------------------------- quên / đặt lại mật khẩu
class ForgotIn(BaseModel):
    email: str


class ResetIn(BaseModel):
    token: str
    new_password: str


@router.post("/auth/forgot-password")
def forgot_password(body: ForgotIn, request: Request, db: Session = Depends(get_db)):
    """Luôn trả cùng một câu, dù email có tồn tại hay không (không lộ ai có tài khoản)."""
    email = body.email.strip().lower()
    out = {"message": "Nếu email có tài khoản, hướng dẫn đặt lại mật khẩu đã được gửi. Liên kết có hiệu lực 30 phút."}
    user = db.scalar(select(User).where(User.email == email))
    if user is None or user.status in ("deleted", "rejected"):
        return out
    hour_ago = utcnow() - timedelta(hours=1)
    recent = db.scalar(select(func.count()).select_from(PasswordResetToken)
                       .where(PasswordResetToken.user_id == user.id, PasswordResetToken.created_at >= hour_ago)) or 0
    if recent >= 3:
        return out
    token = secrets.token_urlsafe(32)
    db.add(PasswordResetToken(user_id=user.id, token_hash=_hash(token),
                              expires_at=utcnow() + timedelta(minutes=config.RESET_TOKEN_MINUTES)))
    audit("password_reset_request", user.id, "user", user.id, ip=client_ip(request), db=db)
    db.commit()
    link = f"/reset-password?token={token}"
    # Bản demo không có máy chủ email: in liên kết ra nhật ký máy chủ; chế độ demo trả luôn để thử được.
    log.warning("Liên kết đặt lại mật khẩu cho %s: %s", email, link)
    if config.DEMO_MODE:
        out["demo_reset_url"] = link
    return out


def _valid_token(db, token):
    row = db.scalar(select(PasswordResetToken).where(PasswordResetToken.token_hash == _hash(token)))
    if row is None or row.used_at is not None or row.expires_at < utcnow():
        raise ApiError(400, "RESET_TOKEN_INVALID", "Liên kết đặt lại mật khẩu không hợp lệ hoặc đã hết hạn")
    user = db.get(User, row.user_id)
    if user is None or user.status in ("deleted", "rejected"):
        raise ApiError(400, "RESET_TOKEN_INVALID", "Liên kết đặt lại mật khẩu không hợp lệ hoặc đã hết hạn")
    return row, user


@router.get("/auth/reset-password/{token}")
def check_reset_token(token: str, db: Session = Depends(get_db)):
    _, user = _valid_token(db, token)
    name, _, domain = user.email.partition("@")
    return {"email": f"{name[:2]}{'•' * max(len(name) - 2, 3)}@{domain}"}


@router.post("/auth/reset-password")
def reset_password(body: ResetIn, request: Request, db: Session = Depends(get_db)):
    row, user = _valid_token(db, body.token)
    check_password(body.new_password)
    user.password_hash = hash_password(body.new_password)
    user.token_version = (user.token_version or 0) + 1
    user.settings = {**user_settings(user), "must_change_password": False}
    row.used_at = utcnow()
    db.execute(delete(LoginAttempt).where(LoginAttempt.email == user.email))
    audit("password_reset", user.id, "user", user.id, ip=client_ip(request), db=db)
    db.commit()
    return {"message": "Đã đặt lại mật khẩu. Hãy đăng nhập bằng mật khẩu mới."}


# ---------------------------------------------------------------- phiên, cài đặt, hoạt động
@router.post("/auth/logout-all")
def logout_all(request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Đăng xuất mọi thiết bị khác: token cũ hết hiệu lực, thiết bị này nhận token mới."""
    user = db.merge(user)
    user.token_version = (user.token_version or 0) + 1
    audit("logout_all", user.id, "user", user.id, ip=client_ip(request), db=db)
    db.commit()
    return {"access_token": create_token(user), "token_type": "bearer"}


class SettingsIn(BaseModel):
    notify_cases: Optional[bool] = None
    notify_account: Optional[bool] = None


@router.put("/auth/settings")
def update_settings(body: SettingsIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    user = db.merge(user)
    changes = {k: v for k, v in body.model_dump().items() if v is not None and k in DEFAULT_SETTINGS}
    user.settings = {**user_settings(user), **changes}
    db.commit()
    return user_json(user, with_profile=True)


ACTIVITY = ("login_success", "login_failed", "login_locked", "password_change", "password_reset",
            "password_reset_request", "logout_all", "profile_update", "avatar_update", "user_reset_password",
            "user_lock", "user_unlock")


@router.get("/auth/activity")
def activity(user: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(AuditLog).where(AuditLog.target_type == "user", AuditLog.target_id == user.id,
                                             AuditLog.action.in_(ACTIVITY))
                      .order_by(AuditLog.id.desc()).limit(20)).all()
    return [{"id": r.id, "action": r.action, "created_at": iso(r.created_at), "ip": r.ip} for r in rows]


# ---------------------------------------------------------------- ảnh đại diện
@router.post("/auth/avatar")
def upload_avatar(request: Request, file: UploadFile = File(...), user: User = Depends(current_user),
                  db: Session = Depends(get_db)):
    raw = file.file.read(config.MAX_AVATAR_BYTES + 1)
    if len(raw) > config.MAX_AVATAR_BYTES:
        raise ApiError(413, "FILE_TOO_LARGE", "Ảnh đại diện tối đa 2 MB")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise invalid("Tệp không phải ảnh hợp lệ")
    if image.format not in ("JPEG", "PNG", "WEBP"):
        raise invalid("Chỉ nhận ảnh JPG, PNG hoặc WEBP")
    image = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (256, 256))   # cắt vuông, bỏ EXIF
    AVATAR_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.jpg"
    image.save(AVATAR_DIR / name, "JPEG", quality=88)
    user = db.merge(user)
    _remove_avatar_file(user)
    user.avatar_path = name
    user.updated_at = utcnow()
    audit("avatar_update", user.id, "user", user.id, ip=client_ip(request), db=db)
    db.commit()
    return user_json(user, with_profile=True)


def _remove_avatar_file(user):
    if user.avatar_path:
        (AVATAR_DIR / user.avatar_path).unlink(missing_ok=True)
        user.avatar_path = None


@router.delete("/auth/avatar")
def delete_avatar(user: User = Depends(current_user), db: Session = Depends(get_db)):
    user = db.merge(user)
    _remove_avatar_file(user)
    user.updated_at = utcnow()
    db.commit()
    return user_json(user, with_profile=True)


@router.get("/users/{user_id}/avatar")
def get_avatar(user_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if target is None or not target.avatar_path or not (AVATAR_DIR / target.avatar_path).exists():
        raise not_found("Không có ảnh đại diện")
    return FileResponse(AVATAR_DIR / target.avatar_path, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=86400"})


# ---------------------------------------------------------------- xoá tài khoản
def anonymize(db, target):
    """Ẩn danh hoá: bỏ thông tin cá nhân, giữ ca khám và kết luận đã ký. Không khôi phục được."""
    _remove_avatar_file(target)
    target.status = "deleted"
    target.deleted_at = utcnow()
    target.email = f"deleted-{target.id}-{secrets.token_hex(4)}@deleted.invalid"
    target.full_name = "Tài khoản đã xoá"
    target.password_hash = hash_password(secrets.token_urlsafe(24))
    target.token_version = (target.token_version or 0) + 1
    if target.patient_profile:
        p = target.patient_profile
        p.phone = p.medical_history = None
        p.date_of_birth = None
    if target.doctor_profile:
        target.doctor_profile.workplace = None
    # Ca đang chờ của bệnh nhân bị huỷ; ca đã kết luận giữ nguyên.
    for case in db.scalars(select(Case).where(Case.patient_id == target.id, Case.status == "pending")):
        case.status = "cancelled"


def deletion_blocker(db, target):
    """Lý do không xoá được (hoặc None)."""
    if target.role == "doctor":
        open_cases = db.scalar(select(func.count()).select_from(Case)
                               .where(Case.doctor_id == target.id, Case.status.in_(OPEN_CASE[1:]))) or 0
        if open_cases:
            return f"Bác sĩ còn {open_cases} ca đang xử lý. Chuyển các ca này cho bác sĩ khác trước."
    if target.role == "patient":
        busy = db.scalar(select(func.count()).select_from(Case)
                         .where(Case.patient_id == target.id, Case.status.in_(OPEN_CASE[1:]))) or 0
        if busy:
            return f"Còn {busy} ca đang được bác sĩ khám. Chờ có kết luận hoặc huỷ ca trước."
    if target.role == "admin":
        admins = db.scalar(select(func.count()).select_from(User)
                           .where(User.role == "admin", User.status == "active")) or 0
        if admins <= 1:
            return "Đây là quản trị viên cuối cùng đang hoạt động."
    return None


class DeleteAccountIn(BaseModel):
    password: str


@router.post("/auth/delete-account")
def delete_account(body: DeleteAccountIn, request: Request, user: User = Depends(current_user),
                   db: Session = Depends(get_db)):
    user = db.merge(user)
    if not verify_password(body.password, user.password_hash):
        raise ApiError(400, "WRONG_PASSWORD", "Mật khẩu không đúng")
    reason = deletion_blocker(db, user)
    if reason:
        raise conflict(reason, "CANNOT_DELETE")
    audit("account_delete", user.id, "user", user.id, {"role": user.role}, client_ip(request), db=db)
    anonymize(db, user)
    db.commit()
    return {"message": "Tài khoản đã được xoá"}
