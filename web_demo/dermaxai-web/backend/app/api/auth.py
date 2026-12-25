"""API-AU: đăng ký, đăng nhập, hồ sơ, đổi mật khẩu (UC-01, UC-02, UC-03)."""
import re
from datetime import date, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .. import config
from ..db import get_db, utcnow
from ..models import DoctorProfile, LoginAttempt, PatientProfile, User
from ..security import (ApiError, audit, client_ip, conflict, create_token, current_user, hash_password, invalid,
                        notify, verify_password)
from ..services import user_json, user_settings

router = APIRouter(prefix="/auth", tags=["auth"])
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RegisterIn(BaseModel):
    email: str
    password: str
    full_name: str = Field(min_length=1, max_length=255)
    date_of_birth: Optional[date] = None
    sex: Optional[str] = None
    phone: Optional[str] = Field(default=None, max_length=20)


class RegisterDoctorIn(BaseModel):
    email: str
    password: str
    full_name: str = Field(min_length=1, max_length=255)
    license_no: str = Field(min_length=1, max_length=50)
    specialty: str = Field(min_length=1, max_length=100)
    workplace: str = Field(min_length=1, max_length=255)


class LoginIn(BaseModel):
    email: str
    password: str
    remember: bool = False


class PasswordIn(BaseModel):
    old_password: str
    new_password: str


class ProfileIn(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    phone: Optional[str] = Field(default=None, max_length=20)
    date_of_birth: Optional[date] = None
    sex: Optional[str] = None
    medical_history: Optional[str] = None
    specialty: Optional[str] = None
    workplace: Optional[str] = None


def check_password(password):
    if len(password) < 8:
        raise invalid("Mật khẩu phải có ít nhất 8 ký tự")
    if len(password) > 128:
        raise invalid("Mật khẩu tối đa 128 ký tự")
    if not (re.search(r"[A-Za-zÀ-ỹ]", password) and re.search(r"\d", password)):
        raise invalid("Mật khẩu cần có cả chữ và số")


def new_user(db, email, password, full_name, role, status):
    email = email.strip().lower()
    if not EMAIL_RE.match(email):
        raise invalid("Email không hợp lệ")
    check_password(password)
    if db.scalar(select(User).where(User.email == email)):
        raise conflict("Email đã được sử dụng", "EMAIL_TAKEN")
    user = User(email=email, password_hash=hash_password(password), full_name=full_name.strip(), role=role,
                status=status)
    db.add(user)
    db.flush()
    return user


@router.post("/register", status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    if body.sex not in (None, "male", "female", "other"):
        raise invalid("Giới tính không hợp lệ")
    user = new_user(db, body.email, body.password, body.full_name, "patient", "active")
    db.add(PatientProfile(user_id=user.id, date_of_birth=body.date_of_birth, sex=body.sex, phone=body.phone,
                          is_fake=True))
    audit("register_patient", user.id, "user", user.id, ip=client_ip(request), db=db)
    db.commit()
    return user_json(user)


@router.post("/register-doctor", status_code=201)
def register_doctor(body: RegisterDoctorIn, request: Request, db: Session = Depends(get_db)):
    user = new_user(db, body.email, body.password, body.full_name, "doctor", "pending")
    db.add(DoctorProfile(user_id=user.id, license_no=body.license_no, specialty=body.specialty,
                         workplace=body.workplace))
    admins = db.scalars(select(User.id).where(User.role == "admin", User.status == "active")).all()
    notify(db, admins, "doctor_registered", f"Bác sĩ mới đăng ký: {user.full_name}",
           "Tài khoản đang chờ duyệt.")
    audit("register_doctor", user.id, "user", user.id, ip=client_ip(request), db=db)
    db.commit()
    return user_json(user)


@router.post("/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    ip = client_ip(request)
    # Đếm theo cặp email + địa chỉ IP: chỉ theo email thì ai cố tình nhập sai 5 lần cũng khoá được chủ tài khoản.
    attempts = (LoginAttempt.email == email, LoginAttempt.ip == ip)
    since = utcnow() - timedelta(minutes=config.LOGIN_LOCK_MINUTES)
    failures = db.scalar(select(func.count()).select_from(LoginAttempt)
                         .where(*attempts, LoginAttempt.created_at >= since)) or 0
    if failures >= config.LOGIN_MAX_FAILURES:
        audit("login_locked", None, "user", None, {"email": email}, ip)
        raise ApiError(429, "LOGIN_LOCKED", f"Đăng nhập sai quá {config.LOGIN_MAX_FAILURES} lần. "
                       f"Vui lòng thử lại sau {config.LOGIN_LOCK_MINUTES} phút.")
    user = db.scalar(select(User).where(User.email == email))
    if user is None or user.status == "deleted" or not verify_password(body.password, user.password_hash):
        db.add(LoginAttempt(email=email, ip=ip))
        audit("login_failed", user.id if user else None, "user", user.id if user else None, {"email": email},
              ip, db=db)
        db.commit()
        raise ApiError(401, "INVALID_CREDENTIALS", "Email hoặc mật khẩu không đúng")
    if user.status == "pending":
        raise ApiError(403, "ACCOUNT_PENDING", "Tài khoản đang chờ duyệt")
    if user.status == "locked":
        raise ApiError(403, "ACCOUNT_LOCKED", "Tài khoản đã bị khoá. Liên hệ quản trị viên.")
    if user.status == "rejected":
        reason = user.doctor_profile.reject_reason if user.doctor_profile else None
        raise ApiError(403, "ACCOUNT_REJECTED", "Đăng ký bác sĩ bị từ chối" + (f": {reason}" if reason else ""))
    db.execute(delete(LoginAttempt).where(*attempts))
    user.last_login_at = utcnow()
    audit("login_success", user.id, "user", user.id, ip=ip, db=db)
    db.commit()
    minutes = config.JWT_REMEMBER_MINUTES if body.remember else config.JWT_EXPIRE_MINUTES
    return {"access_token": create_token(user, body.remember), "token_type": "bearer",
            "expires_in": minutes * 60, "user": user_json(user, with_profile=True)}


@router.get("/me")
def me(user: User = Depends(current_user)):
    return user_json(user, with_profile=True)


@router.put("/profile")
def update_profile(body: ProfileIn, request: Request, user: User = Depends(current_user),
                   db: Session = Depends(get_db)):
    user = db.merge(user)
    if body.full_name:
        user.full_name = body.full_name.strip()
    if user.patient_profile:
        p = user.patient_profile
        if body.sex not in (None, "male", "female", "other"):
            raise invalid("Giới tính không hợp lệ")
        for field in ("phone", "date_of_birth", "sex", "medical_history"):
            if field in body.model_fields_set:          # gửi null = xoá giá trị
                value = getattr(body, field)
                setattr(p, field, value if value != "" else None)
    if user.doctor_profile:
        for field in ("specialty", "workplace"):
            if field in body.model_fields_set:
                value = getattr(body, field)
                setattr(user.doctor_profile, field, (value or "").strip() or None)
    audit("profile_update", user.id, "user", user.id, ip=client_ip(request), db=db)
    db.commit()
    return user_json(user, with_profile=True)


@router.put("/password")
def change_password(body: PasswordIn, request: Request, user: User = Depends(current_user),
                    db: Session = Depends(get_db)):
    user = db.merge(user)
    if not verify_password(body.old_password, user.password_hash):
        raise ApiError(400, "WRONG_PASSWORD", "Mật khẩu hiện tại không đúng")
    check_password(body.new_password)
    if verify_password(body.new_password, user.password_hash):
        raise invalid("Mật khẩu mới phải khác mật khẩu hiện tại")
    user.password_hash = hash_password(body.new_password)
    user.token_version = (user.token_version or 0) + 1       # các phiên khác phải đăng nhập lại
    user.settings = {**user_settings(user), "must_change_password": False}
    audit("password_change", user.id, "user", user.id, ip=client_ip(request), db=db)
    db.commit()
    return {"access_token": create_token(user), "token_type": "bearer"}
