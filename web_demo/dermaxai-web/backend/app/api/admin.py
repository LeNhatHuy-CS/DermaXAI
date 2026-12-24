"""API-AD: quản lý người dùng, duyệt bác sĩ, nhật ký (UC-03, UC-14, UC-17)."""
import secrets
from datetime import date, datetime, time
from typing import Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ..db import get_db, utcnow
from ..models import ROLES, AuditLog, Case, DoctorProfile, PatientProfile, User
from ..security import ApiError, audit, client_ip, conflict, hash_password, invalid, not_found, notify, require_roles
from ..services import iso, user_json
from .account import anonymize, deletion_blocker
from .auth import EMAIL_RE, new_user

router = APIRouter(prefix="/admin", tags=["admin"])
admin_only = require_roles("admin")


class CreateUserIn(BaseModel):
    email: str
    password: str
    full_name: str = Field(min_length=1, max_length=255)
    role: str = "doctor"
    license_no: Optional[str] = Field(default=None, max_length=50)
    specialty: Optional[str] = Field(default=None, max_length=100)
    workplace: Optional[str] = Field(default=None, max_length=255)
    date_of_birth: Optional[date] = None
    sex: Optional[str] = None
    phone: Optional[str] = Field(default=None, max_length=20)
    must_change_password: bool = True


class PatchUserIn(BaseModel):
    status: Optional[str] = None
    reset_password: bool = False
    full_name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    email: Optional[str] = None
    license_no: Optional[str] = Field(default=None, max_length=50)
    specialty: Optional[str] = Field(default=None, max_length=100)
    workplace: Optional[str] = Field(default=None, max_length=255)
    date_of_birth: Optional[date] = None
    sex: Optional[str] = None
    phone: Optional[str] = Field(default=None, max_length=20)


class RejectIn(BaseModel):
    reason: str = Field(min_length=1, max_length=1000)


SORTS = {"newest": User.id.desc(), "oldest": User.id.asc(), "name": User.full_name.asc(),
         "last_login": User.last_login_at.desc()}


@router.get("/users")
def list_users(role: Optional[str] = None, status: Optional[str] = None, q: Optional[str] = None,
               sort: str = "newest", page: int = 1, page_size: int = 50, user: User = Depends(admin_only),
               db: Session = Depends(get_db)):
    page, page_size = max(page, 1), min(max(page_size, 1), 200)
    query = select(User)
    if role:
        query = query.where(User.role == role)
    if status:
        query = query.where(User.status == status)
    else:                                   # tài khoản đã xoá chỉ hiện khi lọc riêng
        query = query.where(User.status != "deleted")
    if q:
        like = f"%{q.strip()}%"
        query = query.where(or_(User.email.ilike(like), User.full_name.ilike(like)))
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.scalars(query.order_by(SORTS.get(sort, User.id.desc()), User.id.desc())
                      .offset((page - 1) * page_size).limit(page_size)).all()
    counts = dict(db.execute(select(User.status, func.count()).group_by(User.status)).all())
    roles = dict(db.execute(select(User.role, func.count()).where(User.status != "deleted")
                            .group_by(User.role)).all())
    return {"items": [user_json(u, with_profile=True) for u in rows], "total": total, "page": page,
            "page_size": page_size, "counts": {"status": counts, "role": roles}}


@router.get("/users/{user_id}")
def get_user(user_id: int, user: User = Depends(admin_only), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if target is None:
        raise not_found("Không tìm thấy người dùng")
    out = user_json(target, with_profile=True)
    out["cases_as_patient"] = db.scalar(select(func.count()).select_from(Case).where(Case.patient_id == target.id))
    out["cases_as_doctor"] = db.scalar(select(func.count()).select_from(Case).where(Case.doctor_id == target.id))
    out["delete_blocker"] = deletion_blocker(db, target) if target.status != "deleted" else None
    return out


def _check_sex(sex):
    if sex not in (None, "", "male", "female", "other"):
        raise invalid("Giới tính không hợp lệ")


@router.post("/users", status_code=201)
def create_user(body: CreateUserIn, request: Request, user: User = Depends(admin_only),
                db: Session = Depends(get_db)):
    if body.role not in ROLES:
        raise invalid("Vai trò không hợp lệ")
    _check_sex(body.sex)
    created = new_user(db, body.email, body.password, body.full_name, body.role, "active")
    if body.role == "doctor":
        db.add(DoctorProfile(user_id=created.id, license_no=body.license_no, specialty=body.specialty,
                             workplace=body.workplace, reviewed_by=user.id, reviewed_at=utcnow()))
    elif body.role == "patient":
        db.add(PatientProfile(user_id=created.id, date_of_birth=body.date_of_birth, sex=body.sex or None,
                              phone=body.phone, is_fake=True))
    created.settings = {"must_change_password": body.must_change_password}
    audit("user_create", user.id, "user", created.id, {"role": body.role}, client_ip(request), db=db)
    db.commit()
    db.refresh(created)
    return user_json(created, with_profile=True)


@router.patch("/users/{user_id}")
def patch_user(user_id: int, body: PatchUserIn, request: Request, user: User = Depends(admin_only),
               db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if target is None or target.status == "deleted":
        raise not_found("Không tìm thấy người dùng")
    out, changed = {}, []
    fields = body.model_fields_set
    if body.status is not None:
        if body.status not in ("active", "locked"):
            raise invalid("Chỉ đổi được sang active hoặc locked")
        if target.id == user.id:
            raise conflict("Không tự khoá tài khoản của mình")
        if target.status in ("pending", "rejected") and body.status == "active":
            raise conflict("Dùng chức năng Duyệt cho bác sĩ đang chờ duyệt")
        if body.status != target.status:
            audit("user_lock" if body.status == "locked" else "user_unlock", user.id, "user", target.id,
                  {"from": target.status, "to": body.status}, client_ip(request), db=db)
            target.status = body.status
            if body.status == "locked":
                target.token_version = (target.token_version or 0) + 1     # khoá = đăng xuất ngay
    if "full_name" in fields and body.full_name:
        target.full_name = body.full_name.strip()
        changed.append("full_name")
    if "email" in fields and body.email:
        email = body.email.strip().lower()
        if not EMAIL_RE.match(email):
            raise invalid("Email không hợp lệ")
        if email != target.email and db.scalar(select(User).where(User.email == email)):
            raise conflict("Email đã được sử dụng", "EMAIL_TAKEN")
        target.email = email
        changed.append("email")
    if target.doctor_profile:
        for field in ("license_no", "specialty", "workplace"):
            if field in fields:
                setattr(target.doctor_profile, field, (getattr(body, field) or "").strip() or None)
                changed.append(field)
    if target.patient_profile:
        _check_sex(body.sex)
        for field in ("date_of_birth", "sex", "phone"):
            if field in fields:
                value = getattr(body, field)
                setattr(target.patient_profile, field, value if value != "" else None)
                changed.append(field)
    if changed:
        audit("user_update", user.id, "user", target.id, {"fields": changed}, client_ip(request), db=db)
    if body.reset_password:
        temp = f"{secrets.token_urlsafe(8)}{secrets.randbelow(90) + 10}"
        target.password_hash = hash_password(temp)
        target.token_version = (target.token_version or 0) + 1
        target.settings = {**(target.settings or {}), "must_change_password": True}
        out["temporary_password"] = temp           # chỉ trả một lần cho quản trị, không ghi nhật ký
        audit("user_reset_password", user.id, "user", target.id, ip=client_ip(request), db=db)
    target.updated_at = utcnow()
    db.commit()
    return {**user_json(target, with_profile=True), **out}


@router.delete("/users/{user_id}")
def delete_user(user_id: int, request: Request, user: User = Depends(admin_only), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if target is None or target.status == "deleted":
        raise not_found("Không tìm thấy người dùng")
    if target.id == user.id:
        raise conflict("Không tự xoá tài khoản quản trị đang dùng. Dùng trang Cài đặt.")
    reason = deletion_blocker(db, target)
    if reason:
        raise conflict(reason, "CANNOT_DELETE")
    audit("user_delete", user.id, "user", target.id, {"role": target.role, "email": target.email},
          client_ip(request), db=db)
    anonymize(db, target)
    db.commit()
    return {"message": "Đã xoá tài khoản"}

@router.post("/doctors/{user_id}/approve")
def approve(user_id: int, request: Request, user: User = Depends(admin_only), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if target is None or target.role != "doctor":
        raise not_found("Không tìm thấy bác sĩ")
    if target.status != "pending":
        raise conflict("Tài khoản không ở trạng thái chờ duyệt")
    target.status = "active"
    if target.doctor_profile:
        target.doctor_profile.reviewed_by, target.doctor_profile.reviewed_at = user.id, utcnow()
    notify(db, [target.id], "account_approved", "Tài khoản bác sĩ đã được duyệt",
           "Bạn có thể nhận ca và dùng màn hình khám.")
    audit("user_approve", user.id, "user", target.id, ip=client_ip(request), db=db)
    db.commit()
    return user_json(target, with_profile=True)


@router.post("/doctors/{user_id}/reject")
def reject(user_id: int, body: RejectIn, request: Request, user: User = Depends(admin_only),
           db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if target is None or target.role != "doctor":
        raise not_found("Không tìm thấy bác sĩ")
    if target.status != "pending":
        raise conflict("Tài khoản không ở trạng thái chờ duyệt")
    target.status = "rejected"
    if target.doctor_profile:
        target.doctor_profile.reviewed_by, target.doctor_profile.reviewed_at = user.id, utcnow()
        target.doctor_profile.reject_reason = body.reason
    notify(db, [target.id], "account_rejected", "Đăng ký bác sĩ bị từ chối", body.reason)
    audit("user_reject", user.id, "user", target.id, {"reason": body.reason}, client_ip(request), db=db)
    db.commit()
    return user_json(target, with_profile=True)


@router.get("/audit-logs")
def audit_logs(user_id: Optional[int] = None, action: Optional[str] = None, date_from: Optional[date] = None,
               date_to: Optional[date] = None, page: int = 1, page_size: int = 50,
               user: User = Depends(admin_only), db: Session = Depends(get_db)):
    page, page_size = max(page, 1), min(max(page_size, 1), 200)
    query = select(AuditLog)
    if user_id:
        query = query.where(AuditLog.user_id == user_id)
    if action:
        query = query.where(AuditLog.action == action)
    if date_from:
        query = query.where(AuditLog.created_at >= datetime.combine(date_from, time.min))
    if date_to:
        query = query.where(AuditLog.created_at <= datetime.combine(date_to, time.max))
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.scalars(query.order_by(AuditLog.id.desc()).offset((page - 1) * page_size).limit(page_size)).all()
    users = {u.id: u for u in db.scalars(select(User).where(User.id.in_({r.user_id for r in rows if r.user_id})))}
    actions = sorted(db.scalars(select(AuditLog.action).distinct()).all())
    return {"items": [{"id": r.id, "created_at": iso(r.created_at), "user_id": r.user_id,
                       "user_name": users[r.user_id].full_name if r.user_id in users else None,
                       "role": users[r.user_id].role if r.user_id in users else None, "action": r.action,
                       "target_type": r.target_type, "target_id": r.target_id, "detail": r.detail, "ip": r.ip}
                      for r in rows], "total": total, "page": page, "page_size": page_size, "actions": actions}


@router.get("/doctors")
def active_doctors(user: User = Depends(admin_only), db: Session = Depends(get_db)):
    rows = db.scalars(select(User).where(User.role == "doctor", User.status == "active")
                      .order_by(User.full_name)).all()
    return [{"id": u.id, "full_name": u.full_name, "email": u.email} for u in rows]
