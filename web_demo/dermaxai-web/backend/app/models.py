"""Bảng CSDL theo mục 9 của đặc tả. Kiểu ENUM lưu dạng chuỗi, giá trị hợp lệ kiểm trong code (xem các hằng ở dưới)."""
from datetime import date, datetime
from typing import Optional

from sqlalchemy import JSON, Boolean, Date, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base, utcnow

ROLES = ("patient", "doctor", "admin")
USER_STATUSES = ("pending", "active", "locked", "rejected", "deleted")
CASE_STATUSES = ("pending", "assigned", "analyzed", "reviewing", "finalized", "cancelled")
IMAGE_TYPES = ("dermoscopy", "clinical")
REVIEW_ACTIONS = ("confirm", "correct", "unset")
FINAL_DIAGNOSES = ("BCC", "NEV", "MEL", "MISC", "SK", "OTHER")
LESION_LOCATIONS = ("head_neck", "trunk", "upper_limb", "lower_limb", "palm_sole", "genital", "other")
SYMPTOMS = ("itching", "bleeding", "size_change", "color_change", "pain")


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    full_name: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(10))
    status: Mapped[str] = mapped_column(String(10), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    avatar_path: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    token_version: Mapped[int] = mapped_column(Integer, default=0)       # tăng lên = đăng xuất mọi thiết bị
    settings: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # tuỳ chọn cá nhân (thông báo, ...)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    patient_profile: Mapped[Optional["PatientProfile"]] = relationship(back_populates="user", uselist=False)
    doctor_profile: Mapped[Optional["DoctorProfile"]] = relationship(
        back_populates="user", uselist=False, foreign_keys="DoctorProfile.user_id")


class PatientProfile(Base):
    __tablename__ = "patient_profiles"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    date_of_birth: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    sex: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    medical_history: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_fake: Mapped[bool] = mapped_column(Boolean, default=True)
    user: Mapped[User] = relationship(back_populates="patient_profile")


class DoctorProfile(Base):
    __tablename__ = "doctor_profiles"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    license_no: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    specialty: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    workplace: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    reviewed_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    reject_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    user: Mapped[User] = relationship(back_populates="doctor_profile", foreign_keys=[user_id])


class Case(Base):
    __tablename__ = "cases"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    doctor_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    status: Mapped[str] = mapped_column(String(12), default="pending", index=True)
    lesion_location: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    duration_text: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    symptoms: Mapped[list] = mapped_column(JSON, default=list)
    patient_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    current_verified: Mapped[dict] = mapped_column(JSON, default=dict)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    demo_source_index: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    demo_ground_truth: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    assigned_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    finalized_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    patient: Mapped[User] = relationship(foreign_keys=[patient_id])
    doctor: Mapped[Optional[User]] = relationship(foreign_keys=[doctor_id])
    images: Mapped[list["CaseImage"]] = relationship(back_populates="case", order_by="CaseImage.id")
    report: Mapped[Optional["Report"]] = relationship(back_populates="case", uselist=False)

    __table_args__ = (Index("ix_cases_doctor_status", "doctor_id", "status"),)


class CaseImage(Base):
    __tablename__ = "case_images"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), index=True)
    uploaded_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    image_type: Mapped[str] = mapped_column(String(12))
    file_path: Mapped[str] = mapped_column(String(500))
    original_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    mime_type: Mapped[str] = mapped_column(String(50))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    case: Mapped[Case] = relationship(back_populates="images")


class AIResult(Base):
    __tablename__ = "ai_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), index=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("case_images.id"))
    model_version: Mapped[str] = mapped_column(String(50))
    checkpoint_sha256: Mapped[dict] = mapped_column(JSON, default=dict)
    case_cache: Mapped[dict] = mapped_column(JSON)
    initial_results: Mapped[dict] = mapped_column(JSON)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ConceptReview(Base):
    __tablename__ = "concept_reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), index=True)
    ai_result_id: Mapped[int] = mapped_column(ForeignKey("ai_results.id"))
    doctor_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    group_name: Mapped[str] = mapped_column(String(40))
    ai_state: Mapped[str] = mapped_column(String(40))
    previous_state: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    new_state: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    action: Mapped[str] = mapped_column(String(10))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), unique=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    final_diagnosis: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    other_diagnosis: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    recommendation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    follow_up_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    ai_prediction_initial: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    ai_prediction_after: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    verified_snapshot: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    ga_result_snapshot: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    disagrees_with_ai: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(10), default="draft")
    signed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    case: Mapped[Case] = relationship(back_populates="report")
    doctor: Mapped[User] = relationship()


class Notification(Base):
    __tablename__ = "notifications"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    type: Mapped[str] = mapped_column(String(40))
    title: Mapped[str] = mapped_column(String(255))
    body: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    case_id: Mapped[Optional[int]] = mapped_column(ForeignKey("cases.id"), nullable=True)
    is_read: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    __table_args__ = (Index("ix_notifications_user_read", "user_id", "is_read"),)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    action: Mapped[str] = mapped_column(String(60))
    target_type: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    target_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    detail: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    ip: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class LoginAttempt(Base):
    """Lần đăng nhập sai, để khoá 15 phút sau 5 lần sai cùng email từ cùng địa chỉ IP (NF-07)."""
    __tablename__ = "login_attempts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), index=True)
    ip: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class PasswordResetToken(Base):
    """Mã đặt lại mật khẩu: chỉ lưu SHA-256 của mã, dùng một lần, hết hạn sau 30 phút."""
    __tablename__ = "password_reset_tokens"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime)
    used_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

class PatientRecord(Base):
    """Hồ sơ bệnh án ngoại trú da liễu của một bệnh nhân (một hồ sơ / bệnh nhân). Nội dung chuyên môn lưu ở data (JSON)."""
    __tablename__ = "patient_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    record_no: Mapped[str] = mapped_column(String(20), unique=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id"), unique=True, index=True)
    data: Mapped[dict] = mapped_column(JSON, default=dict)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    updated_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    patient: Mapped[User] = relationship(foreign_keys=[patient_id])
