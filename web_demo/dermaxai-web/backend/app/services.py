"""Nghiệp vụ dùng chung: tải ca theo quyền (mục 5.3), kiểm ảnh tải lên, chuyển đối tượng sang JSON."""
import io
from datetime import date, datetime, timezone

from PIL import Image, UnidentifiedImageError
from sqlalchemy import func, select

from . import config
from .models import AIResult, Case, ConceptReview, User
from .security import ApiError, forbid, invalid, not_found

CLASS_NAMES_VI = {"BCC": "Ung thư biểu mô tế bào đáy", "NEV": "Nốt ruồi", "MEL": "U hắc tố",
                  "MISC": "Nhóm khác", "SK": "Dày sừng tiết bã", "OTHER": "Khác"}
EDITABLE_STATUSES = ("assigned", "analyzed", "reviewing")


def iso(value):
    return value.isoformat() if value else None


def local_text(value, fmt="%Y-%m-%d %H:%M"):
    """CSDL lưu giờ UTC. Tệp xuất cho người đọc phải ghi theo giờ của máy chủ, nếu không sẽ lệch với ngày giờ hiện trên web."""
    if not value:
        return ""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return value.replace(tzinfo=timezone.utc).astimezone().strftime(fmt)


def age_of(birth):
    if not birth:
        return None
    today = date.today()
    return today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))


DEFAULT_SETTINGS = {"notify_cases": True, "notify_account": True, "must_change_password": False}


def user_settings(user):
    return {**DEFAULT_SETTINGS, **(user.settings or {})}


def avatar_url(user):
    if not user.avatar_path:
        return None
    stamp = int(user.updated_at.timestamp()) if user.updated_at else 0
    return f"/users/{user.id}/avatar?v={stamp}"


def user_json(user, with_profile=False):
    out = {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role,
           "status": user.status, "created_at": iso(user.created_at), "last_login_at": iso(user.last_login_at),
           "avatar_url": avatar_url(user)}
    if with_profile:
        out["settings"] = user_settings(user)
        out["demo_mode"] = config.DEMO_MODE            # giao diện ẩn các lối vào trang ca mẫu khi tắt
        p = user.patient_profile
        d = user.doctor_profile
        out["patient_profile"] = None if p is None else {
            "date_of_birth": iso(p.date_of_birth), "sex": p.sex, "phone": p.phone,
            "medical_history": p.medical_history, "is_fake": p.is_fake, "age": age_of(p.date_of_birth)}
        out["doctor_profile"] = None if d is None else {
            "license_no": d.license_no, "specialty": d.specialty, "workplace": d.workplace,
            "reviewed_at": iso(d.reviewed_at), "reject_reason": d.reject_reason}
    return out


# ---------------------------------------------------------------- ảnh tải lên
def open_image(raw, formats, bad_file, bad_format):
    """Mở và giải mã trọn vẹn một ảnh tải lên. Tệp cắt cụt hoặc bung ra quá nhiều điểm ảnh bị từ chối ngay tại đây (422),
    không để lỗi đến lúc chạy AI hay tạo ảnh thu nhỏ."""
    too_big = invalid(f"Ảnh quá lớn: tối đa {config.MAX_IMAGE_PIXELS // 1_000_000} triệu điểm ảnh")
    try:
        image = Image.open(io.BytesIO(raw))
        if image.format == "MPO":            # ảnh điện thoại chụp HDR: tệp JPEG có kèm khung phụ
            image.format = "JPEG"
        if image.format not in formats:
            raise invalid(bad_format)
        if image.width * image.height > config.MAX_IMAGE_PIXELS:
            raise too_big
        image.load()
    except Image.DecompressionBombError:
        raise too_big
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise invalid(bad_file)
    return image


# ---------------------------------------------------------------- quyền trên ca
def visible_cases():
    """Điều kiện SQL cho mọi truy vấn liệt kê hoặc đếm ca. DEMO_MODE=false thì bỏ ca mẫu Derm7pt đã tạo từ trước: ảnh của
    bộ dữ liệu không được hiện trên web công khai (NT-5, NF-09)."""
    return [] if config.DEMO_MODE else [Case.is_demo.is_(False)]


def hidden_case(case):
    """Bản của visible_cases() cho một ca đã tải: ca mẫu khi DEMO_MODE=false coi như không tồn tại."""
    return case.is_demo and not config.DEMO_MODE


def get_case(db, case_id):
    case = db.get(Case, case_id)
    if case is None or hidden_case(case):
        raise not_found("Không tìm thấy ca khám")
    return case


def can_read(user, case):
    if user.role == "admin":
        return True
    if user.role == "patient":
        return case.patient_id == user.id                                   # R-1
    return case.doctor_id == user.id or case.status == "pending"            # bác sĩ: ca được giao hoặc ca chờ


def read_case(db, request, user, case_id):
    case = get_case(db, case_id)
    if not can_read(user, case):
        if user.role == "patient":   # không để lộ ca của người khác tồn tại hay không (TC-17)
            forbid(request, user, target_type="case", target_id=case_id)
            raise not_found("Không tìm thấy ca khám")
        raise forbid(request, user, "Bạn không có quyền xem ca này", "case", case_id)
    return case


def ai_case(db, request, user, case_id):
    """Ca mà người dùng được xem dữ liệu AI: bác sĩ phụ trách hoặc quản trị (R-2)."""
    case = get_case(db, case_id)
    if user.role == "admin" or (user.role == "doctor" and case.doctor_id == user.id):
        return case
    raise forbid(request, user, "Bạn không có quyền xem kết quả AI của ca này", "case", case_id)


def editable_case(db, request, user, case_id):
    """Ca bác sĩ được sửa (R-4): ca của mình và chưa kết luận / chưa huỷ."""
    case = get_case(db, case_id)
    if user.role != "doctor" or case.doctor_id != user.id:
        raise forbid(request, user, "Chỉ bác sĩ phụ trách mới được sửa ca này", "case", case_id)
    if case.status in ("finalized", "cancelled"):
        raise ApiError(409, "CASE_LOCKED", "Ca đã kết luận hoặc đã huỷ, không sửa được")
    return case


def current_ai(db, case):
    return db.scalars(select(AIResult).where(AIResult.case_id == case.id, AIResult.is_current.is_(True))
                      .order_by(AIResult.id.desc())).first()


def next_code(db, column, kind):
    """Mã tiếp theo trong năm, ví dụ CA-2026-0009 (ca khám) hoặc BA-2026-0003 (hồ sơ)."""
    connection = db.connection()
    if connection.dialect.name == "sqlite" and not connection.connection.driver_connection.in_transaction:
        # Giữ quyền ghi trước khi đọc số lớn nhất: hai người cùng tạo một lúc thì người sau chờ, không nhận trùng mã.
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    prefix = f"{kind}-{datetime.now().year}-"
    last = db.scalar(select(column).where(column.like(prefix + "%"))
                     .order_by(func.length(column).desc(), column.desc()).limit(1))
    return f"{prefix}{int(last[len(prefix):]) + 1 if last else 1:04d}"


# ---------------------------------------------------------------- JSON của ca
def report_json(report, for_patient=False):
    if report is None:
        return None
    out = {"final_diagnosis": report.final_diagnosis,
           "final_diagnosis_vi": CLASS_NAMES_VI.get(report.final_diagnosis or "", None),
           "other_diagnosis": report.other_diagnosis, "description": report.description,
           "recommendation": report.recommendation, "follow_up_date": iso(report.follow_up_date),
           "status": report.status, "signed_at": iso(report.signed_at), "updated_at": iso(report.updated_at),
           "doctor_name": report.doctor.full_name if report.doctor else None}
    if not for_patient:   # R-2: bệnh nhân không thấy số liệu AI
        out.update({"ai_prediction_initial": report.ai_prediction_initial,
                    "ai_prediction_after": report.ai_prediction_after,
                    "verified_snapshot": report.verified_snapshot, "disagrees_with_ai": report.disagrees_with_ai})
    return out


def case_json(db, case, user, detail=False):
    patient = case.patient
    profile = patient.patient_profile if patient else None
    out = {"id": case.id, "code": case.code, "status": case.status, "lesion_location": case.lesion_location,
           "duration_text": case.duration_text, "symptoms": case.symptoms or [], "patient_note": case.patient_note,
           "is_demo": case.is_demo, "created_at": iso(case.created_at), "assigned_at": iso(case.assigned_at),
           "finalized_at": iso(case.finalized_at), "updated_at": iso(case.updated_at),
           "patient": {"id": patient.id, "full_name": patient.full_name,
                       "age": age_of(profile.date_of_birth) if profile else None,
                       "sex": profile.sex if profile else None},
           "doctor": {"id": case.doctor.id, "full_name": case.doctor.full_name} if case.doctor else None}
    is_patient = user.role == "patient"
    if not is_patient:
        result = current_ai(db, case)
        out["ai_suggestion"] = result.initial_results["ga_ecbm"]["prediction"] if result else None
        out["verified_count"] = len(case.current_verified or {})
    report = case.report
    if is_patient:
        out["report"] = report_json(report, for_patient=True) if report and report.status == "signed" else None
    else:
        out["report"] = report_json(report)
    if detail:
        out["images"] = [{"id": im.id, "image_type": im.image_type, "width": im.width, "height": im.height,
                          "original_name": im.original_name, "created_at": iso(im.created_at),
                          "uploaded_by_role": "patient" if im.uploaded_by == case.patient_id else "doctor"}
                         for im in case.images]
        if not is_patient and profile:
            out["patient"]["medical_history"] = profile.medical_history
    return out


def review_history(db, case):
    rows = db.scalars(select(ConceptReview).where(ConceptReview.case_id == case.id)
                      .order_by(ConceptReview.id.desc())).all()
    names = {u.id: u.full_name for u in db.scalars(select(User).where(
        User.id.in_({r.doctor_id for r in rows}))).all()} if rows else {}
    return [{"id": r.id, "group": r.group_name, "ai_state": r.ai_state, "from": r.previous_state,
             "to": r.new_state, "action": r.action, "doctor": names.get(r.doctor_id),
             "created_at": iso(r.created_at), "ai_result_id": r.ai_result_id} for r in rows]
