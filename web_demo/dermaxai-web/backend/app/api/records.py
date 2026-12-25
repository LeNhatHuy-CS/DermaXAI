"""Hồ sơ bệnh án ngoại trú da liễu: tạo / sửa / xem / xoá, xuất Word (.docx) và Excel (.xlsx).

Bố cục theo các mục thường gặp của bệnh án ngoại trú (hành chính, lý do khám, bệnh sử, tiền sử, khám, cận lâm sàng,
chẩn đoán có mã ICD-10, điều trị, hẹn tái khám) cộng phần riêng của da liễu: týp da Fitzpatrick, mô tả tổn thương và
tiêu chí ABCDE. Hồ sơ chỉ chứa nội dung do bác sĩ ghi; không chứa số liệu AI (bệnh nhân cũng xem được hồ sơ của mình).
"""
import re
import secrets
from datetime import date
from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from .. import ooxml
from ..db import get_db, utcnow
from ..models import Case, PatientProfile, PatientRecord, Report, User
from ..security import ApiError, audit, client_ip, current_user, forbid, invalid, not_found
from ..services import CLASS_NAMES_VI, age_of, iso, local_text, visible_cases
from .auth import EMAIL_RE

router = APIRouter(prefix="/records", tags=["records"])

# (khoá, nhãn tiếng Việt, nhãn tiếng Anh, kiểu) theo từng mục. Kiểu: text, area, date, select:<a|b>, check, num
SCHEMA = [
    ("admin", "I. Hành chính", "I. Administrative", [
        ("occupation", "Nghề nghiệp", "Occupation", "text"),
        ("ethnicity", "Dân tộc", "Ethnicity", "text"),
        ("address", "Địa chỉ", "Address", "text"),
        ("insurance_no", "Số thẻ BHYT", "Health insurance no.", "text"),
        ("contact_name", "Người liên hệ khi cần", "Emergency contact", "text"),
        ("contact_phone", "Số điện thoại người liên hệ", "Emergency contact phone", "text"),
    ]),
    ("reason", "II. Lý do khám", "II. Reason for visit", [
        ("chief_complaint", "Lý do khám", "Chief complaint", "area"),
    ]),
    ("history", "III. Bệnh sử và tiền sử", "III. History", [
        ("present_illness", "Bệnh sử", "History of present illness", "area"),
        ("past_skin", "Tiền sử bệnh da", "Past skin conditions", "area"),
        ("past_medical", "Tiền sử bệnh khác", "Other medical history", "area"),
        ("allergies", "Dị ứng (thuốc, thức ăn)", "Allergies (drugs, food)", "text"),
        ("medications", "Thuốc đang dùng", "Current medication", "text"),
        ("family_history", "Tiền sử gia đình (ung thư da, u hắc tố)", "Family history (skin cancer, melanoma)", "area"),
        ("skin_type", "Týp da Fitzpatrick", "Fitzpatrick skin type", "select:I|II|III|IV|V|VI"),
        ("sun_exposure", "Phơi nắng, bỏng nắng", "Sun exposure, sunburns", "text"),
    ]),
    ("exam", "IV. Khám", "IV. Examination", [
        ("pulse", "Mạch (lần/phút)", "Pulse (bpm)", "num"),
        ("temperature", "Nhiệt độ (°C)", "Temperature (°C)", "num"),
        ("blood_pressure", "Huyết áp (mmHg)", "Blood pressure (mmHg)", "text"),
        ("weight", "Cân nặng (kg)", "Weight (kg)", "num"),
        ("height", "Chiều cao (cm)", "Height (cm)", "num"),
        ("general", "Khám toàn thân", "General examination", "area"),
        ("lesion_location", "Vị trí tổn thương", "Lesion location", "text"),
        ("lesion_count", "Số lượng tổn thương", "Number of lesions", "text"),
        ("lesion_size", "Kích thước lớn nhất (mm)", "Largest diameter (mm)", "num"),
        ("lesion_morphology", "Hình thái (dát, sẩn, mảng, nốt, loét...)", "Morphology (macule, papule, plaque, nodule, ulcer...)", "text"),
        ("lesion_color", "Màu sắc", "Colour", "text"),
        ("lesion_border", "Bờ tổn thương", "Border", "text"),
        ("lesion_surface", "Bề mặt", "Surface", "text"),
        ("abcde_a", "A — Không đối xứng", "A — Asymmetry", "check"),
        ("abcde_b", "B — Bờ không đều", "B — Irregular border", "check"),
        ("abcde_c", "C — Nhiều màu", "C — Colour variation", "check"),
        ("abcde_d", "D — Đường kính > 6 mm", "D — Diameter > 6 mm", "check"),
        ("abcde_e", "E — Thay đổi theo thời gian", "E — Evolving", "check"),
    ]),
    ("tests", "V. Cận lâm sàng", "V. Investigations", [
        ("dermoscopy", "Soi da", "Dermoscopy", "area"),
        ("pathology", "Mô bệnh học / sinh thiết", "Histopathology / biopsy", "area"),
        ("other_tests", "Xét nghiệm khác", "Other tests", "area"),
    ]),
    ("diagnosis", "VI. Chẩn đoán", "VI. Diagnosis", [
        ("dx_preliminary", "Chẩn đoán sơ bộ", "Preliminary diagnosis", "text"),
        ("dx_differential", "Chẩn đoán phân biệt", "Differential diagnosis", "text"),
        ("dx_final", "Chẩn đoán xác định", "Final diagnosis", "text"),
        ("icd10", "Mã ICD-10", "ICD-10 code", "text"),
    ]),
    ("plan", "VII. Điều trị và theo dõi", "VII. Treatment and follow-up", [
        ("treatment", "Hướng điều trị", "Treatment plan", "area"),
        ("prognosis", "Tiên lượng", "Prognosis", "text"),
        ("advice", "Lời dặn", "Advice", "area"),
        ("follow_up_date", "Ngày hẹn tái khám", "Follow-up date", "date"),
    ]),
]
FIELDS = {key: kind for _, _, _, items in SCHEMA for key, _, _, kind in items}
ICD10_HINTS = [("C43", "U hắc tố ác tính của da", "Malignant melanoma of skin"),
               ("C44", "U ác tính khác của da (gồm BCC)", "Other malignant neoplasms of skin (incl. BCC)"),
               ("D22", "Nốt ruồi hắc tố", "Melanocytic naevi"),
               ("L82", "Dày sừng tiết bã", "Seborrhoeic keratosis"),
               ("D23", "U lành khác của da", "Other benign neoplasms of skin"),
               ("D48.5", "U da không rõ tính chất", "Neoplasm of uncertain behaviour: skin")]
SEX = {"vi": {"male": "Nam", "female": "Nữ", "other": "Khác"}, "en": {"male": "Male", "female": "Female", "other": "Other"}}
# Nhãn trong file danh sách ca, cùng cách gọi với giao diện (i18n/vi.ts, en.ts).
CASE_STATUS = {"vi": {"pending": "Chờ tiếp nhận", "assigned": "Đã tiếp nhận", "analyzed": "AI đã phân tích",
                      "reviewing": "Đang đánh giá", "finalized": "Đã kết luận", "cancelled": "Đã huỷ"},
               "en": {"pending": "Waiting for intake", "assigned": "Accepted", "analyzed": "AI analysed",
                      "reviewing": "Under review", "finalized": "Diagnosed", "cancelled": "Cancelled"}}
LOCATION = {"vi": {"head_neck": "Đầu - cổ", "trunk": "Thân", "upper_limb": "Chi trên", "lower_limb": "Chi dưới",
                   "palm_sole": "Lòng bàn tay / chân", "genital": "Sinh dục", "other": "Khác"},
            "en": {"head_neck": "Head and neck", "trunk": "Trunk", "upper_limb": "Upper limb", "lower_limb": "Lower limb",
                   "palm_sole": "Palm / sole", "genital": "Genital", "other": "Other"}}


def _clean(data):
    out = {}
    for key, value in (data or {}).items():
        kind = FIELDS.get(key)
        if kind is None or value in (None, ""):
            continue
        if kind == "check":
            out[key] = bool(value)
        elif kind == "num":
            try:
                out[key] = float(value)
            except (TypeError, ValueError):
                raise invalid(f"Giá trị số không hợp lệ: {key}")
        elif kind == "date":
            try:
                out[key] = date.fromisoformat(str(value)).isoformat()
            except ValueError:
                raise invalid(f"Ngày không hợp lệ: {key}")
        elif kind.startswith("select:"):
            if value not in kind[7:].split("|"):
                raise invalid(f"Giá trị không hợp lệ: {key}")
            out[key] = value
        else:
            out[key] = str(value)[:5000]
    return out


# ---------------------------------------------------------------- quyền
def _doctor_patient_ids(db, doctor):
    return select(Case.patient_id).where(Case.doctor_id == doctor.id)


def _can_access(db, user, record=None, patient_id=None):
    pid = record.patient_id if record else patient_id
    if user.role == "admin":
        return True
    if user.role == "patient":
        return pid == user.id
    if record is not None and record.created_by == user.id:
        return True
    return db.scalar(select(func.count()).select_from(Case).where(Case.doctor_id == user.id, Case.patient_id == pid)) > 0


def _load(db, request, user, record_id, write=False):
    record = db.get(PatientRecord, record_id)
    if record is None:
        raise not_found("Không tìm thấy hồ sơ")
    if not _can_access(db, user, record) or (write and user.role == "patient"):
        raise forbid(request, user, "Bạn không có quyền với hồ sơ này", "record", record_id)
    return record


def _patient_json(p):
    prof = p.patient_profile
    return {"id": p.id, "full_name": p.full_name, "email": p.email if not p.email.endswith(".invalid") else None,
            "date_of_birth": iso(prof.date_of_birth) if prof else None, "age": age_of(prof.date_of_birth) if prof else None,
            "sex": prof.sex if prof else None, "phone": prof.phone if prof else None,
            "medical_history": prof.medical_history if prof else None, "is_fake": prof.is_fake if prof else True}


def _cases(db, patient_id, user):
    rows = db.scalars(select(Case).where(Case.patient_id == patient_id, *visible_cases())
                      .order_by(Case.created_at.desc())).all()
    out = []
    for c in rows:
        report = c.report if c.report and c.report.status == "signed" else None
        out.append({"id": c.id, "code": c.code, "status": c.status, "created_at": iso(c.created_at),
                    "doctor_name": c.doctor.full_name if c.doctor else None,
                    "final_diagnosis": report.final_diagnosis if report else None,
                    "other_diagnosis": report.other_diagnosis if report else None,
                    "signed_at": iso(report.signed_at) if report else None,
                    "recommendation": report.recommendation if report else None,
                    "can_open": user.role != "patient" and (user.role == "admin" or c.doctor_id == user.id)})
    return out


def _record_json(db, record, user, detail=False):
    out = {"id": record.id, "record_no": record.record_no, "patient": _patient_json(record.patient),
           "created_at": iso(record.created_at), "updated_at": iso(record.updated_at),
           "created_by_name": _name(db, record.created_by), "updated_by_name": _name(db, record.updated_by),
           "dx_final": (record.data or {}).get("dx_final"), "icd10": (record.data or {}).get("icd10"),
           "case_count": _case_count(db, record.patient_id),
           "can_edit": user.role != "patient"}
    if detail:
        out["data"] = record.data or {}
        out["cases"] = _cases(db, record.patient_id, user)
    return out


def _case_count(db, patient_id):
    return db.scalar(select(func.count()).select_from(Case).where(Case.patient_id == patient_id, *visible_cases()))


def _name(db, user_id):
    u = db.get(User, user_id) if user_id else None
    return u.full_name if u else None


def _next_no(db):
    year = utcnow().year
    prefix = f"BA-{year}-"
    last = db.scalar(select(func.max(PatientRecord.record_no)).where(PatientRecord.record_no.like(f"{prefix}%")))
    n = int(last.rsplit("-", 1)[1]) + 1 if last else 1
    return f"{prefix}{n:04d}"


# ---------------------------------------------------------------- API
@router.get("/schema")
def schema(user: User = Depends(current_user)):
    return {"sections": [{"key": k, "label_vi": vi, "label_en": en,
                          "fields": [{"key": f, "label_vi": a, "label_en": b, "kind": kind} for f, a, b, kind in items]}
                         for k, vi, en, items in SCHEMA],
            "icd10": [{"code": c, "vi": vi, "en": en} for c, vi, en in ICD10_HINTS]}


@router.get("")
def list_records(q: Optional[str] = None, page: int = 1, page_size: int = 20, user: User = Depends(current_user),
                 db: Session = Depends(get_db)):
    if user.role == "patient":
        raise ApiError(403, "FORBIDDEN", "Bạn không có quyền thực hiện thao tác này")
    page, page_size = max(page, 1), min(max(page_size, 1), 100)
    query = select(PatientRecord).join(User, User.id == PatientRecord.patient_id)
    if user.role == "doctor":
        query = query.where(or_(PatientRecord.created_by == user.id, PatientRecord.patient_id.in_(_doctor_patient_ids(db, user))))
    if q:
        like = f"%{q.strip()}%"
        query = query.where(or_(User.full_name.ilike(like), PatientRecord.record_no.ilike(like), User.email.ilike(like)))
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.scalars(query.order_by(PatientRecord.updated_at.desc()).offset((page - 1) * page_size).limit(page_size)).all()
    return {"items": [_record_json(db, r, user) for r in rows], "total": total, "page": page, "page_size": page_size}


@router.get("/candidates")
def candidates(q: Optional[str] = None, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Bệnh nhân chưa có hồ sơ mà người dùng được phép lập hồ sơ (bác sĩ: bệnh nhân có ca do mình khám)."""
    if user.role == "patient":
        raise ApiError(403, "FORBIDDEN", "Bạn không có quyền thực hiện thao tác này")
    query = select(User).where(User.role == "patient", User.status == "active",
                               User.id.not_in(select(PatientRecord.patient_id)))
    if user.role == "doctor":
        query = query.where(User.id.in_(_doctor_patient_ids(db, user)))
    if q:
        like = f"%{q.strip()}%"
        query = query.where(or_(User.full_name.ilike(like), User.email.ilike(like)))
    return [_patient_json(u) for u in db.scalars(query.order_by(User.full_name).limit(50)).all()]


@router.get("/mine")
def my_record(user: User = Depends(current_user), db: Session = Depends(get_db)):
    if user.role != "patient":
        raise ApiError(403, "FORBIDDEN", "Chỉ bệnh nhân xem được hồ sơ của mình ở đây")
    record = db.scalar(select(PatientRecord).where(PatientRecord.patient_id == user.id))
    return _record_json(db, record, user, detail=True) if record else None


class NewPatientIn(BaseModel):
    full_name: str = Field(min_length=1, max_length=255)
    date_of_birth: Optional[date] = None
    sex: Optional[str] = None
    phone: Optional[str] = Field(default=None, max_length=20)
    email: Optional[str] = None


class CreateIn(BaseModel):
    patient_id: Optional[int] = None
    new_patient: Optional[NewPatientIn] = None
    data: dict = {}


@router.post("", status_code=201)
def create_record(body: CreateIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if user.role == "patient":
        raise ApiError(403, "FORBIDDEN", "Bạn không có quyền thực hiện thao tác này")
    if body.new_patient:
        np = body.new_patient
        if np.sex not in (None, "", "male", "female", "other"):
            raise invalid("Giới tính không hợp lệ")
        email = (np.email or "").strip().lower()
        if email:
            if not EMAIL_RE.match(email):
                raise invalid("Email không hợp lệ")
            if db.scalar(select(User).where(User.email == email)):
                raise ApiError(409, "EMAIL_TAKEN", "Email đã được sử dụng")
        else:   # bệnh nhân khám trực tiếp, chưa có tài khoản đăng nhập
            email = f"walkin-{secrets.token_hex(6)}@no-login.invalid"
        from ..security import hash_password
        patient = User(email=email, password_hash=hash_password(secrets.token_urlsafe(24)), full_name=np.full_name.strip(),
                       role="patient", status="active")
        db.add(patient)
        db.flush()
        db.add(PatientProfile(user_id=patient.id, date_of_birth=np.date_of_birth, sex=np.sex or None, phone=np.phone,
                              is_fake=True))
        db.flush()
        db.refresh(patient)
    else:
        patient = db.get(User, body.patient_id or 0)
        if patient is None or patient.role != "patient":
            raise not_found("Không tìm thấy bệnh nhân")
        if not _can_access(db, user, patient_id=patient.id):
            raise forbid(request, user, "Bạn chỉ lập hồ sơ cho bệnh nhân có ca do mình khám", "user", patient.id)
        if db.scalar(select(PatientRecord).where(PatientRecord.patient_id == patient.id)):
            raise ApiError(409, "RECORD_EXISTS", "Bệnh nhân này đã có hồ sơ")
    record = PatientRecord(record_no=_next_no(db), patient_id=patient.id, data=_clean(body.data), created_by=user.id,
                           updated_by=user.id)
    db.add(record)
    db.flush()
    audit("record_create", user.id, "record", record.id, {"patient_id": patient.id}, client_ip(request), db=db)
    db.commit()
    db.refresh(record)
    return _record_json(db, record, user, detail=True)


@router.get("/export")
def export_list(request: Request, lang: str = "vi", user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Danh sách hồ sơ (một dòng / hồ sơ, đủ mọi trường) ra Excel."""
    if user.role == "patient":
        raise ApiError(403, "FORBIDDEN", "Bạn không có quyền thực hiện thao tác này")
    en = lang == "en"
    query = select(PatientRecord)
    if user.role == "doctor":
        query = query.where(or_(PatientRecord.created_by == user.id, PatientRecord.patient_id.in_(_doctor_patient_ids(db, user))))
    rows = db.scalars(query.order_by(PatientRecord.record_no)).all()
    fields = [(k, b if en else a) for _, _, _, items in SCHEMA for k, a, b, _ in items]
    head = ["Record no." if en else "Số hồ sơ", "Patient" if en else "Bệnh nhân", "Date of birth" if en else "Ngày sinh",
            "Sex" if en else "Giới", "Phone" if en else "Điện thoại"] + [f[1] for f in fields] + [
        "Cases" if en else "Số ca", "Updated" if en else "Cập nhật"]
    table = [head]
    for r in rows:
        p = _patient_json(r.patient)
        table.append([r.record_no, p["full_name"], p["date_of_birth"] or "", SEX["en" if en else "vi"].get(p["sex"] or "", ""),
                      p["phone"] or ""] + [_fmt((r.data or {}).get(k), FIELDS[k], en) for k, _ in fields] + [
            _case_count(db, r.patient_id), local_text(r.updated_at)])
    widths = [14, 26, 12, 8, 14] + [22] * len(fields) + [8, 17]
    content = ooxml.xlsx([("Records" if en else "Ho so", table, widths)])
    audit("record_export", user.id, "record", None, {"format": "xlsx", "count": len(rows)}, client_ip(request), db=db)
    db.commit()
    return _download(content, f"ho-so-benh-an-{date.today().isoformat()}.xlsx", "xlsx")


@router.get("/{record_id}")
def get_record(record_id: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return _record_json(db, _load(db, request, user, record_id), user, detail=True)


class UpdateIn(BaseModel):
    data: dict
    patient: Optional[NewPatientIn] = None


@router.put("/{record_id}")
def update_record(record_id: int, body: UpdateIn, request: Request, user: User = Depends(current_user),
                  db: Session = Depends(get_db)):
    record = _load(db, request, user, record_id, write=True)
    record.data = _clean(body.data)
    if body.patient:   # sửa phần hành chính của bệnh nhân (họ tên, ngày sinh, giới, điện thoại)
        p = record.patient
        if body.patient.sex not in (None, "", "male", "female", "other"):
            raise invalid("Giới tính không hợp lệ")
        p.full_name = body.patient.full_name.strip()
        prof = p.patient_profile or PatientProfile(user_id=p.id, is_fake=True)
        prof.date_of_birth, prof.sex, prof.phone = body.patient.date_of_birth, body.patient.sex or None, body.patient.phone
        db.add(prof)
    record.updated_by = user.id
    record.updated_at = utcnow()
    audit("record_update", user.id, "record", record.id, None, client_ip(request), db=db)
    db.commit()
    db.refresh(record)
    return _record_json(db, record, user, detail=True)


@router.delete("/{record_id}")
def delete_record(record_id: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    record = _load(db, request, user, record_id, write=True)
    if user.role != "admin" and record.created_by != user.id:
        raise forbid(request, user, "Chỉ người lập hồ sơ hoặc quản trị viên được xoá", "record", record.id)
    audit("record_delete", user.id, "record", record.id, {"record_no": record.record_no}, client_ip(request), db=db)
    db.delete(record)
    db.commit()
    return {"message": "Đã xoá hồ sơ"}


# ---------------------------------------------------------------- xuất tệp
def _fmt(value, kind, en):
    if value in (None, ""):
        return ""
    if kind == "check":
        return ("Yes" if en else "Có") if value else ("No" if en else "Không")
    if kind == "num":
        return f"{value:g}"
    if kind == "date":
        y, m, d = str(value).split("-")
        return f"{d}/{m}/{y}"
    return str(value)


def _download(content, filename, kind):
    mime = {"xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}[kind]
    ascii_name = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
    return Response(content, media_type=mime, headers={
        "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"})


@router.get("/{record_id}/export")
def export_record(record_id: int, request: Request, format: str = "docx", lang: str = "vi",
                  user: User = Depends(current_user), db: Session = Depends(get_db)):
    record = _load(db, request, user, record_id)
    if format not in ("docx", "xlsx"):
        raise invalid("format phải là docx hoặc xlsx")
    en = lang == "en"
    p = _patient_json(record.patient)
    data = record.data or {}
    cases = _cases(db, record.patient_id, user)
    sex = SEX["en" if en else "vi"].get(p["sex"] or "", "")
    dob = _fmt(p["date_of_birth"], "date", en) if p["date_of_birth"] else ""
    L = (lambda vi, e: e) if en else (lambda vi, e: vi)
    ident = [(L("Họ và tên", "Full name"), p["full_name"]), (L("Ngày sinh", "Date of birth"), dob),
             (L("Tuổi", "Age"), str(p["age"]) if p["age"] is not None else ""), (L("Giới tính", "Sex"), sex),
             (L("Điện thoại", "Phone"), p["phone"] or ""), (L("Email", "Email"), p["email"] or "")]
    status_vi = {"pending": "Chờ tiếp nhận", "assigned": "Đã tiếp nhận", "analyzed": "Đang khám", "reviewing": "Đang khám",
                 "finalized": "Đã kết luận", "cancelled": "Đã huỷ"}
    status_en = {"pending": "Waiting", "assigned": "Accepted", "analyzed": "In examination", "reviewing": "In examination",
                 "finalized": "Diagnosed", "cancelled": "Cancelled"}

    def dx(c):
        if not c["final_diagnosis"]:
            return ""
        if c["final_diagnosis"] == "OTHER":
            return c["other_diagnosis"] or L("Khác", "Other")
        return c["final_diagnosis"] if en else f'{c["final_diagnosis"]} — {CLASS_NAMES_VI.get(c["final_diagnosis"], "")}'

    case_rows = [[c["code"], local_text(c["created_at"], "%Y-%m-%d"), (status_en if en else status_vi).get(c["status"], c["status"]),
                  c["doctor_name"] or "", dx(c), local_text(c["signed_at"], "%Y-%m-%d")] for c in cases]
    case_head = [L("Mã ca", "Case"), L("Ngày gửi", "Submitted"), L("Trạng thái", "Status"), L("Bác sĩ", "Doctor"),
                 L("Kết luận", "Diagnosis"), L("Ngày ký", "Signed")]
    note = L("Dữ liệu demo phục vụ khoá luận, bệnh nhân là người giả. Không dùng cho chẩn đoán thật.",
             "Demo data for a thesis; the patient is fictitious. Not for real diagnosis.")
    filename_base = f"{record.record_no}-{re.sub(r'[^0-9A-Za-zÀ-ỹ]+', '-', p['full_name']).strip('-')}"

    if format == "xlsx":
        sheet1 = [[L("Mục", "Section"), L("Trường", "Field"), L("Nội dung", "Value")]]
        sheet1 += [[L("I. Hành chính", "I. Administrative"), k, v] for k, v in ident]
        for _, svi, sen, items in SCHEMA:
            for key, a, b, kind in items:
                sheet1.append([sen if en else svi, b if en else a, _fmt(data.get(key), kind, en)])
        content = ooxml.xlsx([(L("Ho so", "Record"), sheet1, [26, 40, 70]),
                              (L("Ca kham", "Cases"), [case_head] + case_rows, [14, 12, 16, 24, 34, 12])])
    else:
        doc = ooxml.Docx(title=f"{record.record_no} {p['full_name']}")
        doc.para(runs=[("DermaXAI · " + L("Phòng khám da liễu (demo)", "Dermatology clinic (demo)"), {"bold": True, "size": 10}),
                       ("\t" + L("Số hồ sơ: ", "Record no.: ") + record.record_no, {"size": 10})], space_after=40)
        doc.heading(L("BỆNH ÁN NGOẠI TRÚ DA LIỄU", "DERMATOLOGY OUTPATIENT RECORD"), 0)
        doc.para(note, italic=True, size=9, align="center", color="6A7480", space_after=160)
        doc.heading(L("I. Hành chính", "I. Administrative"), 1)
        admin_items = [(b if en else a, _fmt(data.get(k), kind, en)) for k, a, b, kind in SCHEMA[0][3]]
        rows = ident + admin_items
        doc.table([[rows[i][0], rows[i][1], rows[i + 1][0] if i + 1 < len(rows) else "", rows[i + 1][1] if i + 1 < len(rows) else ""]
                   for i in range(0, len(rows), 2)], widths=[1800, 2700, 1800, 2700])
        for _, svi, sen, items in SCHEMA[1:]:
            filled = [(b if en else a, _fmt(data.get(k), kind, en), kind) for k, a, b, kind in items]
            if not any(v for _, v, _ in filled):
                continue
            doc.heading(sen if en else svi, 1)
            checks = [(lab, v) for lab, v, kind in filled if kind == "check" and v]
            for lab, v, kind in filled:
                if kind != "check" and v:
                    doc.para(runs=[(lab + ": ", {"bold": True}), (v, {})])
            if checks:
                doc.table([[lab, v] for lab, v in checks], widths=[5400, 3600], label_col=True)
        doc.heading(L("VIII. Các lần khám trên hệ thống", "VIII. Visits in the system"), 1)
        if case_rows:
            doc.table([case_head] + case_rows, widths=[1300, 1200, 1400, 1900, 2200, 1000], header=True)
        else:
            doc.para(L("Chưa có ca khám.", "No visits yet."), italic=True)
        doc.para("", space_after=240)
        signer = _name(db, record.updated_by) or ""
        doc.para(runs=[(L("Cập nhật lần cuối: ", "Last updated: "), {"size": 10}),
                       (local_text(record.updated_at), {"size": 10})], align="right")
        doc.para(L("Bác sĩ ghi hồ sơ", "Recording physician"), bold=True, align="right", space_after=600)
        doc.para(signer, align="right")
        content = doc.bytes()
    audit("record_export", user.id, "record", record.id, {"format": format}, client_ip(request), db=db)
    db.commit()
    return _download(content, f"{filename_base}.{format}", format)


# ---------------------------------------------------------------- xuất danh sách ca, tìm nhanh
extra = APIRouter(tags=["records"])


@extra.get("/export/cases")
def export_cases(request: Request, lang: str = "vi", user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Danh sách ca ra Excel: bác sĩ xuất ca của mình, quản trị xuất mọi ca."""
    if user.role == "patient":
        raise ApiError(403, "FORBIDDEN", "Bạn không có quyền thực hiện thao tác này")
    en = lang == "en"
    tongue = "en" if en else "vi"
    query = select(Case).where(*visible_cases())
    if user.role == "doctor":
        query = query.where(Case.doctor_id == user.id)
    rows = db.scalars(query.order_by(Case.created_at.desc())).all()
    L = (lambda vi, e: e) if en else (lambda vi, e: vi)
    head = [L("Mã ca", "Case"), L("Ngày gửi", "Submitted"), L("Trạng thái", "Status"), L("Bệnh nhân", "Patient"),
            L("Tuổi", "Age"), L("Giới", "Sex"), L("Vị trí", "Location"), L("Bác sĩ", "Doctor"), L("Ca mẫu", "Sample"),
            L("AI ban đầu", "AI initial"), L("AI sau sửa", "AI after"), L("Kết luận", "Diagnosis"),
            L("Khác AI", "Differs from AI"), L("Ngày ký", "Signed")]
    table = [head]
    for c in rows:
        prof = c.patient.patient_profile
        r = c.report if c.report and c.report.status == "signed" else None
        table.append([c.code, local_text(c.created_at), CASE_STATUS[tongue].get(c.status, c.status), c.patient.full_name,
                      age_of(prof.date_of_birth) if prof and prof.date_of_birth else "",
                      SEX[tongue].get(prof.sex if prof else "", ""), LOCATION[tongue].get(c.lesion_location or "", c.lesion_location or ""),
                      c.doctor.full_name if c.doctor else "", L("Có", "Yes") if c.is_demo else "",
                      r.ai_prediction_initial if r else "", r.ai_prediction_after if r else "",
                      (r.other_diagnosis or r.final_diagnosis) if r else "",
                      (L("Có", "Yes") if r.disagrees_with_ai else L("Không", "No")) if r else "",
                      local_text(r.signed_at, "%Y-%m-%d") if r else ""])
    content = ooxml.xlsx([(L("Ca kham", "Cases"), table, [15, 17, 16, 26, 6, 7, 18, 24, 8, 10, 10, 14, 10, 12])])
    audit("case_export", user.id, "case", None, {"count": len(rows)}, client_ip(request), db=db)
    db.commit()
    return _download(content, f"danh-sach-ca-{date.today().isoformat()}.xlsx", "xlsx")


@extra.get("/search")
def search(q: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Tìm nhanh (Ctrl+K): ca, hồ sơ, người dùng (quản trị) theo quyền của người dùng."""
    q = q.strip()
    if len(q) < 2:
        return {"cases": [], "records": [], "users": []}
    like = f"%{q}%"
    cq = select(Case).join(User, Case.patient_id == User.id).where(
        or_(Case.code.ilike(like), User.full_name.ilike(like)), *visible_cases())
    if user.role == "patient":
        cq = cq.where(Case.patient_id == user.id)
    elif user.role == "doctor":
        cq = cq.where(or_(Case.doctor_id == user.id, Case.status == "pending"))
    cases = [{"id": c.id, "code": c.code, "status": c.status, "patient_name": c.patient.full_name}
             for c in db.scalars(cq.order_by(Case.created_at.desc()).limit(6)).all()]
    records, users = [], []
    if user.role != "patient":
        rq = select(PatientRecord).join(User, User.id == PatientRecord.patient_id).where(
            or_(User.full_name.ilike(like), PatientRecord.record_no.ilike(like)))
        if user.role == "doctor":
            rq = rq.where(or_(PatientRecord.created_by == user.id, PatientRecord.patient_id.in_(_doctor_patient_ids(db, user))))
        records = [{"id": r.id, "record_no": r.record_no, "patient_name": r.patient.full_name}
                   for r in db.scalars(rq.limit(5)).all()]
    if user.role == "admin":
        users = [{"id": u.id, "full_name": u.full_name, "email": u.email, "role": u.role}
                 for u in db.scalars(select(User).where(User.status != "deleted", or_(User.full_name.ilike(like), User.email.ilike(like))).limit(5)).all()]
    return {"cases": cases, "records": records, "users": users}
