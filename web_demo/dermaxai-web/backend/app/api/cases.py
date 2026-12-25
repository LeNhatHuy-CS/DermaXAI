"""API-CA, API-IM: ca khám và ảnh (UC-04, UC-05, UC-06)."""
import hashlib
import io
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from .. import config
from ..ai_service import AIUnavailable, ai
from ..db import get_db, utcnow
from ..models import (AIResult, Case, CaseImage, LESION_LOCATIONS, SYMPTOMS, User)
from ..security import (ApiError, audit, client_ip, conflict, current_user, forbid, invalid, not_found, notify,
                        require_roles)
from ..services import (EDITABLE_STATUSES, case_json, editable_case, get_case, hidden_case, next_code, open_image,
                        read_case, visible_cases)

router = APIRouter(tags=["cases"])


class CaseIn(BaseModel):
    lesion_location: str
    duration_text: Optional[str] = Field(default=None, max_length=100)
    symptoms: List[str] = []
    patient_note: Optional[str] = Field(default=None, max_length=4000)


class AssignIn(BaseModel):
    doctor_id: int


# ---------------------------------------------------------------- tạo, xem
@router.post("/cases", status_code=201)
def create_case(body: CaseIn, request: Request, user: User = Depends(require_roles("patient")),
                db: Session = Depends(get_db)):
    if body.lesion_location not in LESION_LOCATIONS:
        raise invalid("Vị trí tổn thương không hợp lệ")
    if any(s not in SYMPTOMS for s in body.symptoms):
        raise invalid("Triệu chứng không hợp lệ")
    case = Case(code=next_code(db, Case.code, "CA"), patient_id=user.id, status="pending",
                lesion_location=body.lesion_location, duration_text=body.duration_text,
                symptoms=sorted(set(body.symptoms)), patient_note=body.patient_note, current_verified={})
    db.add(case)
    db.flush()
    doctors = db.scalars(select(User.id).where(User.role == "doctor", User.status == "active")).all()
    notify(db, doctors, "case_new", f"Ca mới {case.code} đang chờ tiếp nhận", case_id=case.id)
    audit("case_create", user.id, "case", case.id, {"code": case.code}, client_ip(request), db=db)
    db.commit()
    return case_json(db, case, user, detail=True)


@router.get("/cases")
def list_cases(request: Request, status: Optional[str] = None, scope: str = "mine", q: Optional[str] = None,
               is_demo: Optional[bool] = None, page: int = 1, page_size: int = 20,
               user: User = Depends(current_user), db: Session = Depends(get_db)):
    page, page_size = max(page, 1), min(max(page_size, 1), 200)
    visible = visible_cases()
    query = select(Case).where(*visible)
    if user.role == "patient":
        query = query.where(Case.patient_id == user.id)
    elif user.role == "doctor":
        if scope == "pool":
            query = query.where(Case.status == "pending")
        else:
            query = query.where(Case.doctor_id == user.id)
    elif scope == "pool":
        query = query.where(Case.status == "pending")
    if status:
        query = query.where(Case.status.in_(status.split(",")))
    if is_demo is not None:
        query = query.where(Case.is_demo.is_(is_demo))
    if q:
        like = f"%{q.strip()}%"
        query = query.join(User, Case.patient_id == User.id).where(or_(Case.code.ilike(like),
                                                                        User.full_name.ilike(like)))
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.scalars(query.order_by(Case.created_at.desc(), Case.id.desc())
                      .offset((page - 1) * page_size).limit(page_size)).all()
    # Số ca theo trạng thái (đầu trang S-06 / S-03).
    base = select(Case.status, func.count()).where(*visible).group_by(Case.status)
    if user.role == "patient":
        base = base.where(Case.patient_id == user.id)
    elif user.role == "doctor":
        base = base.where(Case.doctor_id == user.id)
    counts = dict(db.execute(base).all())
    counts["pool"] = db.scalar(select(func.count()).select_from(Case).where(Case.status == "pending", *visible)) \
        if user.role != "patient" else None
    return {"items": [case_json(db, c, user) for c in rows], "total": total, "page": page,
            "page_size": page_size, "counts": counts}


@router.get("/cases/{case_id}")
def case_detail(case_id: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return case_json(db, read_case(db, request, user, case_id), user, detail=True)


# ---------------------------------------------------------------- chuyển trạng thái
@router.post("/cases/{case_id}/claim")
def claim(case_id: int, request: Request, user: User = Depends(require_roles("doctor")),
          db: Session = Depends(get_db)):
    get_case(db, case_id)
    now = utcnow()
    # Cập nhật có điều kiện: hai bác sĩ cùng nhận thì chỉ một người thành công (TC-05).
    changed = db.execute(update(Case).where(Case.id == case_id, Case.status == "pending")
                         .values(status="assigned", doctor_id=user.id, assigned_at=now, updated_at=now)).rowcount
    if not changed:
        db.rollback()
        raise conflict("Ca đã có người nhận", "ALREADY_CLAIMED")
    case = db.get(Case, case_id)
    db.refresh(case)
    notify(db, [case.patient_id], "case_assigned", f"Ca {case.code} đã được tiếp nhận",
           f"Bác sĩ phụ trách: {user.full_name}.", case.id)
    audit("case_claim", user.id, "case", case.id, ip=client_ip(request), db=db)
    db.commit()
    return case_json(db, case, user, detail=True)


@router.post("/cases/{case_id}/assign")
def assign(case_id: int, body: AssignIn, request: Request, user: User = Depends(require_roles("admin")),
           db: Session = Depends(get_db)):
    case = get_case(db, case_id)
    if case.status not in ("pending", "assigned", "analyzed", "reviewing"):
        raise conflict("Ca đã kết luận hoặc đã huỷ")
    doctor = db.get(User, body.doctor_id)
    if doctor is None or doctor.role != "doctor" or doctor.status != "active":
        raise invalid("Bác sĩ không tồn tại hoặc chưa hoạt động")
    previous = case.doctor_id
    case.doctor_id, case.assigned_at = doctor.id, utcnow()
    # Chuyển sang bác sĩ khác: giữ trạng thái, kết quả AI và các khái niệm đã xác minh để bác sĩ mới làm tiếp (mục 6.2).
    if case.status == "pending":
        case.status = "assigned"
    notify(db, [doctor.id], "case_assigned_doctor", f"Bạn được giao ca {case.code}", case_id=case.id)
    notify(db, [case.patient_id], "case_assigned", f"Ca {case.code} đã được tiếp nhận",
           f"Bác sĩ phụ trách: {doctor.full_name}.", case.id)
    audit("case_assign", user.id, "case", case.id, {"from": previous, "to": doctor.id}, client_ip(request), db=db)
    db.commit()
    return case_json(db, case, user, detail=True)


@router.post("/cases/{case_id}/cancel")
def cancel(case_id: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    case = read_case(db, request, user, case_id)
    if user.role == "patient":
        if case.status != "pending":
            raise conflict("Chỉ huỷ được yêu cầu đang chờ tiếp nhận")
    elif user.role == "admin":
        if case.status in ("finalized", "cancelled"):
            raise conflict("Ca đã kết luận hoặc đã huỷ")
    else:
        raise forbid(request, user, target_type="case", target_id=case_id)
    case.status = "cancelled"
    if user.role == "admin":
        notify(db, [case.patient_id], "case_cancelled", f"Ca {case.code} đã bị huỷ", case_id=case.id)
    audit("case_cancel", user.id, "case", case.id, ip=client_ip(request), db=db)
    db.commit()
    return case_json(db, case, user, detail=True)


# ---------------------------------------------------------------- ảnh
def read_image(raw):
    """Kiểm nội dung tệp (NF-06): phải là JPG/PNG mở được, cạnh ngắn >= 224 px."""
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise ApiError(413, "FILE_TOO_LARGE", "Ảnh lớn hơn 10 MB")
    image = open_image(raw, ("JPEG", "PNG"), "Tệp không phải ảnh JPG/PNG hợp lệ", "Chỉ nhận ảnh JPG hoặc PNG")
    if min(image.size) < config.MIN_IMAGE_SIDE:
        raise invalid(f"Ảnh quá nhỏ: cạnh ngắn phải từ {config.MIN_IMAGE_SIDE} px")
    return image


def store_image(db, case, raw, image, image_type, user, original_name):
    ext = ".jpg" if image.format == "JPEG" else ".png"
    folder = config.IMAGE_DIR / str(case.id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}{ext}"            # tên lưu là UUID (NF-06)
    path.write_bytes(raw)
    width, height = ImageOps.exif_transpose(image).size           # theo hướng hiển thị, không phải hướng lưu trong tệp
    record = CaseImage(case_id=case.id, uploaded_by=user.id, image_type=image_type,
                       file_path=str(path.relative_to(config.STORAGE_DIR).as_posix()),
                       original_name=(original_name or "")[:255] or None,
                       mime_type="image/jpeg" if ext == ".jpg" else "image/png", width=width,
                       height=height, size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    db.add(record)
    db.flush()
    return record


def run_ai(db, raw, user, case_id=None, ip=None):
    """Chạy analyze() trên ảnh soi da khi CHƯA ghi gì vào CSDL; save_ai() lưu kết quả sau. Lỗi mô hình -> 503.

    SQLite chỉ cho một người ghi mỗi lúc. Nếu ghi dòng ảnh trước rồi mới chạy AI thì quyền ghi bị giữ suốt mấy giây AI chạy:
    người khác phải chờ, chờ quá lâu thì gặp lỗi 500 "database is locked"."""
    user_id = user.id
    db.rollback()                # trả kết nối trong lúc chờ AI; đọc case, user sau đó là đọc lại từ CSDL
    try:
        return ai.analyze(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        error = str(exc) if isinstance(exc, AIUnavailable) else f"{type(exc).__name__}: {exc}"
        audit("ai_error", user_id, "case", case_id, {"error": error}, ip)
        raise ApiError(503, "AI_UNAVAILABLE", "AI tạm thời lỗi, vui lòng thử lại sau")


def save_ai(db, case, record, analysis, user, ip=None):
    """Lưu kết quả của run_ai() vào ai_results và đặt lại bảng khái niệm."""
    case_cache, results, live = analysis
    db.execute(update(AIResult).where(AIResult.case_id == case.id).values(is_current=False))
    result = AIResult(case_id=case.id, image_id=record.id, model_version=config.MODEL_VERSION,
                      checkpoint_sha256=ai.checkpoint_sha256(), case_cache=case_cache, initial_results=results,
                      is_current=True)
    db.add(result)
    db.flush()
    ai.remember(result.id, live)
    case.current_verified = {}
    case.status = "analyzed"
    audit("ai_analyze", user.id, "case", case.id,
          {"ai_result_id": result.id, "image_id": record.id, "ga_ecbm": results["ga_ecbm"]["prediction"],
           "analyze_ms": results["ga_ecbm"].get("analyze_ms")}, ip, db=db)
    return result


@router.post("/cases/{case_id}/images", status_code=201)
def upload_image(case_id: int, request: Request, file: UploadFile = File(...),
                 image_type: str = Form(...), user: User = Depends(current_user),
                 db: Session = Depends(get_db)):
    # Hàm thường (không async): FastAPI chạy trong threadpool nên analyze() không chặn vòng lặp sự kiện.
    if image_type not in ("dermoscopy", "clinical"):
        raise invalid("image_type phải là dermoscopy hoặc clinical")
    raw = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    case = get_case(db, case_id)
    ip = client_ip(request)
    if user.role == "patient":
        if case.patient_id != user.id:
            forbid(request, user, target_type="case", target_id=case_id)
            raise not_found("Không tìm thấy ca khám")
        if image_type != "clinical":                                  # NT-6
            raise forbid(request, user, "Bệnh nhân chỉ tải được ảnh lâm sàng", "case", case_id)
        if case.status in ("finalized", "cancelled"):
            raise conflict("Ca đã kết luận hoặc đã huỷ")
        if sum(1 for im in case.images if im.image_type == "clinical") >= 3:
            raise invalid("Mỗi ca tối đa 3 ảnh lâm sàng")
    elif user.role == "doctor":
        if case.doctor_id != user.id:
            raise forbid(request, user, "Chỉ bác sĩ phụ trách mới tải ảnh cho ca này", "case", case_id)
        if case.status not in EDITABLE_STATUSES:
            raise conflict("Ca đã kết luận hoặc đã huỷ, không tải ảnh được", "CASE_LOCKED")
    else:
        raise forbid(request, user, target_type="case", target_id=case_id)

    image = read_image(raw)
    analysis = None
    if image_type == "dermoscopy":
        analysis = run_ai(db, raw, user, case_id, ip)          # lỗi mô hình: ca giữ trạng thái cũ, ảnh không lưu (UC-06 A2)
        case = editable_case(db, request, user, case_id)       # trong lúc AI chạy, ca có thể đã bị huỷ hoặc chuyển bác sĩ
    record = store_image(db, case, raw, image, image_type, user, file.filename)
    audit("image_upload", user.id, "case", case.id, {"image_id": record.id, "image_type": image_type}, ip, db=db)
    out = {"image": {"id": record.id, "image_type": image_type, "width": record.width, "height": record.height}}
    if analysis:
        result = save_ai(db, case, record, analysis, user, ip)
        out["ai_result_id"] = result.id
        out["results"] = result.initial_results
    db.commit()
    out["case"] = case_json(db, case, user, detail=True)
    return out


def image_for(db, request, user, image_id):
    record = db.get(CaseImage, image_id)
    if record is None or hidden_case(record.case):
        raise not_found("Không tìm thấy ảnh")
    case = record.case
    allowed = (user.role == "admin" or (user.role == "patient" and case.patient_id == user.id)
               or (user.role == "doctor" and (case.doctor_id == user.id or case.status == "pending")))
    if not allowed:                                                           # R-5
        forbid(request, user, target_type="image", target_id=image_id)
        raise not_found("Không tìm thấy ảnh")
    return record


@router.get("/images/{image_id}")
def get_image(image_id: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    record = image_for(db, request, user, image_id)
    return FileResponse(config.STORAGE_DIR / record.file_path, media_type=record.mime_type,
                        headers={"Cache-Control": "private, max-age=3600"})


@router.get("/images/{image_id}/thumbnail")
def get_thumbnail(image_id: int, request: Request, user: User = Depends(current_user),
                  db: Session = Depends(get_db)):
    record = image_for(db, request, user, image_id)
    source = config.STORAGE_DIR / record.file_path
    thumb = source.with_name(source.stem + "_256.jpg")
    if not thumb.exists():
        with Image.open(source) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")      # ảnh điện thoại xoay bằng EXIF: xoay theo như trình duyệt
            im.thumbnail((256, 256))
            im.save(thumb, "JPEG", quality=85)
    return FileResponse(thumb, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
