"""API-DM: ca mẫu từ tập validation Derm7pt (UC-18). Tắt hẳn khi DEMO_MODE=false (TC-20)."""
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import config
from ..ai_service import ai
from ..db import get_db, utcnow
from ..models import Case, PatientProfile, User
from ..security import ApiError, audit, client_ip, invalid, not_found, notify, require_roles
from ..services import case_json, next_case_code
from .cases import read_image, run_ai, store_image

router = APIRouter(prefix="/demo", tags=["demo"])


def demo_enabled():
    if not config.DEMO_MODE:
        raise not_found("Không tìm thấy")


def _cases():
    try:
        return ai.validation_cases()
    except Exception as exc:  # noqa: BLE001
        raise ApiError(503, "DERM7PT_MISSING", f"Không đọc được Derm7pt ở {config.DERM7PT_DIR}: {exc}")


def _find(source_index):
    for item in _cases():
        if item["source_index"] == source_index:
            return item
    raise not_found("Không có ca validation này")


class DemoCaseIn(BaseModel):
    patient_id: int
    doctor_id: Optional[int] = None


@router.get("/cases", dependencies=[Depends(demo_enabled)])
def list_demo(label: Optional[str] = None, user: User = Depends(require_roles("doctor", "admin")),
              db: Session = Depends(get_db)):
    items = _cases()
    first_mel = next((c["source_index"] for c in items if c["label"] == "MEL"), None)
    used = {row[0]: row[1] for row in db.execute(select(Case.demo_source_index, Case.code)
                                                  .where(Case.is_demo.is_(True))).all()}
    out = []
    for c in items:
        if label and c["label"] != label:
            continue
        out.append({"source_index": c["source_index"], "label": c["label"], "diagnosis": c["diagnosis"],
                    "concepts": c["concepts"],
                    "non_absent": sum(1 for s in c["concepts"].values() if s != "absent"),
                    "suggested": c["source_index"] == first_mel, "existing_case": used.get(c["source_index"])})
    return {"items": out, "total": len(out)}


@router.get("/cases/{source_index}/thumbnail", dependencies=[Depends(demo_enabled)])
def demo_thumbnail(source_index: int, user: User = Depends(require_roles("doctor", "admin"))):
    item = _find(source_index)
    cache_dir = config.STORAGE_DIR / "demo_thumbs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    thumb = cache_dir / f"{source_index}.jpg"
    if not thumb.exists():
        with Image.open(item["image_path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((256, 256))
            im.save(thumb, "JPEG", quality=85)
    return FileResponse(thumb, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/patients", dependencies=[Depends(demo_enabled)])
def demo_patients(user: User = Depends(require_roles("doctor", "admin")), db: Session = Depends(get_db)):
    rows = db.scalars(select(User).join(PatientProfile, PatientProfile.user_id == User.id)
                      .where(User.role == "patient", User.status == "active", PatientProfile.is_fake.is_(True))
                      .order_by(User.full_name)).all()
    return [{"id": u.id, "full_name": u.full_name, "email": u.email} for u in rows]


@router.post("/cases/{source_index}", status_code=201, dependencies=[Depends(demo_enabled)])
def create_demo_case(source_index: int, body: DemoCaseIn, request: Request,
                     user: User = Depends(require_roles("doctor", "admin")), db: Session = Depends(get_db)):
    item = _find(source_index)
    patient = db.get(User, body.patient_id)
    if patient is None or patient.role != "patient" or not (patient.patient_profile and patient.patient_profile.is_fake):
        raise invalid("Chỉ tạo ca mẫu cho bệnh nhân giả")
    doctor_id = user.id if user.role == "doctor" else body.doctor_id
    doctor = db.get(User, doctor_id) if doctor_id else None
    if doctor is None or doctor.role != "doctor" or doctor.status != "active":
        raise invalid("Chọn bác sĩ phụ trách đang hoạt động")
    raw = Path(item["image_path"]).read_bytes()
    image = read_image(raw)
    now = utcnow()
    case = Case(code=next_case_code(db), patient_id=patient.id, doctor_id=doctor.id, status="assigned",
                lesion_location="other", duration_text="Ca mẫu Derm7pt (validation)",
                symptoms=[], patient_note=f"Ca mẫu tạo từ Derm7pt, source_index {source_index}.",
                current_verified={}, is_demo=True, demo_source_index=source_index,
                demo_ground_truth={"label": item["label"], "diagnosis": item["diagnosis"],
                                   "concepts": item["concepts"]}, assigned_at=now)
    db.add(case)
    db.flush()
    record = store_image(db, case, raw, image, "dermoscopy", doctor, Path(item["image_path"]).name)
    try:
        run_ai(db, case, record, user, client_ip(request))
    except ApiError:
        db.rollback()
        raise
    notify(db, [patient.id], "case_assigned", f"Ca {case.code} đã được tiếp nhận",
           f"Bác sĩ phụ trách: {doctor.full_name}.", case.id)
    audit("demo_case_create", user.id, "case", case.id, {"source_index": source_index}, client_ip(request), db=db)
    db.commit()
    return case_json(db, case, user, detail=True)
