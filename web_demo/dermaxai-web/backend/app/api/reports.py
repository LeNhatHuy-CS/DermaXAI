"""API-RP: kết luận của bác sĩ (UC-11, UC-12)."""
from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..ai_service import ai
from ..db import get_db, utcnow
from ..models import FINAL_DIAGNOSES, Report, User
from ..security import ApiError, audit, client_ip, conflict, current_user, invalid, notify, require_roles
from ..services import current_ai, editable_case, read_case, report_json

router = APIRouter(tags=["reports"])


class ReportIn(BaseModel):
    final_diagnosis: Optional[str] = None
    other_diagnosis: Optional[str] = Field(default=None, max_length=255)
    description: Optional[str] = Field(default=None, max_length=8000)
    recommendation: Optional[str] = Field(default=None, max_length=8000)
    follow_up_date: Optional[date] = None


def _apply(report, body):
    if body.final_diagnosis is not None and body.final_diagnosis not in FINAL_DIAGNOSES:
        raise invalid("Chẩn đoán cuối không hợp lệ")
    report.final_diagnosis = body.final_diagnosis
    report.other_diagnosis = body.other_diagnosis if body.final_diagnosis == "OTHER" else None
    report.description = body.description
    report.recommendation = body.recommendation
    report.follow_up_date = body.follow_up_date


@router.get("/cases/{case_id}/report")
def get_report(case_id: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    case = read_case(db, request, user, case_id)
    report = case.report
    if user.role == "patient":                       # R-3: chỉ thấy kết luận đã ký
        if report is None or report.status != "signed":
            return None
        return report_json(report, for_patient=True)
    return report_json(report)


@router.put("/cases/{case_id}/report")
def save_draft(case_id: int, body: ReportIn, request: Request, user: User = Depends(require_roles("doctor")),
               db: Session = Depends(get_db)):
    case = editable_case(db, request, user, case_id)
    if case.status == "assigned":
        raise conflict("Cần tải ảnh soi da và có kết quả AI trước khi viết kết luận", "NO_AI_RESULT")
    report = case.report or Report(case_id=case.id, doctor_id=user.id, status="draft")
    if case.report is None:
        db.add(report)
    _apply(report, body)
    report.doctor_id = user.id
    if case.status == "analyzed":
        case.status = "reviewing"
    audit("report_draft", user.id, "case", case.id, ip=client_ip(request), db=db)
    db.commit()
    db.refresh(report)
    return report_json(report)


@router.post("/cases/{case_id}/report/sign")
def sign(case_id: int, body: ReportIn, request: Request, user: User = Depends(require_roles("doctor")),
         db: Session = Depends(get_db)):
    case = editable_case(db, request, user, case_id)
    if case.status not in ("analyzed", "reviewing"):
        raise conflict("Cần tải ảnh soi da và có kết quả AI trước khi ký kết luận", "NO_AI_RESULT")
    if not body.final_diagnosis:
        raise invalid("Chọn chẩn đoán cuối trước khi ký")
    if body.final_diagnosis == "OTHER" and not (body.other_diagnosis or "").strip():
        raise invalid("Ghi rõ chẩn đoán khi chọn \"Khác\"")
    result = current_ai(db, case)
    if result is None:
        raise conflict("Ca chưa có kết quả AI", "NO_AI_RESULT")
    verified = dict(case.current_verified or {})
    try:
        ga_now = ai.intervene(result, verified, ["ga_ecbm"])["ga_ecbm"] if verified \
            else result.initial_results["ga_ecbm"]
    except Exception:  # noqa: BLE001
        raise ApiError(503, "AI_UNAVAILABLE", "AI tạm thời lỗi, vui lòng thử lại sau")
    report = case.report or Report(case_id=case.id, doctor_id=user.id)
    if case.report is None:
        db.add(report)
    _apply(report, body)
    # Ảnh chụp trạng thái lúc ký (UC-11 bước 4)
    report.doctor_id = user.id
    report.ai_prediction_initial = result.initial_results["ga_ecbm"]["prediction"]
    report.ai_prediction_after = ga_now["prediction"]
    report.verified_snapshot = verified
    report.ga_result_snapshot = {"initial": result.initial_results["ga_ecbm"], "after": ga_now}
    report.disagrees_with_ai = body.final_diagnosis != ga_now["prediction"]
    report.status = "signed"
    report.signed_at = utcnow()
    case.status = "finalized"
    case.finalized_at = report.signed_at
    notify(db, [case.patient_id], "case_finalized", f"Ca {case.code} đã có kết luận của bác sĩ", case_id=case.id)
    audit("report_sign", user.id, "case", case.id,
          {"final_diagnosis": body.final_diagnosis, "ai_after": ga_now["prediction"],
           "disagrees_with_ai": report.disagrees_with_ai}, client_ip(request), db=db)
    db.commit()
    db.refresh(report)
    return report_json(report)
