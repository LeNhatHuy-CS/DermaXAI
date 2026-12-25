"""Trang Tổng quan: số liệu gọn theo vai trò (bệnh nhân / bác sĩ / quản trị) cho thẻ, vòng tiến độ, biểu đồ nhỏ và lịch hẹn.
Bệnh nhân không nhận số liệu AI (R-2)."""
from datetime import date, datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Case, PatientRecord, Report, User
from ..security import current_user
from ..services import iso, visible_cases

router = APIRouter(tags=["dashboard"])
DAYS = 14


def _series(db, column, where, days=DAYS):
    """Số bản ghi mỗi ngày trong `days` ngày gần nhất, tính theo ngày trên máy chủ như `today` (CSDL lưu giờ UTC)."""
    first = date.today() - timedelta(days=days - 1)
    start = datetime.combine(first, datetime.min.time()).astimezone(timezone.utc).replace(tzinfo=None)
    counts = [0] * days
    for stamp in db.scalars(select(column).where(column >= start, *where)):
        i = (stamp.replace(tzinfo=timezone.utc).astimezone().date() - first).days
        if i < days:
            counts[i] += 1
    return counts


def _case_scope(user):
    if user.role == "patient":
        return [Case.patient_id == user.id, *visible_cases()]
    if user.role == "doctor":
        return [Case.doctor_id == user.id, *visible_cases()]
    return visible_cases()


@router.get("/dashboard")
def dashboard(user: User = Depends(current_user), db: Session = Depends(get_db)):
    scope = _case_scope(user)
    counts = dict(db.execute(select(Case.status, func.count()).where(*scope).group_by(Case.status)).all())
    total = sum(counts.values())
    active = sum(counts.get(s, 0) for s in ("assigned", "analyzed", "reviewing"))
    finalized = counts.get("finalized", 0)
    denom = finalized + active + (counts.get("pending", 0) if user.role != "doctor" else 0)
    progress = round(100 * finalized / denom) if denom else 0

    signed_where = [Report.status == "signed", Report.case_id.in_(select(Case.id).where(*scope))]
    created = _series(db, Case.created_at, scope)
    signed = _series(db, Report.signed_at, signed_where)

    # lịch hẹn tái khám 14 ngày tới: từ kết luận đã ký và từ hồ sơ bệnh án
    today = date.today()
    until = today + timedelta(days=13)
    agenda = []
    rq = select(Report, Case).join(Case, Case.id == Report.case_id).where(
        Report.status == "signed", Report.follow_up_date >= today, Report.follow_up_date <= until, *scope)
    for rep, case in db.execute(rq).all():
        who = case.patient if user.role != "patient" else case.doctor       # bệnh nhân cần biết khám lại với ai
        agenda.append({"date": iso(rep.follow_up_date), "kind": "case", "title": who.full_name if who else case.code,
                       "sub": case.code, "to": (f"/patient/cases/{case.id}" if user.role == "patient" else f"/doctor/cases/{case.id}")})
    if True:
        rec_q = select(PatientRecord)
        if user.role == "doctor":
            rec_q = rec_q.where(or_(PatientRecord.created_by == user.id,
                                    PatientRecord.patient_id.in_(select(Case.patient_id).where(Case.doctor_id == user.id))))
        elif user.role == "patient":
            rec_q = rec_q.where(PatientRecord.patient_id == user.id)
        for rec in db.scalars(rec_q).all():
            d = (rec.data or {}).get("follow_up_date")
            if d and today.isoformat() <= d <= until.isoformat():
                agenda.append({"date": d, "kind": "record", "title": rec.patient.full_name, "sub": rec.record_no,
                               "to": "/patient/record" if user.role == "patient" else f"/records/{rec.id}"})
    agenda.sort(key=lambda a: a["date"])

    recent = []
    for c in db.scalars(select(Case).where(*scope).order_by(Case.created_at.desc()).limit(5)).all():
        recent.append({"id": c.id, "code": c.code, "status": c.status, "patient_name": c.patient.full_name,
                       "created_at": iso(c.created_at),
                       "to": f"/patient/cases/{c.id}" if user.role == "patient" else f"/doctor/cases/{c.id}"})

    out = {"role": user.role, "today": today.isoformat(), "days": DAYS, "counts": counts, "total": total,
           "active": active, "finalized": finalized, "progress": progress, "series": {"created": created, "signed": signed},
           "agenda": agenda[:8], "recent": recent}
    if user.role != "patient":
        rec_count = select(func.count()).select_from(PatientRecord)
        if user.role == "doctor":
            rec_count = rec_count.where(or_(PatientRecord.created_by == user.id,
                                            PatientRecord.patient_id.in_(select(Case.patient_id).where(Case.doctor_id == user.id))))
        out["records"] = db.scalar(rec_count)
        pool = [Case.status == "pending", *visible_cases()]
        out["pool"] = db.scalar(select(func.count()).select_from(Case).where(*pool))
        out["pool_series"] = _series(db, Case.created_at, pool)
    if user.role == "admin":
        out["users"] = dict(db.execute(select(User.role, func.count()).where(User.status == "active").group_by(User.role)).all())
        out["pending_doctors"] = db.scalar(select(func.count()).select_from(User).where(User.role == "doctor", User.status == "pending"))
        out["user_series"] = _series(db, User.created_at, [User.status != "deleted"])
    return out
