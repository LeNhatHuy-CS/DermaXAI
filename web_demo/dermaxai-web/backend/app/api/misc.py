"""API-NT (thông báo) và API-ST (thống kê, UC-13, UC-16)."""
from datetime import date, datetime, time
from typing import Optional

from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from ..ai_service import CLASSES, CONCEPT_NAMES
from ..db import get_db
from ..models import AIResult, Case, Notification, Report, User
from ..security import current_user, forbid, not_found, require_roles
from ..services import iso, visible_cases

router = APIRouter(tags=["misc"])


# ---------------------------------------------------------------- thông báo
def _own_notifications(user):
    """Thông báo của người dùng. Ca mẫu đang ẩn (DEMO_MODE=false) thì bỏ cả thông báo của nó, vì bấm vào sẽ báo không thấy ca."""
    where = [Notification.user_id == user.id]
    if visible_cases():
        where.append(or_(Notification.case_id.is_(None),
                         Notification.case_id.in_(select(Case.id).where(*visible_cases()))))
    return where


@router.get("/notifications")
def notifications(unread: bool = False, limit: int = 50, user: User = Depends(current_user),
                  db: Session = Depends(get_db)):
    query = select(Notification).where(*_own_notifications(user))
    if unread:
        query = query.where(Notification.is_read.is_(False))
    rows = db.scalars(query.order_by(Notification.id.desc()).limit(min(max(limit, 1), 200))).all()
    unread_count = db.scalar(select(func.count()).select_from(Notification)
                             .where(*_own_notifications(user), Notification.is_read.is_(False)))
    return {"items": [{"id": n.id, "type": n.type, "title": n.title, "body": n.body, "case_id": n.case_id,
                       "is_read": n.is_read, "created_at": iso(n.created_at)} for n in rows],
            "unread": unread_count}


@router.post("/notifications/read-all")
def read_all(user: User = Depends(current_user), db: Session = Depends(get_db)):
    db.execute(update(Notification).where(Notification.user_id == user.id).values(is_read=True))
    db.commit()
    return {"ok": True}


@router.post("/notifications/{notification_id}/read")
def read_one(notification_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    n = db.get(Notification, notification_id)
    if n is None or n.user_id != user.id:
        raise not_found("Không tìm thấy thông báo")
    n.is_read = True
    db.commit()
    return {"ok": True}


# ---------------------------------------------------------------- thống kê
def _scope(request, user, doctor_id):
    if user.role == "doctor":
        if doctor_id not in (None, user.id):
            raise forbid(request, user, "Bác sĩ chỉ xem được thống kê của mình")
        return user.id
    return doctor_id


@router.get("/stats/overview")
def overview(request: Request, doctor_id: Optional[int] = None, include_demo: bool = True,
             user: User = Depends(require_roles("doctor", "admin")), db: Session = Depends(get_db)):
    doctor_id = _scope(request, user, doctor_id)
    visible = visible_cases()
    query = select(Case.status, func.count()).where(*visible).group_by(Case.status)
    if doctor_id:
        query = query.where(Case.doctor_id == doctor_id)
    if not include_demo:
        query = query.where(Case.is_demo.is_(False))
    by_status = dict(db.execute(query).all())
    return {"total": sum(by_status.values()), "by_status": by_status,
            "pool": db.scalar(select(func.count()).select_from(Case).where(Case.status == "pending", *visible))}


@router.get("/stats/agreement")
def agreement(request: Request, doctor_id: Optional[int] = None, date_from: Optional[date] = None,
              date_to: Optional[date] = None, include_demo: bool = True,
              user: User = Depends(require_roles("doctor", "admin")), db: Session = Depends(get_db)):
    doctor_id = _scope(request, user, doctor_id)
    query = (select(Case, Report).join(Report, Report.case_id == Case.id)
             .where(Case.status == "finalized", Report.status == "signed", *visible_cases()))
    if doctor_id:
        query = query.where(Case.doctor_id == doctor_id)
    if not include_demo:
        query = query.where(Case.is_demo.is_(False))
    if date_from:
        query = query.where(Report.signed_at >= datetime.combine(date_from, time.min))
    if date_to:
        query = query.where(Report.signed_at <= datetime.combine(date_to, time.max))
    rows = db.execute(query).all()

    groups = {g: {"confirm": 0, "correct": 0} for g in CONCEPT_NAMES}
    labels = list(CLASSES) + ["OTHER"]
    matrix_initial = {a: {d: 0 for d in labels} for a in CLASSES}
    matrix_after = {a: {d: 0 for d in labels} for a in CLASSES}
    same_initial = same_after = verified_total = 0
    durations = []
    for case, report in rows:
        # Lần chốt cuối của mỗi nhóm = trạng thái trong bảng khái niệm lúc ký, so với GA-ECBM đoán ban đầu.
        result = db.scalars(select(AIResult).where(AIResult.case_id == case.id, AIResult.is_current.is_(True))
                            .order_by(AIResult.id.desc())).first()
        initial_concepts = (result.initial_results["ga_ecbm"]["concepts"] if result else {}) or {}
        snapshot = report.verified_snapshot or {}
        verified_total += len(snapshot)
        for group, state in snapshot.items():
            if group in groups and group in initial_concepts:
                key = "confirm" if state == initial_concepts[group]["prediction"] else "correct"
                groups[group][key] += 1
        final = report.final_diagnosis or "OTHER"
        if report.ai_prediction_initial in matrix_initial:
            matrix_initial[report.ai_prediction_initial][final] += 1
            same_initial += final == report.ai_prediction_initial
        if report.ai_prediction_after in matrix_after:
            matrix_after[report.ai_prediction_after][final] += 1
            same_after += final == report.ai_prediction_after
        if case.assigned_at and report.signed_at:
            durations.append((report.signed_at - case.assigned_at).total_seconds() / 60)
    n = len(rows)
    return {
        "finalized": n,
        "concepts": [{"group": g, **v, "rate": (v["confirm"] / (v["confirm"] + v["correct"]))
                      if v["confirm"] + v["correct"] else None} for g, v in groups.items()],
        "diagnosis_agree_initial": same_initial / n if n else None,
        "diagnosis_agree_after": same_after / n if n else None,
        "avg_verified_groups": verified_total / n if n else None,
        "avg_minutes_to_sign": sum(durations) / len(durations) if durations else None,
        "matrix_initial": matrix_initial, "matrix_after": matrix_after, "labels": labels,
    }
