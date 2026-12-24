"""API-AI: kết quả, sửa khái niệm, xem thử, phân rã, thử sửa lần lượt, thông tin mô hình (UC-07..UC-10, UC-15)."""
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .. import config, thesis_data
from ..ai_service import CLASSES, CONCEPT_NAMES, CONCEPT_STATES, MODEL_KEYS, AIUnavailable, ai, validate_verified
from ..db import get_db
from ..models import ConceptReview, User
from ..security import ApiError, audit, client_ip, conflict, current_user, invalid, require_roles
from ..services import ai_case, current_ai, editable_case, review_history

router = APIRouter(tags=["ai"])


class VerifiedIn(BaseModel):
    verified: Dict[str, str] = {}


class PreviewIn(BaseModel):
    verified: Dict[str, str] = {}
    models: Optional[List[str]] = None


class ExplainIn(BaseModel):
    verified: Dict[str, str] = {}
    target: Optional[str] = None
    rival: Optional[str] = None


class SweepIn(BaseModel):
    states: Optional[Dict[str, str]] = None
    order: Optional[List[str]] = None
    target: Optional[str] = None


def _need_result(db, case):
    result = current_ai(db, case)
    if result is None:
        raise conflict("Ca chưa có ảnh soi da được AI phân tích", "NO_AI_RESULT")
    return result


def _check(verified):
    message = validate_verified(verified)
    if message:
        raise invalid(message)


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except AIUnavailable:
        raise ApiError(503, "AI_UNAVAILABLE", "AI tạm thời lỗi, vui lòng thử lại sau")
    except ValueError as exc:                     # tên nhóm / trạng thái / lớp sai -> 422 (mục 4.2)
        raise invalid(str(exc))


def _check_classes(*names):
    for name in names:
        if name is not None and name not in CLASSES:
            raise invalid(f"Lớp lạ: {name}. Có: {', '.join(CLASSES)}")


@router.get("/cases/{case_id}/ai")
def get_ai(case_id: int, request: Request, user: User = Depends(require_roles("doctor", "admin")),
           db: Session = Depends(get_db)):
    case = ai_case(db, request, user, case_id)
    result = _need_result(db, case)
    verified = case.current_verified or {}
    results = _call(ai.intervene, result, verified) if verified else result.initial_results
    explanation = _call(ai.explain, result, verified)
    return {"ai_result_id": result.id, "image_id": result.image_id, "model_version": result.model_version,
            "created_at": result.created_at.isoformat(), "device": ai.device,
            "initial_results": result.initial_results, "current_verified": verified, "results": results,
            "explanation": explanation, "history": review_history(db, case),
            "ground_truth": case.demo_ground_truth if case.is_demo else None,
            "case_status": case.status, "editable": user.role == "doctor" and case.status not in
            ("finalized", "cancelled")}


@router.put("/cases/{case_id}/concepts")
def update_concepts(case_id: int, body: VerifiedIn, request: Request,
                    user: User = Depends(require_roles("doctor", "admin")), db: Session = Depends(get_db)):
    case = editable_case(db, request, user, case_id)
    result = _need_result(db, case)
    verified = body.verified
    _check(verified)
    results = _call(ai.intervene, result, verified)
    explanation = _call(ai.explain, result, verified)
    initial = result.initial_results["ga_ecbm"]["concepts"]
    old = dict(case.current_verified or {})
    changes = []
    for group in CONCEPT_NAMES:                  # NT-3: ghi mọi thay đổi, mỗi nhóm một dòng
        before, after = old.get(group), verified.get(group)
        if before == after:
            continue
        ai_state = initial[group]["prediction"]
        action = "unset" if after is None else ("confirm" if after == ai_state else "correct")
        db.add(ConceptReview(case_id=case.id, ai_result_id=result.id, doctor_id=user.id, group_name=group,
                             ai_state=ai_state, previous_state=before, new_state=after, action=action))
        changes.append({"group": group, "action": action, "from": before, "to": after})
    case.current_verified = dict(verified)
    if changes and case.status == "analyzed":
        case.status = "reviewing"
    if changes:
        audit("concept_update", user.id, "case", case.id,
              {"changes": changes, "ga_ecbm": results["ga_ecbm"]["prediction"], "k": len(verified)},
              client_ip(request), db=db)
    db.commit()
    return {"case_status": case.status, "verified_count": len(verified), "current_verified": verified,
            "results": results, "explanation": explanation, "changes_logged": changes,
            "history": review_history(db, case)}


@router.post("/cases/{case_id}/ai/preview")
def preview(case_id: int, body: PreviewIn, request: Request,
            user: User = Depends(require_roles("doctor", "admin")), db: Session = Depends(get_db)):
    case = ai_case(db, request, user, case_id)
    result = _need_result(db, case)
    _check(body.verified)
    if body.models and any(m not in MODEL_KEYS for m in body.models):
        raise invalid(f"Mô hình lạ. Có: {', '.join(MODEL_KEYS)}")
    return {"results": _call(ai.intervene, result, body.verified, body.models),
            "explanation": _call(ai.explain, result, body.verified)}


@router.post("/cases/{case_id}/ai/explain")
def explain(case_id: int, body: ExplainIn, request: Request,
            user: User = Depends(require_roles("doctor", "admin")), db: Session = Depends(get_db)):
    case = ai_case(db, request, user, case_id)
    result = _need_result(db, case)
    _check(body.verified)
    _check_classes(body.target, body.rival)
    if body.target and body.target == body.rival:
        raise invalid("Hai lớp cần so phải khác nhau")
    return _call(ai.explain, result, body.verified, body.target, body.rival)


@router.post("/cases/{case_id}/ai/sweep")
def sweep(case_id: int, body: SweepIn, request: Request, user: User = Depends(require_roles("doctor", "admin")),
          db: Session = Depends(get_db)):
    case = ai_case(db, request, user, case_id)
    result = _need_result(db, case)
    states, target = body.states, body.target
    if states is None:   # ca mẫu: đáp án; ca thật: bảng bác sĩ đã xác minh
        states = dict(case.demo_ground_truth["concepts"]) if case.is_demo and case.demo_ground_truth \
            else dict(case.current_verified or {})
    if target is None:
        if case.is_demo and case.demo_ground_truth:
            target = case.demo_ground_truth["label"]
        elif case.report and case.report.final_diagnosis in CLASSES:
            target = case.report.final_diagnosis
        else:
            target = result.initial_results["ga_ecbm"]["prediction"]
    _check(states)
    _check_classes(target)
    if not states:
        raise invalid("Chưa có nhóm khái niệm nào để thử sửa lần lượt")
    out = _call(ai.sweep, result, states, body.order, target)
    out["source"] = "ground_truth" if body.states is None and case.is_demo else (
        "custom" if body.states is not None else "verified")
    return out


@router.get("/models")
def models_info(user: User = Depends(current_user)):
    manifest = ai.manifest.get("models", {})
    checkpoints = []
    for key in MODEL_KEYS:
        info = manifest.get(key, {})
        checkpoints.append({"key": key, **thesis_data.MODELS[key], "validation": info.get("validation"),
                            "selected_epoch": info.get("selected_epoch"),
                            "sha256": info.get("sha256")})
    return {"source": thesis_data.SOURCE, "main": thesis_data.MAIN, "intervention": thesis_data.INTERVENTION,
            "by_k": thesis_data.BY_K, "reading": thesis_data.READING, "limitations": thesis_data.LIMITATIONS,
            "checkpoints": checkpoints, "gate_w": manifest.get("ga_ecbm", {}).get("gate_w"),
            "manifest_source": ai.manifest.get("source"), "device": ai.device, "ai_ready": ai.ready,
            "concept_states": CONCEPT_STATES, "classes": list(CLASSES), "demo_mode": config.DEMO_MODE}
