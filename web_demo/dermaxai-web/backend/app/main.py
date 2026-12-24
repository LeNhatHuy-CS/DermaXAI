"""Ứng dụng FastAPI: nạp mô hình AI một lần khi khởi động, phục vụ API /api/v1 và frontend đã build."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import config, thesis_data
from .ai_service import ai
from .api import account, admin, ai as ai_api, auth, cases, dashboard, demo, misc, records, reports
from .db import init_db
from .security import ApiError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_app):
    init_db()
    config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ai.load()
    yield


app = FastAPI(title="DermaXAI web demo", version="1.0", lifespan=lifespan, docs_url="/api/docs",
              openapi_url="/api/openapi.json")


def error(status, code, message, extra=None):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, **(extra or {})}})


@app.exception_handler(ApiError)
async def api_error(_request, exc: ApiError):
    return error(exc.status, exc.code, exc.message, exc.extra)


@app.exception_handler(RequestValidationError)
async def validation_error(_request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(p) for p in first.get("loc", []) if p not in ("body", "query", "path"))
    return error(422, "VALIDATION_ERROR", f"Dữ liệu không hợp lệ{(' ở ' + where) if where else ''}: "
                                          f"{first.get('msg', '')}")


@app.exception_handler(StarletteHTTPException)
async def http_error(_request, exc: StarletteHTTPException):
    codes = {401: "UNAUTHORIZED", 403: "FORBIDDEN", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}
    message = exc.detail if isinstance(exc.detail, str) else "Lỗi"
    if exc.status_code == 404 and message == "Not Found":
        message = "Không tìm thấy"
    return error(exc.status_code, codes.get(exc.status_code, "ERROR"), message)


PREFIX = "/api/v1"
for module in (auth, account, cases, ai_api, reports, misc, admin, demo, records, dashboard):
    app.include_router(module.router, prefix=PREFIX)
app.include_router(records.extra, prefix=PREFIX)


@app.get(PREFIX + "/health")
def health():
    return {"ok": True, "ai_ready": ai.ready, "device": ai.device, "ai_error": ai.error,
            "demo_mode": config.DEMO_MODE, "fake_ai": config.AI_FAKE}


@app.get(PREFIX + "/public/summary")
def public_summary():
    """Số liệu công khai của khoá luận cho trang giới thiệu (không cần đăng nhập)."""
    return {"source": thesis_data.SOURCE, "main": thesis_data.MAIN, "intervention": thesis_data.INTERVENTION,
            "by_k": thesis_data.BY_K, "reading": thesis_data.READING, "limitations": thesis_data.LIMITATIONS,
            "models": thesis_data.MODELS,
            "gate_w": ai.manifest.get("models", {}).get("ga_ecbm", {}).get("gate_w")}


# ---------------------------------------------------------------- frontend (SPA)
@app.get("/{path:path}", include_in_schema=False)
def spa(path: str, request: Request):
    if path.startswith("api/"):
        return error(404, "NOT_FOUND", "Không tìm thấy")
    dist = config.FRONTEND_DIST
    target = (dist / path).resolve()
    if path and target.is_file() and dist in target.parents:
        return FileResponse(target)
    index = dist / "index.html"
    if index.exists():
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return error(404, "FRONTEND_NOT_BUILT", "Chưa build frontend: chạy npm run build trong thư mục frontend")
