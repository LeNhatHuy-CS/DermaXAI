"""Cấu hình đọc từ biến môi trường. Mọi đường dẫn mặc định tính từ vị trí thư mục dự án."""
import os
import secrets
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parents[2]          # dermaxai-web/
BACKEND_ROOT = WEB_ROOT / "backend"


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_path(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


# Gói AI (infer.py, dx5/, checkpoints/). Mặc định là thư mục web_demo_kit chứa dermaxai-web.
AI_KIT_DIR = _env_path("AI_KIT_DIR", WEB_ROOT.parent)
# Thư mục Derm7pt (chứa release_v0/). Chỉ dùng cho ca mẫu khi DEMO_MODE bật.
DERM7PT_DIR = _env_path("DERM7PT_DIR", AI_KIT_DIR / "Derm7pt")
STORAGE_DIR = _env_path("STORAGE_DIR", WEB_ROOT / "storage")
IMAGE_DIR = STORAGE_DIR / "images"
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{(STORAGE_DIR / 'dermaxai.db').as_posix()}")
FRONTEND_DIST = _env_path("FRONTEND_DIST", WEB_ROOT / "frontend" / "dist")

# DEMO_MODE=false khi đưa lên mạng: tắt ca mẫu Derm7pt và ẩn cả những ca mẫu đã tạo trước đó (NT-5, NF-09).
DEMO_MODE = _env_bool("DEMO_MODE", True)
# SHOW_RESET_LINK=true: trang "Quên mật khẩu" hiện luôn liên kết đặt lại. Ai biết email cũng đổi được mật khẩu của
# tài khoản đó, nên mặc định tắt (liên kết chỉ nằm trong nhật ký máy chủ). DEMO_MODE=false thì luôn tắt.
SHOW_RESET_LINK = _env_bool("SHOW_RESET_LINK", False)
# AI_FAKE=true: dùng mô hình giả, không cần PyTorch / checkpoint (chỉ cho test tự động).
AI_FAKE = _env_bool("AI_FAKE", False)
AI_DEVICE = os.environ.get("AI_DEVICE", "auto")

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", "60"))
JWT_REMEMBER_MINUTES = int(os.environ.get("JWT_REMEMBER_MINUTES", str(7 * 24 * 60)))   # "Ghi nhớ đăng nhập"
RESET_TOKEN_MINUTES = 30
MAX_AVATAR_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MIN_IMAGE_SIDE = 224
MAX_IMAGE_PIXELS = 50_000_000          # đủ cho ảnh điện thoại 48 MP; tệp nhỏ vẫn có thể bung ra hàng trăm triệu điểm ảnh
LOGIN_MAX_FAILURES = 5
LOGIN_LOCK_MINUTES = 15
MODEL_VERSION = "dx5-b3isic512-seed42"


def jwt_secret():
    """Khoá ký JWT: lấy từ JWT_SECRET, nếu không có thì sinh một lần và lưu trong storage/ (không commit)."""
    value = os.environ.get("JWT_SECRET")
    if value:
        return value
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = STORAGE_DIR / ".jwt_secret"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(48), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()
