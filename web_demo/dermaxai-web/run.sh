#!/usr/bin/env bash
# Chạy web DermaXAI / GA-ECBM trên macOS hoặc Linux (một cổng duy nhất: http://127.0.0.1:8000). Windows dùng run.ps1.
#   ./run.sh                  build giao diện (nếu chưa có) rồi chạy máy chủ
#   ./run.sh --seed           tạo lại dữ liệu demo (XOÁ CSDL demo cũ) rồi chạy
#   ./run.sh --build          build lại giao diện rồi chạy (dùng sau khi kéo code mới)
# Chỉ định khác mặc định: --python <python>  --derm7pt <thư mục Derm7pt>  --port <cổng>
set -euo pipefail

web="$(cd "$(dirname "$0")" && pwd)"
kit="$(dirname "$web")"
root="$(dirname "$kit")"

seed=0
build=0
port=8000
python=""
derm7pt="${DERM7PT_DIR:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --seed) seed=1 ;;
    --build) build=1 ;;
    --python | --derm7pt | --port)
      if [ $# -lt 2 ]; then echo "Thiếu giá trị sau $1" >&2; exit 2; fi
      case "$1" in
        --python) python="$2" ;;
        --derm7pt) derm7pt="$2" ;;
        --port) port="$2" ;;
      esac
      shift ;;
    *) echo "Không có tuỳ chọn $1. Cách dùng ghi ở đầu file run.sh." >&2; exit 2 ;;
  esac
  shift
done

if [ -z "$python" ]; then
  python=python3
  for c in "$kit/.venv/bin/python" "$web/.venv/bin/python"; do
    if [ -x "$c" ]; then python="$c"; break; fi
  done
fi
if ! "$python" -c 'import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in ("torch", "fastapi", "uvicorn", "sqlalchemy", "httpx")))'; then
  echo "Thiếu thư viện Python ($python). Cài một lần:" >&2
  echo "  cd \"$kit\" && python3 -m venv .venv && .venv/bin/pip install -r dermaxai-web/backend/requirements.txt" >&2
  exit 1
fi

if [ -z "$derm7pt" ]; then
  for c in "$kit/Derm7pt" "$root/Derm7pt"; do
    if [ -d "$c/release_v0" ]; then derm7pt="$c"; break; fi
  done
fi
if [ -n "$derm7pt" ]; then
  export DERM7PT_DIR="$derm7pt"
else
  echo "Không thấy thư mục Derm7pt: ca mẫu sẽ không dùng được." >&2
fi
if [ ! -f "${AI_KIT_DIR:-$kit}/checkpoints/MANIFEST.json" ]; then
  echo "Không thấy ${AI_KIT_DIR:-$kit}/checkpoints: web vẫn mở được nhưng phần AI không chạy." >&2
fi

if [ "$build" = 1 ] || [ ! -f "$web/frontend/dist/index.html" ]; then
  if [ ! -d "$web/frontend/node_modules" ]; then npm --prefix "$web/frontend" ci; fi
  npm --prefix "$web/frontend" run build
fi

if [ "$seed" = 1 ]; then "$python" "$web/backend/scripts/seed_demo.py" --reset; fi
echo "Mở http://127.0.0.1:$port  (Ctrl+C để dừng). Tài khoản demo: ${STORAGE_DIR:-$web/storage}/seed_accounts.txt"
exec "$python" -m uvicorn app.main:app --app-dir "$web/backend" --host 127.0.0.1 --port "$port"
