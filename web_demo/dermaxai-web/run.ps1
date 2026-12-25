# Chạy web DermaXAI / GA-ECBM trên máy (một cổng duy nhất: http://127.0.0.1:8000).
#   .\run.ps1                 build giao diện (nếu chưa có) rồi chạy máy chủ
#   .\run.ps1 -Seed           tạo lại dữ liệu demo (XOÁ CSDL demo cũ) rồi chạy
#   .\run.ps1 -Build          build lại giao diện rồi chạy (dùng sau khi kéo code mới)
param(
  [switch]$Seed,
  [switch]$Build,
  [string]$Python = "",
  [string]$Derm7pt = "",
  [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
$web = $PSScriptRoot
$kit = Split-Path $web -Parent
$root = Split-Path $kit -Parent

if (-not $Python) {
  $Python = "python"
  foreach ($c in @((Join-Path $kit ".venv\Scripts\python.exe"), (Join-Path $web ".venv\Scripts\python.exe"), (Join-Path $root "train AI\.venv\Scripts\python.exe"))) { if (Test-Path $c) { $Python = $c; break } }
}
if (-not $Derm7pt) {
  foreach ($c in @((Join-Path $kit "Derm7pt"), (Join-Path $root "Derm7pt"), (Join-Path $root "KLTN\Derm7pt"))) { if (Test-Path $c) { $Derm7pt = $c; break } }
}
if ($Derm7pt) { $env:DERM7PT_DIR = $Derm7pt } else { Write-Warning "Không thấy thư mục Derm7pt: ca mẫu sẽ không dùng được." }

if ($Build -or -not (Test-Path (Join-Path $web "frontend\dist\index.html"))) {
  Push-Location (Join-Path $web "frontend")
  if (-not (Test-Path "node_modules")) { npm install }
  npm run build
  Pop-Location
}

Push-Location (Join-Path $web "backend")
if ($Seed) { & $Python scripts/seed_demo.py --reset }
Write-Host "Mở http://127.0.0.1:$Port  (Ctrl+C để dừng). Tài khoản demo: ..\storage\seed_accounts.txt"
& $Python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
Pop-Location
