# Mở web ra Internet qua Cloudflare Tunnel (link https://...trycloudflare.com, đổi mỗi lần chạy).
# Chạy:  .\public.ps1     Dừng: đóng cửa sổ này (Ctrl+C).
# DEMO_MODE=false: tắt ca mẫu Derm7pt, vì ảnh Derm7pt không được hiện trên web công khai.
$ErrorActionPreference = "Stop"
$env:DEMO_MODE = "false"
$server = Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',(Join-Path $PSScriptRoot 'run.ps1') -WindowStyle Hidden -PassThru
Write-Host "Đang khởi động máy chủ..."
for ($i = 0; $i -lt 60; $i++) {
  try { Invoke-WebRequest http://127.0.0.1:8000/api/v1/health -UseBasicParsing -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 }
}
$cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cf) { $cf = "C:\Program Files (x86)\cloudflared\cloudflared.exe" }
Write-Host "Link công khai là dòng có 'trycloudflare.com' bên dưới. Gửi link đó cho bạn."
try { & $cf tunnel --no-autoupdate --url http://127.0.0.1:8000 }
finally { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue; Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $server.Id } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } }
