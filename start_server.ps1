# Backend-only dev runner (API without UI build). For the full zero-setup
# stack (deps + .env + dist + browser), use ..\Start-App.bat.
# Uses $PSScriptRoot so the script works from any checkout path.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
Start-Process python -ArgumentList "run.py" -WorkingDirectory $PSScriptRoot -WindowStyle Hidden