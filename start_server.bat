@echo off
REM Backend-only dev runner (API without UI build). For the full
REM zero-setup stack (deps + .env + dist + browser), use ..\Start-App.bat.
cd /d "%~dp0"
python run.py > server.log 2>&1