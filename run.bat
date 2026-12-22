@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [LocalFlow] Virtual environment not found at .venv\Scripts\python.exe
    echo Create it with Python 3.12 first. See README.md for setup steps.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.ui.app %*
if errorlevel 1 (
    echo.
    echo [LocalFlow] Exited with error code %errorlevel%.
    pause
)
