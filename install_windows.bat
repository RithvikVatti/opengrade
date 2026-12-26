@echo off
setlocal
cd /d "%~dp0"

echo [OpenGrade] Checking Python installation...
where py >nul 2>&1
if %ERRORLEVEL%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if %ERRORLEVEL%==0 (
        set "PY_CMD=python"
    ) else (
        echo ERROR: Python 3.9+ is not installed or not in PATH.
        echo Download Python from https://www.python.org/downloads/windows/ and check "Add Python to PATH".
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [OpenGrade] Creating virtual environment...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo [OpenGrade] Installing dependencies (CPU-safe PyTorch)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install numpy pillow fastapi uvicorn python-multipart pytest httpx
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [OpenGrade] Retrying PyTorch from default PyPI...
    ".venv\Scripts\python.exe" -m pip install torch torchvision
)

echo [OpenGrade] Running self-test...
set "PYTHONPATH=%CD%"
".venv\Scripts\python.exe" -m pytest -q
if errorlevel 1 (
    echo WARNING: Some tests failed. Check output above.
    pause
    exit /b 1
)

echo.
echo [OpenGrade] Setup complete! Double-click OpenGrade.bat to launch.
pause
