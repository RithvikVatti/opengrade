@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    call "%~dp0install_windows.bat"
    if not exist ".venv\Scripts\python.exe" exit /b 1
)

powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:8765/api/health' -UseBasicParsing -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo [OpenGrade] Starting local server on http://127.0.0.1:8765 ...
    set "PYTHONPATH=%CD%"
    start "OpenGrade Server" /min ".venv\Scripts\python.exe" -m opengrade.cli ui --host 127.0.0.1 --port 8765
    for /L %%i in (1,1,40) do (
        powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:8765/api/health' -UseBasicParsing -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"
        if not errorlevel 1 goto :ready
        timeout /t 1 /nobreak >nul
    )
)

:ready
set "URL=http://127.0.0.1:8765"
if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" --app=%URL% --window-size=1440,900
) else if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" (
    start "" "%ProgramFiles%\Google\Chrome\Application\chrome.exe" --app=%URL% --window-size=1440,900
) else (
    start "" %URL%
)
