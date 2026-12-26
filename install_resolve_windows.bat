@echo off
setlocal
cd /d "%~dp0"

set "SCRIPT_DEST=%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Utility\OpenGrade"
set "LUT_DEST=%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Support\LUT\OpenGrade"

echo Installing OpenGrade DaVinci Resolve Addon for Windows...
if not exist "%SCRIPT_DEST%" mkdir "%SCRIPT_DEST%"
if not exist "%LUT_DEST%" mkdir "%LUT_DEST%"

copy /Y "opengrade\resolve_plugin\OpenGrade_Resolve_Panel.py" "%SCRIPT_DEST%\OpenGrade.py"
copy /Y "opengrade\resolve_plugin\LUTs\*.cube" "%LUT_DEST%\"

echo.
echo Installed OpenGrade Panel -^> %SCRIPT_DEST%\OpenGrade.py
echo Installed Film Sim LUTs  -^> %LUT_DEST%\
echo In DaVinci Resolve Studio: Workspace -^> Scripts -^> Utility -^> OpenGrade
pause
