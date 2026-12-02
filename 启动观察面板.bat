@echo off
setlocal
cd /d "%~dp0" || exit /b 1

set "OBSERVER_URL=http://127.0.0.1:8765"
curl.exe -fsS --max-time 2 "%OBSERVER_URL%/api/health" >nul 2>&1
if not errorlevel 1 goto open_browser

py.exe -3.12 -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 12))" >nul 2>&1
if not errorlevel 1 (
  start "JC4004 Tablut" /min py.exe -3.12 -X utf8 -B -u "tools\observer\server.py"
  goto wait_for_server
)

python.exe -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 12))" >nul 2>&1
if not errorlevel 1 (
  start "JC4004 Tablut" /min python.exe -X utf8 -B -u "tools\observer\server.py"
  goto wait_for_server
)

set "BUNDLED_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%BUNDLED_PYTHON%" goto python_missing
"%BUNDLED_PYTHON%" -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 12))" >nul 2>&1
if errorlevel 1 goto python_missing
start "JC4004 Tablut" /min "%BUNDLED_PYTHON%" -X utf8 -B -u "tools\observer\server.py"
goto wait_for_server

:wait_for_server
for /L %%i in (1,1,20) do (
  curl.exe -fsS --max-time 2 "%OBSERVER_URL%/api/health" >nul 2>&1
  if not errorlevel 1 goto open_browser
  timeout.exe /t 1 /nobreak >nul
)
echo Observer did not start. Check the JC4004 Tablut service window.
pause
exit /b 1

:python_missing
echo Python 3.12 was not found. Install Python 3.12 and run this script again.
pause
exit /b 1

:open_browser
start "" "%OBSERVER_URL%/"
endlocal
