@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto fail
)
if not exist ".venv\installed" (
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto fail
  echo ready>.venv\installed
)
echo Starting PaperLens API on http://127.0.0.1:8765 ...
start "PaperLens API" /min "%~dp0.venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8765

where code.cmd >nul 2>&1
if not errorlevel 1 (
  echo Opening PaperLens VS Code extension host...
  start "PaperLens VS Code" code.cmd --new-window --extensionDevelopmentPath="%~dp0extension" "%~dp0"
) else (
  echo VS Code CLI was not found on PATH.
  echo Open the project in VS Code, press F5, and select "PaperLens extension".
)

echo PaperLens is running. Close the "PaperLens API" window to stop the server.
echo Browser UI: http://127.0.0.1:8765
pause
exit /b 0
:fail
echo Check Python and the error above. See README.md.
pause
exit /b 1
