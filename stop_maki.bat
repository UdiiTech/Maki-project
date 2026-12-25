@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [Maki] Virtual environment not found.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "%~dp0launcher.py" stop
exit /b 0
