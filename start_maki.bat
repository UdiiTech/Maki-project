@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [Maki] Virtual environment not found. Run "uv sync" in this folder first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "%~dp0launcher.py" start
if errorlevel 1 (
  echo.
  echo [Maki] Launch failed. See the messages above and the logs folder.
  pause
  exit /b 1
)
exit /b 0
