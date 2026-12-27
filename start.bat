@echo off
title ClaimArena
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
echo Setting up ClaimArena for the first time. This takes a minute or two.
python -m venv .venv || py -3 -m venv .venv
if not exist ".venv\Scripts\python.exe" (
  echo Python was not found. Install it from python.org, then double-click this file again.
  pause
  exit /b 1
)
:install
if exist ".venv\live_ready.txt" goto run
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q "pydantic>=2.7,<3" "openai>=1.40" || goto failed
echo ok> ".venv\live_ready.txt"
:run
if not exist ".env" ".venv\Scripts\python.exe" connect_ai.py
".venv\Scripts\python.exe" live_app.py
pause
exit /b 0
:failed
echo The setup could not finish. Check your internet connection, then double-click this file again.
pause
exit /b 1
