@echo off
title ClaimArena - the trained model
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please double-click start.bat once first. It sets everything up.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import sklearn, pydantic" 2>nul
if errorlevel 1 (
  echo Getting the training package. This happens only once and can take a few minutes.
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q "pydantic>=2.7,<3" "scikit-learn>=1.5" "numpy>=1.26"
)
".venv\Scripts\python.exe" prove_model.py
pause
