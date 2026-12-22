@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Creating the Astra Market environment...
    python -m venv .venv || goto failed
)
"%PY%" -c "from importlib.util import find_spec; import sys; sys.exit(any(find_spec(m) is None for m in 'streamlit pandas numpy requests sklearn altair xgboost lightgbm catboost argon2 psycopg'.split()))"
if errorlevel 1 (
    echo Installing Python packages. Please stay connected to the internet.
    "%PY%" -m pip install -r requirements.txt || goto failed
)

echo Opening Astra Market at http://127.0.0.1:8517
echo The virtual BTC account runs while this window is open. Ctrl+C stops it.
"%PY%" run_local.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo Astra Market could not start. Check the message above.
echo If the port is busy, check whether the app is already open at http://127.0.0.1:8517
pause
exit /b 1
