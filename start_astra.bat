@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Creating the Astra Market environment...
    python -m venv .venv || goto failed
)
"%PY%" -c "from importlib.util import find_spec; import sys; sys.exit(any(find_spec(m) is None for m in 'streamlit pandas numpy requests sklearn altair'.split()))"
if errorlevel 1 (
    echo Installing Python packages. Please stay connected to the internet.
    "%PY%" -m pip install -r requirements.txt || goto failed
)

echo Opening Astra Market at http://127.0.0.1:8517
echo Keep this window open. Press Ctrl+C here to stop the app.
"%PY%" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8517 --server.headless=false
if errorlevel 1 goto failed
exit /b 0

:failed
echo Astra Market could not start. Check the message above.
echo If the port is busy, check whether the app is already open at http://127.0.0.1:8517
pause
exit /b 1
