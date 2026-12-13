@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)
if not exist ".venv\ready-v5.txt" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    echo Ready > ".venv\ready-v5.txt"
)
".venv\Scripts\python.exe" weights.py yolo11n
if errorlevel 1 goto failed
".venv\Scripts\python.exe" dashboard.py
if not errorlevel 1 exit /b 0
:failed
echo Check Python 3.12 and the message above.
pause
exit /b 1
