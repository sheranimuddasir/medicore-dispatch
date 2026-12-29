@echo off
REM Double-click this file to start MediCore. It sets everything up the first time.
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
    echo Creating a Python environment, please wait...
    py -3 -m venv --clear venv || python -m venv --clear venv
)
if not exist venv\Scripts\python.exe (
    echo Could not create the environment. Install Python from python.org and try again.
    pause
    exit /b 1
)
echo Installing / checking packages...
venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
echo Starting MediCore. Your browser will open. Close this window to stop the app.
venv\Scripts\python.exe -m streamlit run app.py
pause
