@echo off
title Indian Road Vehicle Detection
color 0A
echo.
echo  =============================================
echo   Indian Road Vehicle Detection System
echo   One-Click Setup and Launch
echo  =============================================
echo.

cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found!
    echo Please install Python from: https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)

echo [1/3] Setting up virtual environment...
if not exist ".venv" (
    python -m venv .venv
)

call .venv\Scripts\activate.bat

echo [2/3] Installing packages (this may take a few minutes first time)...
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt --quiet
echo      Packages ready!

echo.
echo [3/3] Starting the app...
echo.
echo  =============================================
echo   Opening at: http://localhost:8501
echo   Press CTRL+C in this window to stop
echo  =============================================
echo.

python -m streamlit run app.py --server.headless false

pause
