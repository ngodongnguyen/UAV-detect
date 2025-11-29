@echo off
REM Flood Safety Pipeline - Windows Demo Script
REM =============================================

echo.
echo =========================================
echo   FLOOD SAFETY PIPELINE DEMO
echo =========================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.8+
    pause
    exit /b 1
)

REM Check if in correct directory
if not exist "main.py" (
    echo ERROR: Please run this script from the flood_safety_pipeline directory
    pause
    exit /b 1
)

REM Install dependencies if needed
echo Checking dependencies...
pip show ultralytics >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    pip install -r requirements.txt
)

echo.
echo Select demo mode:
echo   1. Webcam (live camera)
echo   2. Video file
echo   3. Mock mode (no API key needed)
echo   4. Interactive demo
echo   5. Exit
echo.

set /p choice="Enter choice (1-5): "

if "%choice%"=="1" (
    echo Starting webcam demo...
    python main.py --source 0
) else if "%choice%"=="2" (
    set /p video="Enter video path: "
    python main.py --source "%video%"
) else if "%choice%"=="3" (
    echo Starting mock demo with webcam...
    python main.py --source 0 --mock
) else if "%choice%"=="4" (
    python demo.py --interactive
) else if "%choice%"=="5" (
    echo Goodbye!
    exit /b 0
) else (
    echo Invalid choice
)

pause

