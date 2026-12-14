@echo off
title ELITE AI - Behavioral Intelligence System
echo ============================================================
echo [SYSTEM] Launching Ultra-Premium Elite AI Dashboard...
echo [SYSTEM] Checking neural dependencies...
echo ============================================================

:: Start Virtual Environment if exists
if exist .venv\Scripts\activate (
    echo [SYSTEM] Activating Virtual Environment...
    call .venv\Scripts\activate
)

:: Install missing requirements
pip install -r requirements.txt

echo.
echo [SYSTEM] Starting Optimized Python AI Engine...
echo [SYSTEM] Dashboard will automatically open in your default browser.
echo.

:: Start the main application
python main.py

pause
