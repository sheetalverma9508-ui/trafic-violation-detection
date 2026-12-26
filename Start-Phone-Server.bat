@echo off
title TrafficGuard AI - Phone & Desktop Server
cd /d "%~dp0"
echo.
echo Starting TrafficGuard AI...
echo.
start "" "http://127.0.0.1:5000"
if exist "C:\Users\sheetal\AppData\Local\Programs\Python\Python313\python.exe" (
    "C:\Users\sheetal\AppData\Local\Programs\Python\Python313\python.exe" run.py
) else (
    python run.py
)
pause
