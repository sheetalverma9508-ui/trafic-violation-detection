@echo off
title TrafficGuard AI - Phone & Desktop Server
echo.
echo Starting TrafficGuard AI for Desktop and Phone (same Wi-Fi)...
echo.
python "%~dp0run.py" --lan
pause
