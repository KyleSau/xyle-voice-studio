@echo off
cd /d "%~dp0"
title My Voice
echo Starting... the app opens in your browser in a few seconds.
".venv\Scripts\python.exe" speak.py %*
pause
