@echo off
cd /d "%~dp0"
title Train my voice
set /p NAME="Name for your voice (e.g. your first name): "
".venv\Scripts\python.exe" train.py --name "%NAME%" %*
pause
