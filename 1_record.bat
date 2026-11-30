@echo off
cd /d "%~dp0"
title Voice Studio
".venv\Scripts\python.exe" recorder\server.py
pause
