@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run setup_windows.cmd first. & pause & exit /b 1)
start "" http://127.0.0.1:8800/index-python-photo-geometry.html
.venv\Scripts\python.exe run.py
pause
