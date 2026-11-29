@echo off
title Media Authenticity Engine Runner
echo Starting project runner...
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0run_project.py"
) else if exist "%~dp0venv\Scripts\python.exe" (
    "%~dp0venv\Scripts\python.exe" "%~dp0run_project.py"
) else (
    python "%~dp0run_project.py"
)
pause
