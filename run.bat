@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Forge3D
if not exist ".venv\Scripts\python.exe" (
  echo  Run install.bat first.
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
rem Windows cannot load some DLLs from long paths: switch to a short link if needed.
for /f "delims=" %%P in ('.venv\Scripts\python.exe scripts\shortpath.py') do cd /d "%%P"
rem Usage: run.bat [--port 7860] [--no-browser]
"%CD%\.venv\Scripts\python.exe" -m backend.server %*
if errorlevel 1 pause
