@echo off
setlocal
cd /d "%~dp0"
"..\.venv\Scripts\python.exe" -u -m ml.ensemble.evaluate
exit /b %errorlevel%
