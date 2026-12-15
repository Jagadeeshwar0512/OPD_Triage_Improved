@echo off
setlocal
cd /d "%~dp0"
"..\.venv\Scripts\python.exe" -u -m ml.deep_learning.evaluate
exit /b %errorlevel%
