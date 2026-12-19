@echo off
rem Face Search - start on Windows (sets up automatically on first run).
rem Usage: start.bat [--port 8501]   - stop with Ctrl+C
setlocal
cd /d "%~dp0.."

where py >nul 2>nul
if errorlevel 1 goto :try_python
py -3 scripts\bootstrap.py start %*
exit /b %ERRORLEVEL%

:try_python
where python >nul 2>nul
if errorlevel 1 goto :missing
python scripts\bootstrap.py start %*
exit /b %ERRORLEVEL%

:missing
echo ERROR: Python was not found.
echo Please run setup.bat first (Python 3.11/3.12 is required).
pause
exit /b 1
