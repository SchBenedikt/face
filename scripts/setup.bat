@echo off
rem Face Search - automatic setup for Windows.
rem Usage: setup.bat [--dev] [--no-browser]   (safe to re-run)
setlocal
cd /d "%~dp0.."

where py >nul 2>nul
if errorlevel 1 goto :try_python
py -3 scripts\bootstrap.py setup %*
exit /b %ERRORLEVEL%

:try_python
where python >nul 2>nul
if errorlevel 1 goto :missing
python scripts\bootstrap.py setup %*
exit /b %ERRORLEVEL%

:missing
echo ERROR: Python was not found.
echo Please install Python 3.11 or 3.12: https://www.python.org/downloads/
echo Important: tick "Add python.exe to PATH" during installation.
echo Then run setup.bat again.
pause
exit /b 1
