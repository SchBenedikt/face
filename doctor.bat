@echo off
rem Face Search - Systempruefung fuer Windows.
rem Nutzung: doctor.bat [--imports] [--check-port 8501]
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 goto :try_python
py -3 scripts\bootstrap.py doctor %*
exit /b %ERRORLEVEL%

:try_python
where python >nul 2>nul
if errorlevel 1 goto :missing
python scripts\bootstrap.py doctor %*
exit /b %ERRORLEVEL%

:missing
echo FEHLER: Python wurde nicht gefunden (noetig: 3.11 oder 3.12).
exit /b 1
