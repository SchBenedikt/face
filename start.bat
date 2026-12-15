@echo off
rem Face Search - starten fuer Windows (richtet bei Bedarf automatisch ein).
rem Nutzung: start.bat [--port 8501]   - Beenden mit Ctrl+C
setlocal
cd /d "%~dp0"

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
echo FEHLER: Python wurde nicht gefunden.
echo Bitte zuerst setup.bat ausfuehren (Python 3.11/3.12 ist noetig).
pause
exit /b 1
