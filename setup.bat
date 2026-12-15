@echo off
rem Face Search - automatische Einrichtung fuer Windows.
rem Nutzung: setup.bat [--dev] [--no-browser]   (kann wiederholt werden)
setlocal
cd /d "%~dp0"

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
echo FEHLER: Python wurde nicht gefunden.
echo Bitte Python 3.11 oder 3.12 installieren: https://www.python.org/downloads/
echo Wichtig: Bei der Installation "Add python.exe to PATH" ankreuzen.
echo Danach setup.bat erneut ausfuehren.
pause
exit /b 1
