# Face Search – automatische Einrichtung für Windows (PowerShell).
# Nutzung:  powershell -ExecutionPolicy Bypass -File .\setup.ps1 [--dev] [--no-browser]
#           oder aus bestehender PowerShell:  .\setup.ps1
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot

$python = Get-Command py -ErrorAction SilentlyContinue
$pythonArgs = @("-3")
if (-not $python) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    $pythonArgs = @()
}
if (-not $python) {
    Write-Error "Python wurde nicht gefunden. Bitte Python 3.11 oder 3.12 installieren: https://www.python.org/downloads/ (Option 'Add python.exe to PATH' ankreuzen)."
    exit 1
}

# bootstrap.py sucht selbst eine unterstützte Python-Version (3.11/3.12) für die .venv.
& $python.Source @pythonArgs (Join-Path $PSScriptRoot "scripts\bootstrap.py") setup @args
exit $LASTEXITCODE
