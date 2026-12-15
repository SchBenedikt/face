# Face Search – starten für Windows (PowerShell, richtet bei Bedarf automatisch ein).
# Nutzung:  powershell -ExecutionPolicy Bypass -File .\start.ps1 [--port 8501]
#           oder aus bestehender PowerShell:  .\start.ps1   – Beenden mit Ctrl+C
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot

$python = Get-Command py -ErrorAction SilentlyContinue
$pythonArgs = @("-3")
if (-not $python) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    $pythonArgs = @()
}
if (-not $python) {
    Write-Error "Python wurde nicht gefunden. Bitte zuerst setup.ps1 ausführen (Python 3.11/3.12 ist nötig)."
    exit 1
}

& $python.Source @pythonArgs (Join-Path $PSScriptRoot "scripts\bootstrap.py") start @args
exit $LASTEXITCODE
