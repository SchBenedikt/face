# Face Search – Systemprüfung für Windows (PowerShell).
# Nutzung:  powershell -ExecutionPolicy Bypass -File .\doctor.ps1 [--imports]
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot

$python = Get-Command py -ErrorAction SilentlyContinue
$pythonArgs = @("-3")
if (-not $python) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    $pythonArgs = @()
}
if (-not $python) {
    Write-Error "Python wurde nicht gefunden (nötig: 3.11 oder 3.12)."
    exit 1
}

& $python.Source @pythonArgs (Join-Path $PSScriptRoot "scripts\bootstrap.py") doctor @args
exit $LASTEXITCODE
