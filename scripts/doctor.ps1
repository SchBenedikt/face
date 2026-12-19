# Face Search – system check for Windows (PowerShell).
# Usage:  powershell -ExecutionPolicy Bypass -File .\scripts\doctor.ps1 [--imports]
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath (Join-Path $PSScriptRoot "..")

$python = Get-Command py -ErrorAction SilentlyContinue
$pythonArgs = @("-3")
if (-not $python) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    $pythonArgs = @()
}
if (-not $python) {
    Write-Error "Python was not found (required: 3.11 or 3.12)."
    exit 1
}

& $python.Source @pythonArgs (Join-Path $PSScriptRoot "bootstrap.py") doctor @args
exit $LASTEXITCODE
