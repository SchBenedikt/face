# Face Search – automatic setup for Windows (PowerShell).
# Usage:  powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 [--dev] [--no-browser]
#         or from an existing PowerShell session:  .\scripts\setup.ps1
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath (Join-Path $PSScriptRoot "..")

$python = Get-Command py -ErrorAction SilentlyContinue
$pythonArgs = @("-3")
if (-not $python) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    $pythonArgs = @()
}
if (-not $python) {
    Write-Error "Python was not found. Please install Python 3.11 or 3.12: https://www.python.org/downloads/ (tick 'Add python.exe to PATH')."
    exit 1
}

# bootstrap.py itself searches for a supported Python version (3.11/3.12) for the .venv.
& $python.Source @pythonArgs (Join-Path $PSScriptRoot "bootstrap.py") setup @args
exit $LASTEXITCODE
