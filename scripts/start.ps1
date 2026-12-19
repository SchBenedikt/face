# Face Search – start on Windows (PowerShell, sets up automatically on first run).
# Usage:  powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1 [--port 8501]
#         or from an existing PowerShell session:  .\scripts\start.ps1   – stop with Ctrl+C
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath (Join-Path $PSScriptRoot "..")

$python = Get-Command py -ErrorAction SilentlyContinue
$pythonArgs = @("-3")
if (-not $python) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    $pythonArgs = @()
}
if (-not $python) {
    Write-Error "Python was not found. Please run setup.ps1 first (Python 3.11/3.12 is required)."
    exit 1
}

& $python.Source @pythonArgs (Join-Path $PSScriptRoot "bootstrap.py") start @args
exit $LASTEXITCODE
