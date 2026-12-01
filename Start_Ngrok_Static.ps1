param(
    [string]$Domain='gaffe-lumping-unwilling.ngrok-free.dev',
    [int]$ApiPort=8000
)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
if (-not (Get-Command ngrok -ErrorAction SilentlyContinue)) {
    throw 'ngrok is not installed. Install it with: winget install --id Ngrok.Ngrok --source winget'
}
Write-Host 'Start the GPU API first in a separate PowerShell window:' -ForegroundColor Yellow
Write-Host "powershell -ExecutionPolicy Bypass -File `"$root\Start_On_Source_PC.ps1`" -Port $ApiPort" -ForegroundColor Cyan
Write-Host 'The API now serves the frontend at the same origin, so no separate web server is needed.'
Read-Host 'Press Enter after the API is running and http://127.0.0.1:8000/health returns OK'
Write-Host "Starting stable ngrok endpoint: https://$Domain" -ForegroundColor Green
ngrok http --domain="$Domain" $ApiPort
