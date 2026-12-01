param([int]$ApiPort=8000,[int]$WebPort=8080)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$backend=Join-Path $root 'Start_On_Source_PC.ps1'
if (-not (Test-Path -LiteralPath $backend -PathType Leaf)) { throw "Missing backend launcher: $backend" }
Write-Host "Starting the local GPU API..."
Start-Process powershell.exe -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',$backend,'-Port',$ApiPort) -WorkingDirectory $root
Start-Sleep -Seconds 2
Write-Host "Starting the local browser interface..."
Start-Process py.exe -ArgumentList @('-m','http.server',$WebPort,'--bind','127.0.0.1') -WorkingDirectory (Join-Path $root 'frontend')
Write-Host "Open this URL: http://127.0.0.1:$WebPort"
Write-Host "The API is local at: http://127.0.0.1:$ApiPort"
Write-Host "Keep both opened windows running. Close them to stop the app."
