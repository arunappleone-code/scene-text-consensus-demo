param([int]$ApiPort=8000,[int]$WebPort=8080)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$backend=Join-Path $root 'Start_On_Source_PC.ps1'
if (-not (Test-Path $backend)) { throw "Missing backend launcher: $backend" }
Write-Host "Starting the GPU API in a separate PowerShell window..."
Start-Process powershell.exe -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',$backend,'-Port',$ApiPort) -WorkingDirectory $root
Start-Sleep -Seconds 2
Write-Host "Starting the browser interface on port $WebPort..."
Start-Process py.exe -ArgumentList @('-m','http.server',$WebPort,'--bind','0.0.0.0') -WorkingDirectory (Join-Path $root 'frontend')
$ip=(Get-NetIPAddress -AddressFamily IPv4 -PrefixOrigin Dhcp -ErrorAction SilentlyContinue | Where-Object {$_.IPAddress -notlike '169.254*' -and $_.IPAddress -ne '127.0.0.1'} | Select-Object -First 1 -ExpandProperty IPAddress)
Write-Host "PC URL:     http://127.0.0.1:$WebPort"
if ($ip) { Write-Host "Phone URL:  http://$ip`:$WebPort  (same Wi-Fi)" }
Write-Host "The first page request asks for the token printed by the API launcher."
Write-Host "Close the API and Python server windows when finished."
