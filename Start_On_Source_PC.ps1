param([int]$Port=8000,
      [string]$ProjectRoot='C:\Users\HPCLAB\Documents\yolo_icdar_comparison',
      [string]$ApiPython='C:\Users\HPCLAB\Documents\SceneText_Mobile_App_20261105\backend\.api_venv\Scripts\python.exe')
$ErrorActionPreference='Stop'
$cfg = Get-Content -LiteralPath "$PSScriptRoot\config\backend.json" -Raw | ConvertFrom-Json
$cfg.detector_python = Join-Path $ProjectRoot '.ocr_benchmark_venv\Scripts\python.exe'
$cfg.ocr_pythons.ppocrv5 = Join-Path $ProjectRoot '.paddle_train_venv\Scripts\python.exe'
$cfg.ocr_pythons.paddle_vl15 = $cfg.detector_python
$cfg.ocr_pythons.paddle_vl16 = $cfg.detector_python
$cfg.ocr_pythons.qwen25 = $cfg.detector_python
$cfg.ocr_pythons.surya = Join-Path $ProjectRoot '.surya_benchmark_venv\Scripts\python.exe'
$lanIps = Get-NetIPAddress -AddressFamily IPv4 -PrefixOrigin Dhcp -ErrorAction SilentlyContinue | Where-Object {$_.IPAddress -notlike '169.254*' -and $_.IPAddress -ne '127.0.0.1'} | Select-Object -ExpandProperty IPAddress
foreach ($lanIp in $lanIps) { $cfg.allowed_origins += "http://$lanIp`:8080" }
foreach ($python in @($ApiPython,$cfg.detector_python,$cfg.ocr_pythons.ppocrv5,$cfg.ocr_pythons.surya)) {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Existing interpreter not found: $python. Follow docs/SETUP_WINDOWS.md on another PC." }
}
$runtime = Join-Path $PSScriptRoot 'runtime'
New-Item -ItemType Directory -Path $runtime -Force | Out-Null
$localConfig = Join-Path $runtime 'config.source_pc.json'
$cfg | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $localConfig -Encoding UTF8
# Write JSON without a BOM for the shared Python UTF-8 config loader.
$encoding = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText($localConfig,($cfg | ConvertTo-Json -Depth 10),$encoding)
$previousConfig = $env:SCENE_TEXT_CONFIG
try {
    $env:SCENE_TEXT_CONFIG=$localConfig
    & "$PSScriptRoot\Start_Backend.ps1" -ApiPython $ApiPython -Port $Port
} finally { $env:SCENE_TEXT_CONFIG=$previousConfig }
