param([string]$ApiPython = "$PSScriptRoot\environments\runtimes\api\Scripts\python.exe", [int]$Port = 8000)
$ErrorActionPreference='Stop'
if (-not (Test-Path -LiteralPath $ApiPython -PathType Leaf)) { throw 'Create the API environment; see docs/SETUP_WINDOWS.md.' }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $ApiPython -B tools/check_environment.py --framework api
    if ($LASTEXITCODE -ne 0) { throw 'API environment check failed' }
    & $ApiPython -B -m uvicorn backend.main:app --host 127.0.0.1 --port $Port --workers 1
} finally { Pop-Location }
