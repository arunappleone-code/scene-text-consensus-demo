param([string]$OcrSource='C:\Users\HPCLAB\Documents\Au_mstr_All_Models_Transfer_COMPLETE',
      [string]$YoloSource='C:\Users\HPCLAB\Documents\YOLO_Transfer_To_Au_mstr',
      [string]$Python='python')
$ErrorActionPreference='Stop'
& $Python -B "$PSScriptRoot\tools\export_assets.py" --ocr-source $OcrSource --yolo-source $YoloSource --destination $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Export incomplete. Preserve original sources and inspect the displayed error.' }
& $Python -B "$PSScriptRoot\tools\verify_bundle.py" --root $PSScriptRoot --full
if ($LASTEXITCODE -ne 0) { throw 'Asset verification failed' }
