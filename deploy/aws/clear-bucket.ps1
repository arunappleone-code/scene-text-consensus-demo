$ErrorActionPreference = 'Stop'
$env:AWS_PAGER = ''
$bucket = 'scenetext-backend-528847739730-ap-south-1'
$data = aws s3api list-object-versions --bucket $bucket --output json | ConvertFrom-Json
$items = @()
if ($data.Versions) { $items += @($data.Versions | ForEach-Object { [pscustomobject]@{Key=$_.Key;VersionId=$_.VersionId} }) }
if ($data.DeleteMarkers) { $items += @($data.DeleteMarkers | ForEach-Object { [pscustomobject]@{Key=$_.Key;VersionId=$_.VersionId} }) }
$deleted = 0
for ($i = 0; $i -lt $items.Count; $i += 1000) {
    $end = [Math]::Min($i + 999, $items.Count - 1)
    $batch = @($items[$i..$end])
    $payload = [pscustomobject]@{Objects=$batch;Quiet=$true} | ConvertTo-Json -Compress -Depth 5
    $tmp = New-TemporaryFile
        [System.IO.File]::WriteAllText($tmp, $payload, (New-Object System.Text.UTF8Encoding($false)))
    aws s3api delete-objects --bucket $bucket --delete file://$tmp --output json | Out-Null
    Remove-Item -LiteralPath $tmp -Force
    $deleted += $batch.Count
    Write-Output "DELETED=$deleted"
}
Write-Output 'S3_VERSIONS_REMOVED'
