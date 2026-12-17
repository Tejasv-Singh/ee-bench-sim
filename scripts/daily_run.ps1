# Daily free-tier batch for ee-bench-sim. Run by the Windows scheduled task "ee-bench-sim daily run".
# Reads the key from the user-level environment (never stored in this file), runs until the free daily
# quota is used up, logs to runs\daily.log, and disables the scheduled task once every episode is done.

$ErrorActionPreference = 'Continue'
$Project = Split-Path -Parent $PSScriptRoot
$Python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $Python) { $Python = (Get-Command py -ErrorAction Stop).Source }
$TaskName = 'ee-bench-sim daily run'
$Log = Join-Path $Project 'runs\daily.log'
$Models = @('nvidia/nemotron-3-ultra-550b-a55b:free', 'nvidia/nemotron-3.5-lightning:free')

Set-Location $Project
$env:OPENROUTER_API_KEY = [Environment]::GetEnvironmentVariable('OPENROUTER_API_KEY', 'User')
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

"`n===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') =====" | Out-File -FilePath $Log -Append -Encoding utf8
if (-not $env:OPENROUTER_API_KEY) {
    'OPENROUTER_API_KEY is not set at user level; nothing run.' | Out-File -FilePath $Log -Append -Encoding utf8
    exit 2
}

"python: $Python" | Out-File -FilePath $Log -Append -Encoding utf8
# Stream each line to the log as it arrives, so a killed run still leaves a trace.
$output = & $Python -m eebench.harness.run --models @Models 2>&1 | ForEach-Object {
    $line = "$_"
    $line | Out-File -FilePath $Log -Append -Encoding utf8
    $line
}
$code = $LASTEXITCODE
"exit code: $code" | Out-File -FilePath $Log -Append -Encoding utf8

# Rebuild the report from whatever is logged so far (reads local files only).
& $Python scripts\report.py 2>&1 | ForEach-Object { "$_" } | Out-File -FilePath $Log -Append -Encoding utf8

# Back the results up to GitHub (commits only results.jsonl and REPORT.md; never prompts).
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'push_results.ps1') -Log $Log

if ($output -match '^0 episodes to run') {
    'All episodes done; disabling the scheduled task.' | Out-File -FilePath $Log -Append -Encoding utf8
    Disable-ScheduledTask -TaskName $TaskName | Out-Null
}
exit $code
