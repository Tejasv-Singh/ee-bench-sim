# Commit and push the run results to GitHub. Called by daily_run.ps1 after each batch.
# Commits ONLY runs/results.jsonl and REPORT.md, so unrelated edits in the working tree are never
# swept into an automatic commit. Never prompts for credentials: if Git Credential Manager cannot
# authenticate silently, the push fails, the failure is logged, and the results stay committed locally.
param([string]$Log)

$ErrorActionPreference = 'Continue'
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$env:GCM_INTERACTIVE = 'never'
$env:GIT_TERMINAL_PROMPT = '0'
$Paths = @('runs/results.jsonl', 'REPORT.md')

function Write-Log([string]$msg) {
    if ($Log) { $msg | Out-File -FilePath $Log -Append -Encoding utf8 } else { $msg }
}
function Invoke-Git {
    $out = & git @args 2>&1 | ForEach-Object { "$_" }
    $script:GitCode = $LASTEXITCODE
    foreach ($l in $out) { Write-Log "  git: $l" }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Write-Log 'push: git not found; skipped.'; exit 1 }

& git diff --quiet HEAD -- @Paths
if ($LASTEXITCODE -eq 0) {
    Write-Log 'push: no new results to commit.'
} else {
    Write-Log 'push: committing new results.'
    Invoke-Git add -- @Paths
    Invoke-Git commit -m "Daily run results $(Get-Date -Format 'yyyy-MM-dd')" -- @Paths
    if ($GitCode -ne 0) { Write-Log "push: commit failed (exit $GitCode)."; exit 1 }
}

# Push even when nothing new was committed, so a commit left over from a failed push goes up too.
Invoke-Git push origin HEAD:main
if ($GitCode -ne 0) { Write-Log "push: FAILED (exit $GitCode); results are committed locally and will go up on the next successful push."; exit 1 }
Write-Log 'push: done.'
exit 0
