# Proposed wrapper only. Does not register or modify any Scheduled Task.
param([switch]$DryRun, [switch]$NoPush)
$ErrorActionPreference = 'Stop'
$log = 'D:\Desktop\work\ProjectForMe\MarketMamba-ops\live_reference_nightly.log'
function Log($m) {
    $parent = Split-Path -Parent $log
    if (!(Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    $line = "{0} wrapper {1}" -f (Get-Date -Format o), $m
    Add-Content -Path $log -Value $line
    # SKIP and wrapper errors also reach the canonical WSL log when WSL is available.
    # Pipe message as stdin; never interpolate it into shell code.
    try {
        $line | & wsl.exe -d Ubuntu-24.04 -- bash -lc 'mkdir -p /home/frank/projects/MarketMamba/.artifacts/live-reference && cat >> /home/frank/projects/MarketMamba/.artifacts/live-reference/nightly.log'
        if ($LASTEXITCODE -ne 0) { Add-Content -Path $log -Value 'WSL log unavailable; Windows fallback retained' }
    } catch { Add-Content -Path $log -Value 'WSL log unavailable; Windows fallback retained' }
}
try {
    $t = Get-ScheduledTask -TaskPath '\' -TaskName 'MarketMamba_DataFetch'
    $i = $t | Get-ScheduledTaskInfo
    $now = Get-Date
    # Only avoid reading files while DataFetch is writing them. Freshness per session is
    # gated inside live_reference (source-level gate), so catch-up triggers (08:00 / logon /
    # hourly) still run when the last fetch is old or failed; they just find nothing new.
    if ($t.State -eq 'Running') {
        Log ("SKIP exit=75 DataFetch running: last={0} result={1}" -f $i.LastRunTime, $i.LastTaskResult)
        exit 75
    }
    if ($i.LastTaskResult -ne 0) { Log ("WARN last DataFetch result={0} last={1}; running catch-up anyway" -f $i.LastTaskResult, $i.LastRunTime) }
    $flags = ''
    if ($DryRun) { $flags += ' --dry-run' }
    if ($NoPush) { $flags += ' --no-push' }
    $command = "cd /home/frank/projects/MarketMamba && CUDA_VISIBLE_DEVICES='' bash /home/frank/projects/MarketMamba/tools/live_reference_nightly.sh$flags"
    Log 'START DataFetch verified; distro=Ubuntu-24.04'
    $out = & wsl.exe -d Ubuntu-24.04 -- bash -lc $command
    $code = $LASTEXITCODE
    Log ("END exit={0} {1}" -f $code, (($out | Out-String) -replace "`r?`n", ' | '))
    exit $code
} catch {
    Log ("SKIP/ERROR exit=2 {0}" -f $_.Exception.Message)
    exit 2
}
