# Stage-0 gate launcher: split the referee cross-check over N processes.
#
# Why not multiprocessing?  Under the confined sandbox named pipes cannot be
# opened, so `multiprocessing.Pool` fails with WinError 5.  Starting plain OS
# processes that write their own report file avoids pipes entirely.
#
# Why poll instead of Wait-Process?  Waiting on another process's handle is
# denied in the sandbox, so completion is detected by the report file
# appearing.  A shard that diverges writes a traceback to its .err file and no
# JSON, which the poller reports as a failure.
#
#   pwsh -File tools\rl\run_referee_gate.ps1 -Games 2000 -Shards 8
#
# Reports land in the writable run directory (..\rl-work\gate) because the
# repository's inner directories are not writable by sandboxed processes.

param(
    [int]$Games = 2000,
    [int]$Shards = 8,
    [int]$Seed = 20261205,
    [string]$Python = "F:\software\anaconda3\envs\AI\python.exe",
    [string]$OutDir = "",
    [int]$TimeoutSec = 5400
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if ([string]::IsNullOrEmpty($OutDir)) {
    $OutDir = Join-Path (Split-Path -Parent $root) "rl-work\gate"
}
New-Item -ItemType Directory -Force $OutDir | Out-Null

$per = [math]::Floor($Games / $Shards)
$started = @()
for ($i = 0; $i -lt $Shards; $i++) {
    $count = $per
    if ($i -lt ($Games % $Shards)) { $count += 1 }
    $shardSeed = $Seed + $i * 1000003
    $log = Join-Path $OutDir "gate-shard-$i.log"
    $err = Join-Path $OutDir "gate-shard-$i.err"
    $rep = Join-Path $OutDir "gate-shard-$i.json"
    foreach ($f in @($rep, $log, $err)) { if (Test-Path $f) { Remove-Item $f } }
    $args = @(
        "-m", "tools.rl.check_referee",
        "--games", "$count", "--workers", "1",
        "--seed", "$shardSeed", "--report", "$rep"
    )
    $p = Start-Process -FilePath $Python -ArgumentList $args `
        -WorkingDirectory $root -NoNewWindow -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError $err
    $started += [pscustomobject]@{ Index = $i; Count = $count; Seed = $shardSeed; Pid = $p.Id }
    Write-Host ("shard {0}: games={1} seed={2} pid={3}" -f $i, $count, $shardSeed, $p.Id)
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
    $done = 0
    for ($i = 0; $i -lt $Shards; $i++) {
        if (Test-Path (Join-Path $OutDir "gate-shard-$i.json")) { $done++ }
    }
    Write-Host ("[{0:n0}s] {1}/{2} shards finished" -f $sw.Elapsed.TotalSeconds, $done, $Shards)
    if ($done -eq $Shards) { break }
    Start-Sleep -Seconds 15
}

$missing = @()
for ($i = 0; $i -lt $Shards; $i++) {
    if (-not (Test-Path (Join-Path $OutDir "gate-shard-$i.json"))) { $missing += $i }
}
Write-Host ("elapsed {0:n1}s; shards without report: [{1}]" -f $sw.Elapsed.TotalSeconds, ($missing -join ","))
foreach ($i in $missing) {
    $err = Join-Path $OutDir "gate-shard-$i.err"
    if (Test-Path $err) { Write-Host ("--- shard {0} stderr ---" -f $i); Get-Content $err -Tail 40 }
}
if ($missing.Count -gt 0) { exit 1 }
exit 0
