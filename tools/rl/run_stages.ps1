# Run the post-stage-1 RL phases in order.
#
#   pwsh -File tools\rl\run_stages.ps1 -Base <rl-work>\ppo-base\ckpt_final.pt
#
# Stage 2 trains the four style variants from the frozen base weights, stage 3
# trains the profiling/counter-play model on top of them.  Everything writes to
# ..\rl-work (see tools\rl\paths.py): the repository's inner directories are not
# writable by sandboxed processes in this environment.

param(
    [Parameter(Mandatory = $true)][string]$Base,
    [string]$Python = "F:\software\anaconda3\envs\AI\python.exe",
    [int]$StyleIters = 250,
    [int]$CounterIters = 300,
    [switch]$SkipStyles,
    [switch]$SkipCounter
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$out = Join-Path (Split-Path -Parent $root) "rl-work"

if (-not (Test-Path $Base)) { throw "base checkpoint not found: $Base" }

if (-not $SkipStyles) {
    foreach ($style in @("base", "aggressive", "conservative", "tactical")) {
        Write-Host "=== stage 2: $style ==="
        & $Python -m tools.rl.train_styles --style $style --init $Base `
            --iters $StyleIters --lr 1e-4 --envs 64 --rollout 64 `
            --p-rule 0.25 --p-rule-final 0.25 --rule-weights 0.0 0.80 0.20 `
            --ckpt-every 25 --run "style-$style"
        if ($LASTEXITCODE -ne 0) { throw "style $style failed" }
    }
}

if (-not $SkipCounter) {
    $styleCkpts = @()
    foreach ($style in @("aggressive", "conservative", "tactical")) {
        $p = Join-Path $out "style-$style\ckpt_final.pt"
        if (Test-Path $p) { $styleCkpts += $p }
    }
    if ($styleCkpts.Count -eq 0) { throw "no style checkpoints for stage 3" }
    Write-Host "=== stage 3: counter-play ==="
    & $Python -m tools.rl.train_counter --init $Base --style-ckpts @styleCkpts `
        --iters $CounterIters --lr 1e-4 --envs 64 --rollout 64 --ckpt-every 25
    if ($LASTEXITCODE -ne 0) { throw "counter run failed" }
}

Write-Host "done"
