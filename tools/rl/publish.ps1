# Publish the RL artefacts into the repository.
#
# The run directories live in ..\rl-work (see tools\rl\paths.py); this script is
# the single place that copies results back into the repo.  It must run with
# enough privilege to write inside jc4004 (the sandboxed default cannot write
# the repository's inner directories in this environment).
#
#   pwsh -File tools\rl\publish.ps1 -Export <rl-work>\export -As zdh-rl-v1
#
# What it does
#   1. copies TeamXX.py + tablut_rl_weights.npz into bots/versions/<As>/ so the
#      arena and the observer can address the bot by version id;
#   2. copies the gate/eval reports into data/rl/ (small JSON only);
#   3. prints the SHA-256 of the module so the version bookkeeping stays honest.

param(
    [Parameter(Mandatory = $true)][string]$Export,
    [string]$As = "zdh-rl-v1",
    [switch]$SkipReports
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$out = Join-Path (Split-Path -Parent $root) "rl-work"

if (-not (Test-Path (Join-Path $Export "TeamXX.py"))) {
    throw "TeamXX.py not found in $Export"
}

$dest = Join-Path $root "bots\versions\$As"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item (Join-Path $Export "TeamXX.py") (Join-Path $dest "TeamXX.py") -Force
$weights = Join-Path $Export "tablut_rl_weights.npz"
if (-not (Test-Path $weights)) { throw "weights not found: $weights" }
Copy-Item $weights (Join-Path $dest "tablut_rl_weights.npz") -Force

$sha = (Get-FileHash (Join-Path $dest "TeamXX.py") -Algorithm SHA256).Hash.ToLower()
Write-Host ("version {0}: TeamXX.py sha256 {1}" -f $As, $sha)

if (-not $SkipReports) {
    $reportDir = Join-Path $root "data\rl"
    New-Item -ItemType Directory -Force $reportDir | Out-Null
    foreach ($pattern in @("gate\gate-report.json", "eval\*.json", "export\export-meta.json")) {
        Get-ChildItem -Path (Join-Path $out $pattern) -ErrorAction SilentlyContinue | ForEach-Object {
            Copy-Item $_.FullName (Join-Path $reportDir $_.Name) -Force
            Write-Host ("copied {0}" -f $_.Name)
        }
    }
}

Write-Host "published to $dest"
