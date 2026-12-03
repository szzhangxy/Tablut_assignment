$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$baseUrl = 'http://127.0.0.1:8765'

function Read-ObserverJson([string]$url) {
    $response = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3
    if ($response.Headers['Server'] -notlike 'TablutObserver/*') {
        throw 'Port 8765 does not respond as a Tablut observer.'
    }
    [Text.Encoding]::UTF8.GetString($response.RawContentStream.ToArray()) | ConvertFrom-Json
}

function Get-ObserverListeners {
    $connections = netstat.exe -ano -p TCP
    if ($LASTEXITCODE -ne 0) { throw 'Unable to inspect local TCP listeners.' }
    $connections | ForEach-Object {
        if ($_ -match '^\s*TCP\s+(?:127\.0\.0\.1|0\.0\.0\.0):8765\s+0\.0\.0\.0:0\s+\S+\s+(\d+)\s*$') {
            [int]$Matches[1]
        }
    } | Sort-Object -Unique
}

function Test-Python312([string]$executable, [string[]]$prefix = @()) {
    & $executable @prefix -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>$null
    $LASTEXITCODE -eq 0
}

try {
    $listeners = @(Get-ObserverListeners)
    if ($listeners.Count -gt 1) { throw 'Several processes listen on port 8765. Restart stopped.' }
    if ($listeners.Count -eq 1) {
        $listenerId = $listeners[0]
        $health = Read-ObserverJson "$baseUrl/api/health"
        if (-not $health.ok -or $health.root -ne $projectRoot) {
            throw "Port 8765 belongs to a different project: $($health.root)"
        }
        $batches = Read-ObserverJson "$baseUrl/api/batches"
        $active = @($batches | Where-Object status -in @('queued', 'running'))
        if ($active.Count -gt 0) {
            $summary = $active | ForEach-Object { "$($_.id) $($_.completed_games)/$($_.total_games)" }
            throw "An experiment batch is still active. Stop or finish it before restarting. $($summary -join '; ')"
        }
    }

    $venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue
    $pathPython = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue
    $bundledPython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    $pythonArgs = @('-X', 'utf8', '-B', '-u', 'tools\observer\server.py')
    if ((Test-Path -LiteralPath $venvPython) -and (Test-Python312 $venvPython)) {
        $python = $venvPython
    } elseif ($launcher -and (Test-Python312 $launcher.Source @('-3.12'))) {
        $python = $launcher.Source
        $pythonArgs = @('-3.12') + $pythonArgs
    } elseif ($pathPython -and (Test-Python312 $pathPython.Source)) {
        $python = $pathPython.Source
    } elseif ((Test-Path -LiteralPath $bundledPython) -and (Test-Python312 $bundledPython)) {
        $python = $bundledPython
    } else {
        throw 'Python 3.12 was not found.'
    }

    if ($listeners.Count -eq 1) {
        $process = Get-Process -Id $listenerId
        $currentListeners = @(Get-ObserverListeners)
        if ($process.ProcessName -notin @('python', 'pythonw') -or
            $currentListeners.Count -ne 1 -or $currentListeners[0] -ne $listenerId) {
            throw 'The observer listener changed or could not be verified. Restart stopped.'
        }
        Stop-Process -InputObject $process -Force
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            if (-not @(Get-ObserverListeners).Count) { break }
            Start-Sleep -Milliseconds 250
        }
        if (@(Get-ObserverListeners).Count) { throw 'The old observer did not release port 8765.' }
    }

    $newProcess = Start-Process -FilePath $python -ArgumentList $pythonArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru
    $ready = $null
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Milliseconds 500
        try {
            $candidate = Read-ObserverJson "$baseUrl/api/health"
            if ($candidate.root -eq $projectRoot -and $candidate.workers -and $candidate.execution) {
                $ready = $candidate
                break
            }
        } catch {}
    }
    if (-not $ready) {
        throw "The new observer did not report current capabilities. Started PID $($newProcess.Id)."
    }

    Start-Process $baseUrl
    Write-Host "Observer restarted. Python $($ready.python), automatic workers $($ready.workers.auto), limit $($ready.workers.limit)."
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
