$ErrorActionPreference = 'Stop'

$projectRoot = $PSScriptRoot
Set-Location $projectRoot

function Get-UvPath {
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        return $uv.Source
    }

    Write-Host 'uv not found. Installing uv for the current user...'
    Invoke-WebRequest https://astral.sh/uv/install.ps1 -UseBasicParsing |
        ForEach-Object { Invoke-Expression $_.Content }

    $candidatePaths = @(
        (Join-Path $env:USERPROFILE '.local\bin'),
        (Join-Path $env:LOCALAPPDATA 'Programs\uv')
    )
    foreach ($candidate in $candidatePaths) {
        if ((Test-Path $candidate) -and ($env:PATH -notlike "*$candidate*")) {
            $env:PATH = "$candidate;$env:PATH"
        }
    }

    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uv) {
        throw 'uv installation finished, but uv was not found on PATH. Open a new PowerShell window and try again.'
    }

    return $uv.Source
}

$uvPath = Get-UvPath
$venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'

if (-not (Test-Path $venvPython)) {
    Write-Host 'Creating the project virtual environment...'
    & $uvPath venv .venv
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not create the .venv environment.'
    }
}

Write-Host 'Installing dependencies from requirements.txt...'
& $uvPath pip install --python $venvPython -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw 'Dependency installation failed.'
}

Write-Host 'Starting FastAPI backend...'
$backendJob = Start-Job -ArgumentList $projectRoot, $venvPython -ScriptBlock {
    param($root, $python)
    Set-Location $root
    & $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
}

try {
    $apiReady = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        if ($backendJob.State -in @('Failed', 'Completed')) {
            break
        }

        try {
            Invoke-WebRequest 'http://127.0.0.1:8000/docs' -UseBasicParsing -TimeoutSec 2 |
                Out-Null
            $apiReady = $true
            break
        }
        catch {
            Start-Sleep -Seconds 1
        }
    }

    if (-not $apiReady) {
        $jobOutput = Receive-Job $backendJob 2>&1 | Out-String
        throw "FastAPI did not start at http://127.0.0.1:8000. $jobOutput"
    }

    Write-Host 'Starting Streamlit dashboard. Press Ctrl+C to stop.'
    & $venvPython -m streamlit run frontend/app.py
    if ($LASTEXITCODE -ne 0) {
        throw 'The Streamlit dashboard exited with an error.'
    }
}
finally {
    if ($backendJob) {
        if ($backendJob.State -eq 'Running') {
            Stop-Job $backendJob | Out-Null
        }
        Remove-Job $backendJob -Force -ErrorAction SilentlyContinue
    }
}
