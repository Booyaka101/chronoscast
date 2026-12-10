$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $RepoRoot
try {
    $VenvActivate = Join-Path $RepoRoot ".venv\Scripts\Activate.ps1"
    if (Test-Path $VenvActivate) {
        & $VenvActivate
    }

    $ChronosExe = Join-Path $RepoRoot ".venv\Scripts\chronoscast.exe"
    if (Test-Path $ChronosExe) {
        & $ChronosExe serve --host 127.0.0.1 --port 8790 @args
    } else {
        chronoscast serve --host 127.0.0.1 --port 8790 @args
    }
}
finally {
    Pop-Location
}
