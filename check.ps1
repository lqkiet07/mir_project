# Unified project verification script (frontend typecheck/build, pytest, and secret hygiene scan).
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PyExe = if (Test-Path (Join-Path $RepoRoot ".venv\Scripts\python.exe")) {
    Join-Path $RepoRoot ".venv\Scripts\python.exe"
} else {
    "python"
}

Push-Location $RepoRoot
try {
    $NodeModules = Join-Path $RepoRoot "frontend\node_modules"
    if (Test-Path $NodeModules) {
        Write-Host "[1/3] Running TypeScript check + Vite production build..."
        Push-Location (Join-Path $RepoRoot "frontend")
        try {
            npm run build
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "[1/3] Skipping frontend build (frontend/node_modules not present; using pre-built dist/)."
    }

    Write-Host "[2/3] Running backend test suite..."
    & $PyExe -m pytest tests -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[3/3] Scanning tracked files for secret patterns..."
    $SecretHits = git grep -I -n -E "(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{36,}|github_pat_[A-Za-z0-9_]{22,}|sk-(proj-|svcacct-|ant-)?[A-Za-z0-9_-]{20,}|sk_live_[0-9A-Za-z]{24,}|AIza[0-9A-Za-z_-]{35}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|BEGIN (RSA |EC |OPENSSH |PGP )?PRIVATE KEY)" -- ":(exclude)tests/*" 2>$null
    if ($SecretHits) {
        Write-Error "Secret-like token found in tracked files:`n$SecretHits"
        exit 1
    }
    Write-Host "ALL CHECKS PASSED."
} finally {
    Pop-Location
}
