# setup.ps1 - one-step setup for ACL M3 Member 1 (Windows PowerShell 5.1+).
# Easiest: double-click setup.bat.  Or in a terminal:  .\setup.bat
#
# What it does:
#   1. Creates a Python 3.12 environment in .venv INSIDE this folder (same drive as the
#      project, so nothing big lands on C:).
#   2. Installs the packages from requirements-member1.txt.
#   3. Keeps the download caches (uv/pip/Hugging Face model) in .cache inside this folder.
#   4. Runs the tests once (this also downloads the ~90 MB embedding model).
# It uses `uv` if you have it, otherwise any installed Python 3.10-3.13.
# Safe to run again: it reuses what is already there.

$ErrorActionPreference = "Continue"   # success is judged by exit codes ($LASTEXITCODE)
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Venv = Join-Path $Root ".venv"
$Py   = Join-Path $Venv "Scripts\python.exe"
$Cache = Join-Path $Root ".cache"
New-Item -ItemType Directory -Force -Path $Cache | Out-Null
$env:UV_CACHE_DIR  = Join-Path $Cache "uv"
$env:PIP_CACHE_DIR = Join-Path $Cache "pip"
$env:HF_HOME       = Join-Path $Cache "hf"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

function Step($text) { Write-Host ""; Write-Host "==> $text" -ForegroundColor Cyan }
function Fail($text) {
    Write-Host ""; Write-Host "SETUP FAILED: $text" -ForegroundColor Red
    exit 1
}

Step "ACL Milestone 3 - Member 1 setup in $Root"

$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) {
    Step "Found uv ($($uv.Source)) - using it"
    if (-not (Test-Path $Py)) {
        if (Test-Path $Venv) { Remove-Item -Recurse -Force $Venv }   # half-made env from an interrupted run
        & uv venv $Venv --python 3.12
        if ($LASTEXITCODE -ne 0) { Fail "uv could not create the environment." }
    } else { Write-Host "Environment already exists: $Venv" }
    Step "Installing packages (first time can take several minutes - PyTorch is large)"
    & uv pip install --python $Py -r requirements-member1.txt
    if ($LASTEXITCODE -ne 0) { Fail "package installation failed (see the messages above)." }
}
else {
    Step "uv not found - looking for an installed Python 3.10 - 3.13"
    $candidates = @(
        @("py", "-3.12"), @("py", "-3.11"), @("py", "-3.13"), @("py", "-3.10"),
        @("python", $null), @("python3", $null)
    )
    $base = $null
    foreach ($c in $candidates) {
        $exe = $c[0]; $arg = $c[1]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            if ($arg) { $v = & $exe $arg -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null }
            else      { $v = & $exe      -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null }
        } catch { continue }
        if ($LASTEXITCODE -ne 0 -or -not $v) { continue }
        $ver = [version]("$v".Trim())
        if ($ver -ge [version]"3.10" -and $ver -lt [version]"3.14") { $base = $c; break }
    }
    if (-not $base) {
        Write-Host ""
        Write-Host "No suitable Python found. Install ONE of these, close this window, and run setup again:" -ForegroundColor Yellow
        Write-Host "  A) uv (recommended, it downloads Python by itself):"
        Write-Host '     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
        Write-Host "  B) Python 3.12 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH')"
        Fail "Python 3.10-3.13 not found."
    }
    Step "Using $($base -join ' ')"
    if (-not (Test-Path $Py)) {
        if (Test-Path $Venv) { Remove-Item -Recurse -Force $Venv }
        if ($base[1]) { & $base[0] $base[1] -m venv $Venv } else { & $base[0] -m venv $Venv }
        if ($LASTEXITCODE -ne 0) { Fail "could not create the environment." }
    } else { Write-Host "Environment already exists: $Venv" }
    Step "Installing packages (first time can take several minutes - PyTorch is large)"
    & $Py -m pip install --upgrade pip
    & $Py -m pip install -r requirements-member1.txt
    if ($LASTEXITCODE -ne 0) { Fail "package installation failed (see the messages above)." }
}

Step "Checking the installation by running the tests (downloads the embedding model the first time)"
$env:PYTHONPATH = Join-Path $Root "src"
& $Py -m pytest -q
$testCode = $LASTEXITCODE

Write-Host ""
if ($testCode -eq 0) {
    Write-Host "SETUP OK - all tests passed." -ForegroundColor Green
} else {
    Write-Host "Setup finished, but some tests failed (see above). Send the output to Amr." -ForegroundColor Yellow
}
Write-Host ""
Write-Host "Next (in this folder):"
Write-Host "  .\run.bat test     run the tests"
Write-Host "  .\run.bat try      type F1 questions and see how they are understood"
Write-Host "  .\run.bat tune     Phase 3: tune the embedding thresholds"
exit $testCode
