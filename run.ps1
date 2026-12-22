# WildWatch website: one-command setup + launch for Windows.
# Usage (PowerShell, inside the canopyos folder):
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
# or just double-click run.bat
# First run installs Python 3.12 / Node.js LTS if needed (via winget) and all dependencies.
# Later runs skip straight to launching.

# 'Continue': Windows PowerShell 5.1 would otherwise abort on harmless native stderr output; exit codes are checked instead.
$ErrorActionPreference = 'Continue'
$Root = $PSScriptRoot
$Backend = Join-Path $Root 'backend'
$Frontend = Join-Path $Root 'frontend'
$App = 'WildWatch'; $ApiPort = 8001; $UiPort = 5173; $OpenPath = '/'

function Say($msg) { Write-Host "`n==> $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "    $msg" -ForegroundColor Yellow }
function Fail($msg) { Write-Host "`nERROR: $msg" -ForegroundColor Red; Read-Host 'Press Enter to close'; exit 1 }

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}

# Waits (up to ~2 min) until pypi.org and registry.npmjs.org resolve, so a flaky Wi-Fi / DNS doesn't kill the install
function Wait-Network {
    for ($i = 0; $i -lt 24; $i++) {
        try {
            [System.Net.Dns]::GetHostAddresses('files.pythonhosted.org') | Out-Null
            [System.Net.Dns]::GetHostAddresses('registry.npmjs.org') | Out-Null
            return
        } catch {
            if ($i -eq 0) { Warn 'Cannot reach the internet (DNS lookup failed). Waiting for the connection to come back...' }
            Start-Sleep -Seconds 5
        }
    }
    Fail 'No internet connection (cannot resolve files.pythonhosted.org). Connect to Wi-Fi / turn off VPN, then run the same command again; it continues where it stopped.'
}

function Have-Winget { return [bool](Get-Command winget -ErrorAction SilentlyContinue) }

function Winget-Install($id, $name) {
    if (-not (Have-Winget)) {
        Fail "$name is missing and winget is not available. Install $name manually, then run this again."
    }
    Say "Installing $name (a Windows prompt may ask for permission)..."
    winget install -e --id $id --silent --accept-package-agreements --accept-source-agreements
    Refresh-Path
}

$OkPy = @('3.12', '3.13', '3.14')

# Returns a python.exe path for a compatible version (3.12-3.14), or $null
function Find-Python {
    foreach ($v in '3.13', '3.12', '3.14') {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $exe = & py "-$v" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
        }
        $guess = Join-Path $env:LOCALAPPDATA ("Programs\Python\Python" + $v.Replace('.', '') + "\python.exe")
        if (Test-Path $guess) { return $guess }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $ver = & python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $OkPy -contains "$ver".Trim()) {
            return (& python -c "import sys; print(sys.executable)").Trim()
        }
    }
    return $null
}

function Find-Node {
    $cmd = Get-Command node -ErrorAction SilentlyContinue
    if (-not $cmd -and (Test-Path 'C:\Program Files\nodejs\node.exe')) {
        $env:Path = 'C:\Program Files\nodejs;' + $env:Path
        $cmd = Get-Command node -ErrorAction SilentlyContinue
    }
    if (-not $cmd) { return $false }
    $major = [int]((& node -v).TrimStart('v').Split('.')[0])
    return ($major -ge 20)
}

Write-Host "WildWatch setup  ($Root)" -ForegroundColor Cyan

# ---------------------------------------------------------------- 1. Python
Say 'Checking Python (needs 3.12, 3.13 or 3.14)...'
$Py = Find-Python
if (-not $Py) {
    Warn 'No compatible Python found.'
    Winget-Install 'Python.Python.3.13' 'Python 3.13'
    $Py = Find-Python
    if (-not $Py) { Fail 'Python 3.13 was installed but could not be found. Close this window, open a new PowerShell and run the command again.' }
}
Write-Host "    Using $Py"

# ---------------------------------------------------------------- 2. Node.js
Say 'Checking Node.js (needs 20+)...'
if (-not (Find-Node)) {
    Winget-Install 'OpenJS.NodeJS.LTS' 'Node.js LTS'
    if (-not (Find-Node)) { Fail 'Node.js was installed but could not be found. Close this window, open a new PowerShell and run the command again.' }
}
Write-Host "    Using node $(node -v)"

# ---------------------------------------------------------------- 3. Backend deps
Say 'Setting up the backend (Python virtual environment)...'
$VenvPy = Join-Path $Backend '.venv\Scripts\python.exe'
if (Test-Path $VenvPy) {
    $vv = & $VenvPy -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($OkPy -notcontains "$vv".Trim()) {
        Warn "Existing .venv uses Python $vv; recreating it."
        Remove-Item -Recurse -Force (Join-Path $Backend '.venv')
    }
}
if (-not (Test-Path $VenvPy)) {
    & $Py -m venv (Join-Path $Backend '.venv')
    if ($LASTEXITCODE -ne 0) { Fail 'Could not create the virtual environment.' }
}
$Req = Join-Path $Backend 'requirements.txt'
$Stamp = Join-Path $Backend '.venv\.requirements.sha'
$hash = (Get-FileHash $Req -Algorithm SHA256).Hash
if (-not (Test-Path $Stamp) -or (Get-Content $Stamp) -ne $hash) {
    Wait-Network
    Say 'Installing backend packages (first time takes 3-8 minutes; safe to re-run, it continues where it stopped)...'
    & $VenvPy -m pip install --upgrade pip --retries 10 --timeout 60
    $pipArgs = @('-m', 'pip', 'install', '-r', $Req, '--prefer-binary', '--retries', '10', '--timeout', '60',
                 '--only-binary', 'numpy,scipy,scikit-learn,numba,llvmlite,chromadb,onnxruntime,tokenizers,pillow,soundfile')
    $done = $false
    for ($try = 1; $try -le 4 -and -not $done; $try++) {
        if ($try -gt 1) { Warn "Network hiccup. Retrying the package install (attempt $try of 4) in 10 s..."; Start-Sleep 10; Wait-Network }
        & $VenvPy @pipArgs
        $done = ($LASTEXITCODE -eq 0)
    }
    if (-not $done) { Fail 'Package install kept failing. Check your internet (Wi-Fi / VPN / proxy), then run the same command again. Packages already downloaded are kept.' }
    Set-Content -Path $Stamp -Value $hash
} else {
    Write-Host '    Backend packages already installed.'
}

# ---------------------------------------------------------------- 4. Frontend deps
Say 'Setting up the frontend (npm packages)...'
$NpmStamp = Join-Path $Frontend 'node_modules\.canopyos-installed'
$PkgHash = (Get-FileHash (Join-Path $Frontend 'package.json') -Algorithm SHA256).Hash
if (-not (Test-Path $NpmStamp) -or ((Get-Content $NpmStamp -Raw).Trim() -ne $PkgHash)) {
    Wait-Network
    Push-Location $Frontend
    $ok = $false
    for ($try = 1; $try -le 3 -and -not $ok; $try++) {
        if ($try -gt 1) { Warn "Retrying npm install (attempt $try of 3) in 10 s..."; Start-Sleep 10; Wait-Network }
        & npm install --no-audit --no-fund --fetch-retries 5 --fetch-timeout 120000
        $ok = ($LASTEXITCODE -eq 0)
    }
    Pop-Location
    if (-not $ok) { Fail 'npm install kept failing. Check your internet, then run the same command again.' }
    Set-Content -Path $NpmStamp -Value $PkgHash
} else {
    Write-Host '    Frontend packages already installed.'
}

# ---------------------------------------------------------------- 5. Launch
Say "Starting the backend (FastAPI on http://127.0.0.1:$ApiPort) in a new window..."
$backendCmd = "Set-Location '$Backend'; `$host.UI.RawUI.WindowTitle = '$App backend'; `$env:PYTHONUNBUFFERED='1'; Write-Host 'Starting $App backend... the first start can take up to a minute while libraries load. Keep this window open.' -ForegroundColor Cyan; & '$VenvPy' -m uvicorn main:app --port $ApiPort"
Start-Process powershell -ArgumentList '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command', $backendCmd

Write-Host '    Waiting for the API (first start seeds ChromaDB, ~10-40 s)...'
$ok = $false
for ($i = 0; $i -lt 120; $i++) {
    try { Invoke-RestMethod "http://127.0.0.1:$ApiPort/api/health" -TimeoutSec 2 | Out-Null; $ok = $true; break } catch { Start-Sleep -Seconds 2 }
}
if (-not $ok) { Warn "The API did not answer yet. Check the '$App backend' window for errors. Starting the frontend anyway." }

Say "Starting the frontend (Vite on http://localhost:$UiPort) in a new window..."
$frontendCmd = "Set-Location '$Frontend'; `$host.UI.RawUI.WindowTitle = '$App frontend'; npm run dev"
Start-Process powershell -ArgumentList '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command', $frontendCmd
Start-Sleep -Seconds 4
Start-Process "http://localhost:$UiPort$OpenPath"

Write-Host "`n$App is running: http://localhost:$UiPort$OpenPath" -ForegroundColor Cyan
Write-Host "To stop it, close the '$App backend' and '$App frontend' windows."

