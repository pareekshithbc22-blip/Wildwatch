# Run from the canopyos folder:  .\start-backend.ps1
Set-Location "$PSScriptRoot\backend"
if (-not (Test-Path ".venv")) {
    py -3.13 -m venv .venv 2>$null; if (-not $?) { py -3.12 -m venv .venv 2>$null }; if (-not $?) { python -m venv .venv }
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt --prefer-binary --retries 10 --timeout 60
}
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
