# Run from the canopyos folder in a second terminal:  .\start-frontend.ps1
Set-Location "$PSScriptRoot\frontend"
if (-not (Test-Path "node_modules")) { npm install }
npm run dev
