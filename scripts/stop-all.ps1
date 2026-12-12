# Stops the FairMed AI Backend (default 8765) and Frontend (default 3000) started by start-all.ps1.
# It stops ONLY the processes listening on those two ports (and their child node/python processes). Usage: .\scripts\stop-all.ps1
param([int]$BackendPort = 8765, [int]$FrontendPort = 3000)
foreach ($p in @($BackendPort, $FrontendPort)) {
  $conns = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
  if (-not $conns) { Write-Host "Port ${p}: nothing listening"; continue }
  foreach ($c in $conns) {
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$($c.OwningProcess)"
    Write-Host "Port ${p}: stopping PID $($c.OwningProcess) ($($proc.Name))"
    # also stop the parent launcher (npm / uvicorn reloader) if it is a node/python/powershell wrapper started for this project
    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
  }
}
