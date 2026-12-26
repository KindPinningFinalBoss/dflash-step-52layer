param(
    [ValidateSet("q4", "q2_tmac")]
    [string]$Tier = "q4",
    [ValidateSet("fit", "full")]
    [string]$VramMode = "fit",
    [int]$Threads = 7,
    [int]$Port = 8002,
    [switch]$Status,
    [switch]$Stop,
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $Here "server_8002.pid"
$OutLog = Join-Path $Here "server_8002.log"
$ErrLog = Join-Path $Here "server_8002.err.log"
$ServerPy = Join-Path $Here "server_8002.py"
$Url = "http://127.0.0.1:$Port"

function Get-ServerProc {
    if (Test-Path $PidFile) {
        $raw = Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $raw -and $raw.Trim() -match "^\d+$") {
            $proc = Get-Process -Id ([int]$raw.Trim()) -ErrorAction SilentlyContinue
            if ($proc -and ($proc.ProcessName -match '^python')) {
                return $proc
            }
        }
    }
    return $null
}

function Show-Status {
    $p = Get-ServerProc
    if ($p) {
        Write-Host "Server process running: PID=$($p.Id) | URL=$Url"
    } else {
        Write-Host "Server process not running (PID file: $PidFile)."
    }
    try {
        $resp = Invoke-RestMethod -Uri "$Url/api/status" -TimeoutSec 3
        Write-Host ($resp | ConvertTo-Json -Compress)
    } catch {
        Write-Host "HTTP /api/status unreachable: $($_.Exception.Message)"
    }
}

function Stop-Server {
    $p = Get-ServerProc
    if ($p) {
        Write-Host "Stopping PID=$($p.Id)..."
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 500
    }
    if (Test-Path $PidFile) {
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Server stopped."
}

if ($Status) {
    Show-Status
    exit 0
}

if ($Stop) {
    Stop-Server
    exit 0
}

if ($Restart) {
    Stop-Server
}

$existing = Get-ServerProc
if ($existing) {
    Write-Host "Already running PID=$($existing.Id) at $Url"
    Show-Status
    exit 0
}

if (Test-Path $OutLog) { Remove-Item $OutLog -Force -ErrorAction SilentlyContinue }
if (Test-Path $ErrLog) { Remove-Item $ErrLog -Force -ErrorAction SilentlyContinue }

$argList = @(
    "-u", "`"$ServerPy`"",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--tier", $Tier,
    "--vram-mode", $VramMode,
    "--threads", "$Threads"
)

Write-Host "Starting DFlash-STeP 52L server: tier=$Tier vram_mode=$VramMode threads=$Threads port=$Port"
$proc = Start-Process -FilePath "python" -ArgumentList $argList -WorkingDirectory $Here -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog -PassThru -WindowStyle Hidden
$proc.Id | Out-File -FilePath $PidFile -Encoding ascii -NoNewline

Write-Host "Spawned PID=$($proc.Id). Waiting for $Url/api/status (52L load can take 30-90s)..."
$ready = $false
for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Seconds 2
    if ($proc.HasExited) {
        Write-Host "Server exited prematurely with code $($proc.ExitCode). Check $ErrLog"
        if (Test-Path $ErrLog) { Get-Content $ErrLog -Tail 30 }
        exit 1
    }
    try {
        $st = Invoke-RestMethod -Uri "$Url/api/status" -TimeoutSec 2
        if ($st.tier) {
            $ready = $true
            Write-Host "READY at $Url"
            Write-Host ($st | ConvertTo-Json -Compress)
            break
        }
    } catch { }
}

if (-not $ready) {
    Write-Host "Timed out waiting for HTTP 200 at $Url/api/status. Check $OutLog and $ErrLog"
    exit 1
}

Write-Host "Logs: $OutLog | Errors: $ErrLog | Stop: .\serve_8002.ps1 -Stop"
