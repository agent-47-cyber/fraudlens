$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$WebDir = Join-Path $RepoRoot "web"

if (-not (Test-Path $PythonExe)) {
    throw "Python venv missing at $PythonExe. Run uv venv --python 3.12 .venv and install requirements-ml.txt + api/requirements.txt."
}
if (-not (Test-Path (Join-Path $WebDir "node_modules"))) {
    throw "Web dependencies missing. Run 'npm install' inside $WebDir."
}

# Detect self-hosted open model Ollama endpoint if LLM_MODE is not explicitly configured in .env or environment
$EnvFile = Join-Path $RepoRoot ".env"
$HasExplicitMode = [bool]$env:LLM_MODE
if (-not $HasExplicitMode -and (Test-Path $EnvFile)) {
    $HasExplicitMode = [bool](Select-String -Path $EnvFile -Pattern '^\s*LLM_MODE\s*=' -Quiet)
}
if (-not $HasExplicitMode) {
    $OllamaUrl = if ($env:LLM_BASE_URL) { $env:LLM_BASE_URL } else { "http://localhost:11434" }
    try {
        $null = Invoke-RestMethod -Uri "$($OllamaUrl.TrimEnd('/'))/api/tags" -TimeoutSec 2
        $env:LLM_MODE = "live"
        Write-Host "[FraudLens] Detected Ollama at $OllamaUrl -> LLM_MODE=live" -ForegroundColor Cyan
    } catch {
        $env:LLM_MODE = "saved"
        Write-Host "[FraudLens] Ollama not running at $OllamaUrl -> LLM_MODE=saved (fallback to SHAP template)" -ForegroundColor Yellow
    }
}

$ApiProc = $null
$WebProc = $null
try {
    Write-Host "[FraudLens] Starting FastAPI on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
    $ApiProc = Start-Process -FilePath $PythonExe `
        -ArgumentList "-m", "uvicorn", "api.app.main:app", "--host", "127.0.0.1", "--port", "8000" `
        -WorkingDirectory $RepoRoot `
        -PassThru -NoNewWindow

    $Ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $null = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
            $Ready = $true
            break
        } catch {}
    }
    if (-not $Ready) {
        throw "FastAPI failed to become healthy on http://127.0.0.1:8000/health"
    }

    Write-Host "[FraudLens] Starting Next.js dashboard on http://localhost:3000 ..." -ForegroundColor Cyan
    $WebProc = Start-Process -FilePath "cmd.exe" `
        -ArgumentList "/c", "npm run dev" `
        -WorkingDirectory $WebDir `
        -PassThru -NoNewWindow

    Write-Host ""
    Write-Host "  FraudLens is running:" -ForegroundColor Green
    Write-Host "    Live Feed : http://localhost:3000"
    Write-Host "    Model Page: http://localhost:3000/model"
    Write-Host "    API Docs  : http://localhost:8000/docs"
    Write-Host "    Data Note : Sparkov SIMULATED credit card transactions"
    Write-Host ""
    Write-Host "  Press Ctrl+C to stop both services." -ForegroundColor DarkGray

    while (-not $ApiProc.HasExited -and -not $WebProc.HasExited) {
        Start-Sleep -Seconds 1
    }
} finally {
    Write-Host "[FraudLens] Stopping services..." -ForegroundColor DarkGray
    if ($WebProc -and -not $WebProc.HasExited) {
        taskkill /PID $WebProc.Id /T /F | Out-Null
    }
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
}
