# LiveTranslate - One-click installer
# Usage: Double-click install.bat (or run: powershell -ExecutionPolicy Bypass -File install.ps1)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir
$ReadyMarker = Join-Path $ProjectDir ".venv\.livetranslate-ready"

function Write-Step { param($msg) Write-Host "`n[$((Get-Date).ToString('HH:mm:ss'))] $msg" -ForegroundColor Cyan }
function Write-Ok   { param($msg) Write-Host "  OK: $msg" -ForegroundColor Green }
function Write-Warn { param($msg) Write-Host "  WARN: $msg" -ForegroundColor Yellow }
function Write-Err  { param($msg) Write-Host "  ERROR: $msg" -ForegroundColor Red }

function Enable-SystemProxy {
    # uv (Python download) and pip honor *_PROXY env vars but not the Windows
    # registry system proxy; bridge it here. An already-set env proxy wins.
    if ($env:HTTPS_PROXY -or $env:HTTP_PROXY) {
        Write-Host "  Using proxy from environment" -ForegroundColor Gray
        return
    }
    try {
        $reg = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings"
        $s = Get-ItemProperty -Path $reg -ErrorAction Stop
        if ($s.ProxyEnable -ne 1 -or -not $s.ProxyServer) { return }
        $server = [string]$s.ProxyServer
        $http = $null; $https = $null
        if ($server -like "*=*") {
            foreach ($part in ($server -split ';')) {
                $kv = $part -split '=', 2
                if ($kv.Count -eq 2 -and $kv[0] -eq 'http')  { $http  = $kv[1] }
                if ($kv.Count -eq 2 -and $kv[0] -eq 'https') { $https = $kv[1] }
            }
        } else {
            $http = $server; $https = $server
        }
        if (-not $http)  { $http  = $https }
        if (-not $https) { $https = $http }
        if (-not $http) { return }
        if ($http  -notmatch '^\w+://') { $http  = "http://$http" }
        if ($https -notmatch '^\w+://') { $https = "http://$https" }
        $env:HTTP_PROXY  = $http
        $env:HTTPS_PROXY = $https
        $env:ALL_PROXY   = $https
        Write-Host "  Detected Windows system proxy: $https (applied to uv/pip)" -ForegroundColor Green
    } catch {}
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Magenta
Write-Host "   LiveTranslate Installer" -ForegroundColor Magenta
Write-Host "========================================" -ForegroundColor Magenta

Enable-SystemProxy

# Keep pip's download cache (several GB with CUDA torch) and temp files in
# the project folder instead of the system drive; both are removed once the
# install finishes.
$env:PIP_CACHE_DIR = Join-Path $ProjectDir ".pip-cache"
$env:TMP = Join-Path $ProjectDir ".tmp"
$env:TEMP = $env:TMP
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null

# ── Step 1: Find Python ──
Write-Step "Detecting Python..."

function Find-Python {
    # 3.13+ rejected: no ctranslate2 cp313 wheels (#15), strict SSL breaks torch.hub (#20)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($v in @("3.12", "3.11", "3.10")) {
            try {
                $exe = (@(& py "-$v" -c "import sys; print(sys.executable)" 2>&1) |
                    Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] } |
                    Select-Object -Last 1)
                if ($LASTEXITCODE -eq 0 -and $exe -and (Test-Path ([string]$exe).Trim())) {
                    $exe = ([string]$exe).Trim()
                    $ver = (@(& $exe --version 2>&1) -join " ").Trim()
                    Write-Ok "Found $ver ($exe)"
                    return $exe
                }
            } catch {}
        }
        # Fall back to plain commands, rejecting unsupported versions.
        foreach ($cmd in @("python", "python3", "py")) {
            try {
                $ver = (@(& $cmd --version 2>&1) -join " ").Trim()
                if ($ver -match "Python (\d+)\.(\d+)") {
                    $major = [int]$Matches[1]
                    $minor = [int]$Matches[2]
                    if ($major -eq 3 -and $minor -ge 10 -and $minor -le 12) {
                        Write-Ok "Found $ver ($cmd)"
                        return $cmd
                    } elseif ($major -eq 3 -and $minor -ge 13) {
                        Write-Warn "$ver is too new (faster-whisper/SSL require 3.10-3.12)"
                    } else {
                        Write-Warn "$ver is too old (need 3.10-3.12)"
                    }
                }
            } catch {}
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
    return $null
}

$PythonCmd = Find-Python

if (-not $PythonCmd) {
    Write-Warn "No supported Python (3.10-3.12) found"

    # Try to install via winget
    $hasWinget = $false
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $null = & winget --version 2>&1
        if ($LASTEXITCODE -eq 0) { $hasWinget = $true }
    } catch {} finally {
        $ErrorActionPreference = $prevEap
    }

    if ($hasWinget) {
        Write-Host ""
        Write-Host "  Python can be installed automatically via winget." -ForegroundColor White
        $answer = Read-Host "  Install Python 3.12 now? [Y/n]"
        if ($answer -eq "" -or $answer -match "^[Yy]") {
            Write-Step "Installing Python 3.12 via winget..."
            & winget install Python.Python.3.12 --accept-package-agreements --accept-source-agreements
            if ($LASTEXITCODE -ne 0) {
                Write-Err "winget install failed"
                Read-Host "Press Enter to exit"
                exit 1
            }

            # Refresh PATH to pick up newly installed Python
            $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")

            $PythonCmd = Find-Python
            if (-not $PythonCmd) {
                Write-Err "Python installed but not found in PATH. Please close this window, reopen, and run install.bat again."
                Read-Host "Press Enter to exit"
                exit 1
            }
        } else {
            Write-Err "Python 3.10-3.12 is required. Please install from https://www.python.org/downloads/"
            Read-Host "Press Enter to exit"
            exit 1
        }
    } else {
        Write-Err "Python 3.10-3.12 not found and winget is not available."
        Write-Host "  Please install Python from https://www.python.org/downloads/" -ForegroundColor Yellow
        Write-Host "  Make sure to check 'Add Python to PATH' during installation." -ForegroundColor Yellow
        Read-Host "Press Enter to exit"
        exit 1
    }
}

# ── Step 2: Create venv ──
Write-Step "Creating virtual environment..."

# Validate existing venv: even if python.exe is present, the venv could be
# half-built, created with a different Python, or corrupted (see issue #18).
# If it's broken, recreate it; otherwise reuse it.
function Test-VenvHealthy {
    param(
        [string]$VenvPythonExe,
        [string]$VenvPipExe
    )
    if (-not (Test-Path $VenvPythonExe)) { return $false }
    if ($VenvPipExe -and -not (Test-Path $VenvPipExe)) { return $false }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $ver = (@(& $VenvPythonExe --version 2>&1) -join " ").Trim()
        if ($LASTEXITCODE -ne 0) { return $false }
        if ($ver -notmatch "Python (\d+)\.(\d+)") { return $false }
        $major = [int]$Matches[1]
        $minor = [int]$Matches[2]
        if ($major -ne 3 -or $minor -lt 10 -or $minor -gt 12) {
            Write-Warn "Existing venv uses unsupported $ver (need Python 3.10-3.12)"
            return $false
        }
        $null = & $VenvPythonExe -m pip --version 2>&1
        if ($LASTEXITCODE -ne 0) { return $false }
        return $true
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

$VenvPython = ".venv\Scripts\python.exe"
$VenvPip = ".venv\Scripts\pip.exe"
if (Test-Path ".venv") {
    if (Test-VenvHealthy $VenvPython $VenvPip) {
        Write-Ok "Existing venv is healthy, reusing"
    } else {
        Write-Warn "Existing venv is broken, unsupported, or incomplete, recreating..."
        Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue
        & $PythonCmd -m venv .venv
        if ($LASTEXITCODE -ne 0) {
            Write-Err "Failed to create venv"
            Read-Host "Press Enter to exit"
            exit 1
        }
        Write-Ok "Created .venv"
    }
} else {
    & $PythonCmd -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        Write-Err "Failed to create venv"
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Ok "Created .venv"
}

$Pip = ".venv\Scripts\pip.exe"
$Python = ".venv\Scripts\python.exe"

# Upgrade pip first
Write-Step "Upgrading pip..."
& $Python -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Warn "pip upgrade failed (non-critical, continuing with current pip)"
} else {
    Write-Ok "pip upgraded"
}

# ── Step 3: Detect GPU ──
Write-Step "Detecting GPU..."

$HasNvidia = $false
$CudaVer = "cu126"
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $rawGpu = @(& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>$null)
        if ($LASTEXITCODE -eq 0 -and $rawGpu.Count -gt 0) {
            $gpuLines = @(
                $rawGpu |
                ForEach-Object { ([string]$_) -split '[\r\n]+' } |
                ForEach-Object { $_.Trim() } |
                Where-Object { $_ -ne "" }
            )
            if ($gpuLines.Count -gt 0) {
                $HasNvidia = $true
                Write-Ok "NVIDIA GPU detected: $($gpuLines -join '; ')"

                # Detect compute capability across all NVIDIA GPUs and take the maximum.
                # Blackwell (sm_120, compute_cap >= 12.0) requires cu128.
                $rawCc = @(& nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null)
                if ($LASTEXITCODE -eq 0 -and $rawCc.Count -gt 0) {
                    $ccLines = @(
                        $rawCc |
                        ForEach-Object { ([string]$_) -split '[\r\n]+' } |
                        ForEach-Object { $_.Trim() } |
                        Where-Object { $_ -ne "" }
                    )
                    $maxCc = $null
                    $maxCcStr = ""
                    foreach ($line in $ccLines) {
                        $parsed = 0.0
                        if ([double]::TryParse(
                                $line,
                                [System.Globalization.NumberStyles]::Float,
                                [System.Globalization.CultureInfo]::InvariantCulture,
                                [ref]$parsed)) {
                            if ($null -eq $maxCc -or $parsed -gt $maxCc) {
                                $maxCc = $parsed
                                $maxCcStr = $line
                            }
                        }
                    }
                    if ($null -ne $maxCc) {
                        if ($maxCc -ge 12.0) {
                            $CudaVer = "cu128"
                            Write-Ok "Blackwell+ architecture (sm_$($maxCcStr -replace '\.','')) detected, using CUDA 12.8"
                        } else {
                            $CudaVer = "cu126"
                            Write-Ok "Compute capability $maxCcStr, using CUDA 12.6"
                        }
                    }
                }
            }
        }
    }
} catch {} finally {
    $ErrorActionPreference = $prevEap
}

if (-not $HasNvidia) {
    Write-Warn "No NVIDIA GPU detected, will install CPU-only PyTorch"
}

# Let user choose
Write-Host ""
if ($HasNvidia) {
    $cudaLabel = if ($CudaVer -eq "cu128") { "CUDA 12.8" } else { "CUDA 12.6" }
    $altCudaVer = if ($CudaVer -eq "cu128") { "cu126" } else { "cu128" }
    $altCudaLabel = if ($altCudaVer -eq "cu128") {
        "CUDA 12.8 (NVIDIA RTX 50xx / Blackwell)"
    } else {
        "CUDA 12.6 (NVIDIA RTX 40xx and older)"
    }
    Write-Host "  [1] $cudaLabel (recommended for your NVIDIA GPU)" -ForegroundColor White
    Write-Host "  [2] $altCudaLabel" -ForegroundColor White
    Write-Host "  [3] CPU only" -ForegroundColor White
    $choice = ([string](Read-Host "  Select PyTorch version [1]")).Trim()
    if ($choice -eq "2") {
        $CudaVer = $altCudaVer
    } elseif ($choice -eq "3") {
        $HasNvidia = $false
    }
} else {
    Write-Host "  [1] CPU only" -ForegroundColor White
    Write-Host "  [2] CUDA 12.8 (NVIDIA RTX 50xx / Blackwell)" -ForegroundColor White
    Write-Host "  [3] CUDA 12.6 (NVIDIA RTX 40xx and older)" -ForegroundColor White
    $choice = ([string](Read-Host "  Select PyTorch version [1]")).Trim()
    if ($choice -eq "2") {
        $HasNvidia = $true
        $CudaVer = "cu128"
    } elseif ($choice -eq "3") {
        $HasNvidia = $true
        $CudaVer = "cu126"
    }
}

# ── Step 4: Install PyTorch ──
Write-Step "Installing PyTorch (this may take a few minutes)..."

# Do not let an interrupted install look complete to start.bat.
Remove-Item -LiteralPath $ReadyMarker -Force -ErrorAction SilentlyContinue

function Test-TorchVariantMatch {
    param(
        [string]$InstalledVersion,
        [string]$ExpectedVariant
    )
    if (-not $InstalledVersion) { return $false }
    if ($ExpectedVariant -eq "cpu") {
        return ($InstalledVersion -match '\+cpu$') -or ($InstalledVersion -notmatch '\+')
    }
    return $InstalledVersion -match ("\+" + [regex]::Escape($ExpectedVariant) + "$")
}

function Get-InstalledDistVersion {
    param(
        [string]$PythonExe,
        [string]$PackageName
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $lines = @(& $PythonExe -c "import importlib.metadata as m; print(m.version('$PackageName'))" 2>&1)
        if ($LASTEXITCODE -eq 0) {
            $stdout = @(
                $lines |
                Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] } |
                ForEach-Object { ([string]$_).Trim() } |
                Where-Object { $_ -ne "" }
            )
            if ($stdout.Count -gt 0) {
                return $stdout[-1]
            }
        }
    } catch {} finally {
        $ErrorActionPreference = $prevEap
    }
    return $null
}

function Invoke-TorchVerify {
    param([string]$PythonExe)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $lines = @(& $PythonExe -c "import torch; print(torch.__version__)" 2>&1)
        $code = $LASTEXITCODE
        $stdout = @(
            $lines |
            Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] } |
            ForEach-Object { ([string]$_).Trim() } |
            Where-Object { $_ -ne "" }
        )
        $stderr = @(
            $lines |
            Where-Object { $_ -is [System.Management.Automation.ErrorRecord] } |
            ForEach-Object { $_.ToString().Trim() } |
            Where-Object { $_ -ne "" }
        )
        return @{
            ExitCode = $code
            Version  = if ($stdout.Count -gt 0) { $stdout[-1] } else { $null }
            Stderr   = ($stderr -join "`n")
        }
    } catch {
        return @{
            ExitCode = 1
            Version  = $null
            Stderr   = $_.Exception.Message
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

$TargetTorchVariant = if ($HasNvidia) { $CudaVer } else { "cpu" }
$TargetTorchIndex = "https://download.pytorch.org/whl/$TargetTorchVariant"

$InstalledTorch = Get-InstalledDistVersion $Python "torch"
$InstalledTorchAudio = Get-InstalledDistVersion $Python "torchaudio"

$ForceTorchReinstall = $false
if ($InstalledTorch -and -not (Test-TorchVariantMatch $InstalledTorch $TargetTorchVariant)) {
    Write-Warn "Installed PyTorch ($InstalledTorch) does not match target ($TargetTorchVariant); force-reinstalling..."
    $ForceTorchReinstall = $true
} elseif ($InstalledTorchAudio -and ($InstalledTorchAudio -match '\+') -and -not (Test-TorchVariantMatch $InstalledTorchAudio $TargetTorchVariant)) {
    Write-Warn "Installed torchaudio ($InstalledTorchAudio) does not match target ($TargetTorchVariant); force-reinstalling..."
    $ForceTorchReinstall = $true
} elseif ($InstalledTorch) {
    $preCheck = Invoke-TorchVerify $Python
    if ($preCheck.ExitCode -ne 0) {
        Write-Warn "Installed PyTorch ($InstalledTorch) failed to import; force-reinstalling..."
        $ForceTorchReinstall = $true
    }
}

Write-Host "  Using index: $TargetTorchVariant" -ForegroundColor Gray
if ($ForceTorchReinstall) {
    & $Pip install --force-reinstall torch torchaudio --index-url $TargetTorchIndex
} else {
    & $Pip install torch torchaudio --index-url $TargetTorchIndex
}

if ($LASTEXITCODE -ne 0) {
    Write-Err "PyTorch installation failed"
    Read-Host "Press Enter to exit"
    exit 1
}

$DistTorch = Get-InstalledDistVersion $Python "torch"
if (-not (Test-TorchVariantMatch $DistTorch $TargetTorchVariant)) {
    Write-Err "Installed PyTorch ($DistTorch) still does not match target ($TargetTorchVariant)"
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Ok "PyTorch installed ($DistTorch)"

# ── Step 5: Install dependencies ──
Write-Step "Installing dependencies from requirements.txt..."

& $Pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Err "Failed to install dependencies"
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Ok "Dependencies installed"

# ── Step 6: Install yasbd-lib for incremental ASR sentence splitting ──
Write-Step "Installing yasbd-lib..."

& $Pip install "yasbd-lib>=0.15,<1.0"
if ($LASTEXITCODE -ne 0) {
    Write-Err "yasbd-lib installation failed"
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Ok "yasbd-lib installed"

# ── Step 7: Verify environment ──
Write-Step "Verifying installed dependencies..."

$torchCheck = Invoke-TorchVerify $Python
if ($torchCheck.ExitCode -ne 0) {
    Write-Err "PyTorch ($DistTorch) was installed, but 'import torch' failed:"
    if ($torchCheck.Stderr) { Write-Host $torchCheck.Stderr -ForegroundColor Yellow }
    if ($torchCheck.Stderr -match 'WinError 126|WinError 1114|vcruntime|msvcp|Visual C\+\+|c10\.dll|shm\.dll') {
        Write-Warn "Install Microsoft Visual C++ Redistributable (x64): https://aka.ms/vs/17/release/vc_redist.x64.exe"
    }
    Read-Host "Press Enter to exit"
    exit 1
}
$VerifiedTorch = $torchCheck.Version
if (-not (Test-TorchVariantMatch $VerifiedTorch $TargetTorchVariant)) {
    Write-Err "Installed PyTorch ($VerifiedTorch) still does not match target ($TargetTorchVariant)"
    Read-Host "Press Enter to exit"
    exit 1
}

& $Python -m pip check
if ($LASTEXITCODE -ne 0) {
    Write-Err "Installed dependencies are inconsistent"
    Read-Host "Press Enter to exit"
    exit 1
}

Set-Content -LiteralPath $ReadyMarker -Value (Get-Date -Format o) -Encoding ascii
Write-Ok "Environment is ready"

Remove-Item -Recurse -Force $env:PIP_CACHE_DIR, $env:TMP -ErrorAction SilentlyContinue

# ── Done ──
Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "   Installation complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "  To start LiveTranslate:" -ForegroundColor White
Write-Host "    Double-click start.bat" -ForegroundColor Yellow
Write-Host "    or run: .venv\Scripts\python.exe main.py" -ForegroundColor Yellow
Write-Host ""
Write-Host "  First launch will download ASR models (~1GB)." -ForegroundColor White
Write-Host ""
Read-Host "Press Enter to exit"
