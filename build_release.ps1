# LiveTranslate - Portable release builder
# Produces a self-contained zip that runs without a system Python install.
# First launch uses a bundled uv to fetch Python 3.12 + GPU-aware dependencies.

param([string]$Version = "")

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

function Write-Step { param($msg) Write-Host "`n[BUILD] $msg" -ForegroundColor Cyan }
function Write-Ok   { param($msg) Write-Host "  OK: $msg" -ForegroundColor Green }

$UvUrl  = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
$OutDir = Join-Path $ProjectDir "release"
$Stage  = Join-Path $OutDir "LiveTranslate"

$Sha   = (& git rev-parse --short HEAD).Trim()
$Stamp = Get-Date -Format "yyyyMMdd"
$Tag   = if ($Version) { $Version } else { "$Stamp-$Sha" }
$ZipPath = Join-Path $OutDir "LiveTranslate-portable-$Tag.zip"

# Files only needed for the git-clone workflow; the portable zip ships its own launcher.
$DropList = @("install.bat", "install.ps1", "update.bat", "start.bat",
              "build_release.ps1", "CLAUDE.md", "test_audio.py", ".gitignore", "screenshot",
              "tests", ".github")

# ── 1. Clean staging ──
Write-Step "Preparing staging directory..."
if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

# ── 2. Export tracked source via git archive ──
Write-Step "Exporting source (git archive HEAD)..."
$Tar = Join-Path $OutDir "src.tar"
& git archive --format=tar -o $Tar HEAD
if ($LASTEXITCODE -ne 0) { throw "git archive failed" }
& tar -x -f $Tar -C $Stage
Remove-Item $Tar
foreach ($d in $DropList) {
    $p = Join-Path $Stage $d
    if (Test-Path $p) { Remove-Item -Recurse -Force $p }
}
Write-Ok "Source exported"

# ── 3. Download and bundle uv ──
Write-Step "Downloading uv..."
$UvZip = Join-Path $OutDir "uv.zip"
Invoke-WebRequest -Uri $UvUrl -OutFile $UvZip
$ToolsDir = Join-Path $Stage "tools"
New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null
Expand-Archive -Path $UvZip -DestinationPath $ToolsDir -Force
Remove-Item $UvZip
$UvExe = Join-Path $ToolsDir "uv.exe"
if (-not (Test-Path $UvExe)) { throw "uv.exe not found after extract" }
Write-Ok ("Bundled " + (& $UvExe --version))

# ── 4. Write portable launcher + bootstrap ──
Write-Step "Writing launcher..."
$StartBat = @'
@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".venv\.livetranslate-ready" goto setup
goto launch

:setup
    echo First run: setting up environment. This downloads Python and dependencies and may take several minutes...
    powershell -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1"
    if errorlevel 1 (
        echo.
        echo [ERROR] Setup failed. See messages above.
        pause
        exit /b 1
    )

:launch
echo Starting LiveTranslate...
.venv\Scripts\python.exe main.py
if errorlevel 1 (
    echo.
    echo [ERROR] LiveTranslate exited with an error.
    pause
)
'@
Set-Content -Path (Join-Path $Stage "start.bat") -Value $StartBat -Encoding ASCII

$Bootstrap = @'
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Uv = Join-Path $Root "tools\uv.exe"
$Ready = Join-Path $Root ".venv\.livetranslate-ready"
$env:UV_LINK_MODE = "copy"

# Keep every download inside the app folder instead of the system drive:
# managed Python would default to %APPDATA%\uv, the wheel cache (several GB
# with CUDA torch) to %LOCALAPPDATA%\uv, temp files to %TEMP% on C:.
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root "tools\python"
$env:UV_CACHE_DIR = Join-Path $Root ".uv-cache"
$env:TMP = Join-Path $Root ".tmp"
$env:TEMP = $env:TMP
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null

# A failed setup must never leave the environment looking complete.
Remove-Item -LiteralPath $Ready -Force -ErrorAction SilentlyContinue

function Enable-SystemProxy {
    # uv (Python download) and pip honor *_PROXY env vars but not the Windows
    # registry system proxy; bridge it here. An already-set env proxy wins.
    if ($env:HTTPS_PROXY -or $env:HTTP_PROXY) {
        Write-Host "Using proxy from environment" -ForegroundColor Gray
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
        Write-Host "Detected Windows system proxy: $https (applied to uv/pip)" -ForegroundColor Green
    } catch {}
}
Enable-SystemProxy

$uvOk = $false
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $null = & $Uv --version 2>&1
    if ($LASTEXITCODE -eq 0) { $uvOk = $true }
} catch {} finally {
    $ErrorActionPreference = $prevEap
}
if (-not $uvOk) { Write-Host "Bundled uv.exe is not usable" -ForegroundColor Red; exit 1 }

function Test-VenvPythonSupported {
    param([string]$PythonExe)
    if (-not (Test-Path $PythonExe)) { return $false }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $ver = (@(& $PythonExe --version 2>&1) -join " ").Trim()
        if ($LASTEXITCODE -ne 0) { return $false }
        if ($ver -notmatch "Python (\d+)\.(\d+)") { return $false }
        $major = [int]$Matches[1]
        $minor = [int]$Matches[2]
        return ($major -eq 3 -and $minor -ge 10 -and $minor -le 12)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

$Py = ".venv\Scripts\python.exe"
if ((Test-Path ".venv") -and -not (Test-VenvPythonSupported $Py)) {
    Write-Host "Existing .venv is broken or uses an unsupported Python version; recreating..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue
}

Write-Host "Creating virtual environment with Python 3.12..." -ForegroundColor Cyan
& $Uv venv --python 3.12 --managed-python --allow-existing .venv
if ($LASTEXITCODE -ne 0) { Write-Host "Failed to create venv" -ForegroundColor Red; exit 1 }

# Blackwell (sm_120+) needs cu128; older NVIDIA uses cu126; no GPU falls back to CPU
$TargetVariant = "cpu"
$Index = "https://download.pytorch.org/whl/cpu"
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $rawCc = @(& nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null)
        if ($LASTEXITCODE -eq 0 -and $rawCc.Count -gt 0) {
            $ccLines = @(
                $rawCc |
                ForEach-Object { ([string]$_) -split '[\r\n]+' } |
                ForEach-Object { $_.Trim() } |
                Where-Object { $_ -ne "" }
            )
            $maxCap = $null
            $maxCapStr = ""
            foreach ($line in $ccLines) {
                $parsed = 0.0
                if ([double]::TryParse(
                        $line,
                        [System.Globalization.NumberStyles]::Float,
                        [System.Globalization.CultureInfo]::InvariantCulture,
                        [ref]$parsed)) {
                    if ($null -eq $maxCap -or $parsed -gt $maxCap) {
                        $maxCap = $parsed
                        $maxCapStr = $line
                    }
                }
            }
            if ($null -ne $maxCap) {
                if ($maxCap -ge 12.0) {
                    $TargetVariant = "cu128"
                    $Index = "https://download.pytorch.org/whl/cu128"
                } else {
                    $TargetVariant = "cu126"
                    $Index = "https://download.pytorch.org/whl/cu126"
                }
                Write-Host "NVIDIA GPU detected (compute $maxCapStr), using $Index" -ForegroundColor Green
            }
        }
    }
} catch {} finally {
    $ErrorActionPreference = $prevEap
}
if ($TargetVariant -eq "cpu") { Write-Host "No NVIDIA GPU detected, installing CPU-only PyTorch" -ForegroundColor Yellow }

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

$InstalledTorch = Get-InstalledDistVersion $Py "torch"
$InstalledTorchAudio = Get-InstalledDistVersion $Py "torchaudio"

$ForceTorchReinstall = $false
if ($InstalledTorch -and -not (Test-TorchVariantMatch $InstalledTorch $TargetVariant)) {
    Write-Host "Installed PyTorch ($InstalledTorch) does not match target ($TargetVariant); reinstalling..." -ForegroundColor Yellow
    $ForceTorchReinstall = $true
} elseif ($InstalledTorchAudio -and ($InstalledTorchAudio -match '\+') -and -not (Test-TorchVariantMatch $InstalledTorchAudio $TargetVariant)) {
    Write-Host "Installed torchaudio ($InstalledTorchAudio) does not match target ($TargetVariant); reinstalling..." -ForegroundColor Yellow
    $ForceTorchReinstall = $true
} elseif ($InstalledTorch) {
    $preCheck = Invoke-TorchVerify $Py
    if ($preCheck.ExitCode -ne 0) {
        Write-Host "Installed PyTorch ($InstalledTorch) failed to import; reinstalling..." -ForegroundColor Yellow
        $ForceTorchReinstall = $true
    }
}

Write-Host "Installing PyTorch (this may take a while)..." -ForegroundColor Cyan
if ($ForceTorchReinstall) {
    & $Uv pip install --python $Py --reinstall torch torchaudio --index-url $Index
} else {
    & $Uv pip install --python $Py torch torchaudio --index-url $Index
}
if ($LASTEXITCODE -ne 0) { Write-Host "PyTorch install failed" -ForegroundColor Red; exit 1 }

$DistTorch = Get-InstalledDistVersion $Py "torch"
if (-not (Test-TorchVariantMatch $DistTorch $TargetVariant)) {
    Write-Host "Installed PyTorch ($DistTorch) does not match target ($TargetVariant)" -ForegroundColor Red
    exit 1
}

Write-Host "Installing dependencies..." -ForegroundColor Cyan
& $Uv pip install --python $Py -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Dependency install failed" -ForegroundColor Red; exit 1 }

& $Uv pip install --python $Py "yasbd-lib>=0.15,<1.0"
if ($LASTEXITCODE -ne 0) { Write-Host "yasbd-lib install failed" -ForegroundColor Red; exit 1 }

$torchCheck = Invoke-TorchVerify $Py
if ($torchCheck.ExitCode -ne 0) {
    Write-Host "PyTorch ($DistTorch) was installed, but 'import torch' failed:" -ForegroundColor Red
    if ($torchCheck.Stderr) { Write-Host $torchCheck.Stderr -ForegroundColor Yellow }
    if ($torchCheck.Stderr -match 'WinError 126|WinError 1114|vcruntime|msvcp|Visual C\+\+|c10\.dll|shm\.dll') {
        Write-Host "Hint: Install Microsoft Visual C++ Redistributable (x64): https://aka.ms/vs/17/release/vc_redist.x64.exe" -ForegroundColor Yellow
    }
    exit 1
}
$VerifiedTorch = $torchCheck.Version
if (-not (Test-TorchVariantMatch $VerifiedTorch $TargetVariant)) {
    Write-Host "Installed PyTorch ($VerifiedTorch) does not match target ($TargetVariant)" -ForegroundColor Red
    exit 1
}

& $Uv pip check --python $Py
if ($LASTEXITCODE -ne 0) { Write-Host "Installed dependencies are inconsistent" -ForegroundColor Red; exit 1 }

Set-Content -LiteralPath $Ready -Value (Get-Date -Format o) -Encoding ascii

# The wheel cache and temp files are only needed during setup; drop them so
# the app folder does not keep a second copy of every downloaded wheel.
Remove-Item -Recurse -Force $env:UV_CACHE_DIR, $env:TMP -ErrorAction SilentlyContinue

Write-Host "Setup complete." -ForegroundColor Green
'@
$BootstrapPath = Join-Path $Stage "bootstrap.ps1"
Set-Content -Path $BootstrapPath -Value $Bootstrap -Encoding ASCII
$parseErrors = $null
[void][System.Management.Automation.Language.Parser]::ParseFile($BootstrapPath, [ref]$null, [ref]$parseErrors)
if ($parseErrors -and $parseErrors.Count -gt 0) {
    throw "Generated bootstrap.ps1 has PowerShell syntax errors: $($parseErrors | ForEach-Object { $_.Message } | Out-String)"
}
Write-Ok "Launcher written and syntax-checked"

# ── 5. Zip ──
Write-Step "Creating archive..."
Compress-Archive -Path $Stage -DestinationPath $ZipPath -Force
$sizeMb = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
Write-Ok "Created $ZipPath ($sizeMb MB)"
Write-Host "`nDone. Distribute: $ZipPath" -ForegroundColor Green
