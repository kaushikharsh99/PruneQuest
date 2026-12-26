# PruneQuest One-Command Installer for Windows (PowerShell).
# Detects NVIDIA CUDA vs CPU hardware and installs PruneQuest into an isolated
# environment with launcher shims added to User PATH.

param(
    [switch]$WithEval,
    [switch]$WithRecovery,
    [switch]$WithQuantization,
    [switch]$AllExtras,
    [switch]$Cpu,
    [string]$Version = "",
    [ValidateSet("git", "pypi")]
    [string]$Source = "git",
    [string]$Prefix = (Join-Path $HOME ".prunequest\env"),
    [switch]$DryRun,
    [switch]$Uninstall,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$RepoUrl = "https://github.com/kaushikharsh99/PruneQuest.git"
$BinDir = Join-Path $HOME ".prunequest\bin"

if ($Help) {
    Write-Host @"
PruneQuest Installer (Windows PowerShell)

Usage: install.ps1 [options]

Options:
  -WithEval          Install optional lm-eval harness extra
  -WithRecovery      Install optional PEFT LoRA recovery extra
  -WithQuantization  Install optional bitsandbytes/optimum export extra
  -AllExtras         Install studio, eval, recovery, and quantization extras
  -Cpu               Force CPU-only PyTorch wheel index
  -Version TAG       Install a specific git tag (e.g. v0.3.0) or PyPI version
  -Source MODE       Package source: git (default) or pypi
  -Prefix DIR        Virtual environment path (default: ~\.prunequest\env)
  -DryRun            Print detected hardware and planned commands without installing
  -Uninstall         Remove the managed virtual environment and launcher shims
  -Help              Show this help message
"@
    exit 0
}

function Invoke-Step {
    param([string]$Exe, [string[]]$ArgsList)
    if ($DryRun) {
        Write-Host "[dry-run] $Exe $($ArgsList -join ' ')"
    } else {
        & $Exe @ArgsList
        if ($LASTEXITCODE -ne 0) {
            throw "Command failed ($LASTEXITCODE): $Exe $($ArgsList -join ' ')"
        }
    }
}

if ($Uninstall) {
    Write-Host "Removing PruneQuest environment at $Prefix..."
    if ($DryRun) {
        Write-Host "[dry-run] Remove-Item -Recurse -Force $Prefix"
        Write-Host "[dry-run] Remove-Item -Force $BinDir\prunequest.cmd, $BinDir\flap.cmd"
    } else {
        if (Test-Path $Prefix) { Remove-Item -Recurse -Force $Prefix }
        Remove-Item -Force (Join-Path $BinDir "prunequest.cmd") -ErrorAction SilentlyContinue
        Remove-Item -Force (Join-Path $BinDir "flap.cmd") -ErrorAction SilentlyContinue
    }
    Write-Host "Done. Saved runs in .\runs were left untouched."
    exit 0
}

$Extras = [System.Collections.Generic.List[string]]@("studio")
if ($WithEval -or $AllExtras) { $Extras.Add("eval") }
if ($WithRecovery -or $AllExtras) { $Extras.Add("recovery") }
if ($WithQuantization -or $AllExtras) { $Extras.Add("quantization") }
$ExtrasCsv = ($Extras | Select-Object -Unique) -join ","

function Detect-TorchIndex {
    if ($Cpu) { return "https://download.pytorch.org/whl/cpu" }
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $out = (& $smi.Source 2>$null | Out-String)
        if ($out -match 'CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)') {
            $major = [int]$Matches[1]
            $minor = [int]$Matches[2]
            if ($major -ge 13) {
                return ""
            } elseif ($major -eq 12 -and $minor -ge 4) {
                return "https://download.pytorch.org/whl/cu124"
            } elseif ($major -eq 12 -and $minor -ge 1) {
                return "https://download.pytorch.org/whl/cu121"
            } elseif (($major -eq 11 -and $minor -ge 8) -or $major -eq 12) {
                return "https://download.pytorch.org/whl/cu118"
            }
        }
        return ""
    }
    return "https://download.pytorch.org/whl/cpu"
}

function Find-Python {
    foreach ($cmd in @("py", "python", "python3")) {
        $found = Get-Command $cmd -ErrorAction SilentlyContinue
        if (-not $found) { continue }
        try {
            $ver = & $cmd -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($ver -match '^(\d+)\.(\d+)$' -and [int]$Matches[1] -eq 3 -and [int]$Matches[2] -ge 10) {
                return $cmd
            }
        } catch {
            continue
        }
    }
    return $null
}

if ((Test-Path "pyproject.toml") -and (Test-Path "src\prunequest\__init__.py")) {
    $PackageSpec = ".[$ExtrasCsv]"
} elseif ($Source -eq "pypi") {
    if ($Version) {
        $CleanVer = $Version.TrimStart("v")
        $PackageSpec = "prunequest[$ExtrasCsv]==$CleanVer"
    } else {
        $PackageSpec = "prunequest[$ExtrasCsv]"
    }
} else {
    if ($Version) {
        $PackageSpec = "prunequest[$ExtrasCsv] @ git+$RepoUrl@$Version"
    } else {
        $PackageSpec = "prunequest[$ExtrasCsv] @ git+$RepoUrl"
    }
}

$TorchIndex = Detect-TorchIndex

Write-Host "==========================================================" -ForegroundColor Green
Write-Host "PruneQuest Installer (Windows PowerShell)" -ForegroundColor Green
Write-Host "=========================================================="
Write-Host "Environment: $Prefix"
Write-Host "Extras:      $ExtrasCsv"
Write-Host "Package:     $PackageSpec"
Write-Host "PyTorch idx: $(if ($TorchIndex) { $TorchIndex } else { 'default PyPI wheel' })"
Write-Host "=========================================================="

$VenvPython = Join-Path $Prefix "Scripts\python.exe"
$Uv = Get-Command uv -ErrorAction SilentlyContinue

if ($Uv) {
    Write-Host "Using uv for fast isolated installation..."
    Invoke-Step $Uv.Source @("venv", "--python", "3.11", $Prefix)
    if ($TorchIndex) {
        Invoke-Step $Uv.Source @("pip", "install", "--python", $VenvPython, "--index-url", $TorchIndex, "torch")
    }
    Invoke-Step $Uv.Source @("pip", "install", "--python", $VenvPython, $PackageSpec)
} else {
    $PythonCmd = Find-Python
    if (-not $PythonCmd) {
        Write-Host "ERROR: Python 3.10+ (or uv) is required. Install Python from https://python.org" -ForegroundColor Red
        exit 1
    }
    Write-Host "Using $PythonCmd venv..."
    Invoke-Step $PythonCmd @("-m", "venv", $Prefix)
    Invoke-Step $VenvPython @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
    if ($TorchIndex) {
        Invoke-Step $VenvPython @("-m", "pip", "install", "--index-url", $TorchIndex, "torch")
    }
    Invoke-Step $VenvPython @("-m", "pip", "install", $PackageSpec)
}

if ($DryRun) {
    Write-Host "[dry-run] Create shims in $BinDir and ensure $BinDir is on User PATH"
} else {
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    $PqExe = Join-Path $Prefix "Scripts\prunequest.exe"
    $FlapExe = Join-Path $Prefix "Scripts\flap.exe"
    Set-Content -Path (Join-Path $BinDir "prunequest.cmd") -Value "@echo off`r`n`"$PqExe`" %*" -Encoding Ascii
    Set-Content -Path (Join-Path $BinDir "flap.cmd") -Value "@echo off`r`n`"$FlapExe`" %*" -Encoding Ascii

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = if ($UserPath) { $UserPath.Split(";") } else { @() }
    if ($Entries -notcontains $BinDir) {
        $NewPath = if ($UserPath) { "$UserPath;$BinDir" } else { $BinDir }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        Write-Host "Added $BinDir to User PATH (open a new terminal to use 'prunequest')."
    }
    try { & $PqExe doctor } catch {}
}

Write-Host ""
Write-Host "PruneQuest installed successfully!" -ForegroundColor Green
Write-Host "Launch PruneQuest Studio:"
Write-Host "    prunequest studio"
