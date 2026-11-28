# Paradigm Sprite Forge - sets up the program on this PC.
# Run by the installer (or by double-clicking "Install.bat" in a downloaded copy).
# 1. Gets a private copy of Python (does not touch anything else on the PC)
# 2. Installs the AI libraries (PyTorch for NVIDIA cards, about 3 GB)
# 3. Puts a "Paradigm Sprite Forge" icon on the desktop
# The AI picture models themselves (about 11 GB) are downloaded from inside the
# app, under Settings & AI, so you can see the progress.
param([string]$AppDir = (Split-Path -Parent $PSScriptRoot), [switch]$NoShortcut)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location $AppDir
$log = Join-Path $AppDir 'install-log.txt'
Start-Transcript -Path $log -Append | Out-Null

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Yellow }

try {
    $uv = Join-Path $AppDir 'tools\uv.exe'
    if (-not (Test-Path $uv)) {
        Step 'Getting the Python installer helper (uv)'
        New-Item -ItemType Directory -Force (Join-Path $AppDir 'tools') | Out-Null
        $zip = Join-Path $env:TEMP 'uv-win.zip'
        Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip
        Expand-Archive $zip -DestinationPath (Join-Path $AppDir 'tools') -Force
        Remove-Item $zip
    }
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $AppDir 'python'
    $env:UV_CACHE_DIR = Join-Path $AppDir 'uv-cache'
    $venv = Join-Path $AppDir '.venv'
    $py = Join-Path $venv 'Scripts\python.exe'

    if (-not (Test-Path $py)) {
        Step 'Setting up a private copy of Python 3.12'
        & $uv venv --python 3.12 $venv
        if ($LASTEXITCODE) { throw 'Could not set up Python.' }
    }

    Step 'Installing PyTorch for NVIDIA graphics cards (about 3 GB, this is the slow part)'
    & $uv pip install --python $py torch torchvision --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE) { throw 'Could not install PyTorch.' }

    Step 'Installing the picture libraries'
    & $uv pip install --python $py -r (Join-Path $AppDir 'requirements.txt')
    if ($LASTEXITCODE) { throw 'Could not install the libraries.' }

    Step 'Checking the graphics card'
    & $py -c "import torch; ok=torch.cuda.is_available(); print('Graphics card:', torch.cuda.get_device_name(0) if ok else 'NOT FOUND (the app will run in demo mode)')"

    Remove-Item -Recurse -Force $env:UV_CACHE_DIR -ErrorAction SilentlyContinue

    if (-not $NoShortcut) {
        Step 'Adding the desktop icon'
        $ws = New-Object -ComObject WScript.Shell
        $desktop = [Environment]::GetFolderPath('Desktop')
        $lnk = $ws.CreateShortcut((Join-Path $desktop 'Paradigm Sprite Forge.lnk'))
        $lnk.TargetPath = Join-Path $venv 'Scripts\pythonw.exe'
        $lnk.Arguments = '-m forge.server'
        $lnk.WorkingDirectory = $AppDir
        $lnk.IconLocation = (Join-Path $AppDir 'windows\icon.ico') + ',0'
        $lnk.Description = 'Make game sprites, animations and tilesets'
        $lnk.Save()
    }
    Step 'All done! Double-click "Paradigm Sprite Forge" on your desktop.'
    Stop-Transcript | Out-Null
    exit 0
}
catch {
    Write-Host ""
    Write-Host "Setup stopped: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Check your internet connection and run it again; it carries on where it stopped."
    Write-Host "Details are saved in $log"
    Stop-Transcript | Out-Null
    exit 1
}
