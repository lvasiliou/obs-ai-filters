# Copies the staged plugin into OBS Studio's per-machine plugin folder
# (%ProgramData%\obs-studio\plugins\obs-ai-background). Use -Uninstall to remove it.
param([switch]$Uninstall)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root "dist\obs-ai-background"
$dest = Join-Path $env:ProgramData "obs-studio\plugins\obs-ai-background"

if (Get-Process obs64 -ErrorAction SilentlyContinue) {
    throw "OBS Studio is running. Close it first, then run this script again."
}

if ($Uninstall) {
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
    Write-Host "Removed $dest"
    return
}

if (-not (Test-Path (Join-Path $stage "bin\64bit\obs-ai-background.dll"))) {
    throw "Nothing staged in $stage. Run scripts\build.ps1 first."
}

New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item (Join-Path $stage "*") $dest -Recurse -Force
Write-Host "Installed to $dest"
Write-Host "Start OBS, right-click a video source > Filters > + > AI Background (blur / replace)."
