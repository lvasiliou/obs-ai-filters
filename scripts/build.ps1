# Configures, builds and stages the plugin into ./dist/obs-ai-background.
# Pass -BuildDir with a short path if the project sits in a deeply nested folder
# (MSBuild fails on paths over 260 characters).
param([string]$Config = "RelWithDebInfo", [string]$BuildDir = "")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -property installationPath
$cmake = Get-Command cmake -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $cmake) { $cmake = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" }
if (-not (Test-Path $cmake)) { throw "cmake not found" }

$build = if ($BuildDir) { $BuildDir } else { Join-Path $root "build" }
& $cmake -S $root -B $build -A x64
if ($LASTEXITCODE) { throw "cmake configure failed" }
& $cmake --build $build --config $Config --parallel
if ($LASTEXITCODE) { throw "build failed" }
& $cmake --install $build --config $Config
if ($LASTEXITCODE) { throw "install (staging) failed" }

Write-Host "Staged in $(Join-Path $root 'dist\obs-ai-background')"
