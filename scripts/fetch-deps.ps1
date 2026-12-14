# Fetches everything needed to build obs-ai-background into ./deps:
#   - libobs headers matching the installed OBS Studio (github.com/obsproject/obs-studio)
#   - an import library generated from the installed obs.dll
#   - ONNX Runtime with the DirectML execution provider (nuget.org, Microsoft)
#   - the DirectML redistributable (nuget.org, Microsoft)
#   - a small portrait segmentation model
#   - the DeepFilterNet3 streaming speech-enhancement model
param(
    [string]$ObsDir = "$env:ProgramFiles\obs-studio",
    [string]$ObsTag = "",
    [string]$OrtVersion = "1.22.1",
    [string]$DmlVersion = "1.15.4",
    [string]$ModelUrl = "https://raw.githubusercontent.com/royshil/obs-backgroundremoval/1.3.0/data/models/mediapipe.onnx",
    [string]$AudioModelUrl = "https://raw.githubusercontent.com/grazder/DeepFilterNet/torchDF_main/models/DeepFilterNet3_torchDF_onnx.tar"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$root = Split-Path -Parent $PSScriptRoot
$deps = Join-Path $root "deps"
$dl = Join-Path $deps "_downloads"
New-Item -ItemType Directory -Force $deps, $dl | Out-Null

function Get-VsTool([string]$name) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $vswhere -latest -products * -property installationPath
    $tool = Get-ChildItem "$vs\VC\Tools\MSVC" -Directory | Sort-Object Name -Descending |
        ForEach-Object { Join-Path $_.FullName "bin\Hostx64\x64\$name" } |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $tool) { throw "$name not found; install the Visual Studio C++ workload." }
    $tool
}

# --- libobs headers -------------------------------------------------------
$obsDll = Join-Path $ObsDir "bin\64bit\obs.dll"
if (-not (Test-Path $obsDll)) { throw "obs.dll not found under $ObsDir (pass -ObsDir)." }
if (-not $ObsTag) {
    $ObsTag = ((Get-Item (Join-Path $ObsDir "bin\64bit\obs64.exe")).VersionInfo.ProductVersion -split '[-+ ]')[0]
}

$obsSrc = Join-Path $deps "obs-studio"
if (-not (Test-Path (Join-Path $obsSrc "libobs\obs-module.h"))) {
    Write-Host "Cloning libobs headers for OBS $ObsTag..."
    if (Test-Path $obsSrc) { Remove-Item -Recurse -Force $obsSrc }
    git -c core.longpaths=true clone --quiet -c core.longpaths=true --depth 1 --branch $ObsTag --filter=blob:none --sparse https://github.com/obsproject/obs-studio.git $obsSrc
    if ($LASTEXITCODE) { throw "git clone failed for tag $ObsTag" }
    git -C $obsSrc sparse-checkout set libobs
    if ($LASTEXITCODE) { throw "git sparse-checkout failed" }
}

# libobs generates this header at build time; plugins only need the two flags.
$generated = Join-Path $deps "generated"
New-Item -ItemType Directory -Force $generated | Out-Null
@("#pragma once", "#define OBS_RELEASE_CANDIDATE 0", "#define OBS_BETA 0") |
    Set-Content -Encoding ascii (Join-Path $generated "obsconfig.h")

# --- obs.lib from the installed obs.dll ------------------------------------
$libDir = Join-Path $deps "obs-lib"
New-Item -ItemType Directory -Force $libDir | Out-Null
Write-Host "Generating obs.lib from $obsDll..."
$exports = & (Get-VsTool "dumpbin.exe") /nologo /exports $obsDll
$names = foreach ($line in $exports) {
    if ($line -match '^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]{8}\s+(\S+)') { $Matches[1] }
}
if (-not $names) { throw "no exports parsed from obs.dll" }
$def = Join-Path $libDir "obs.def"
@("LIBRARY obs", "EXPORTS") + ($names | ForEach-Object { "    $_" }) | Set-Content -Encoding ascii $def
& (Get-VsTool "lib.exe") /nologo "/def:$def" /machine:x64 "/out:$(Join-Path $libDir 'obs.lib')" | Out-Null
if ($LASTEXITCODE) { throw "lib.exe failed" }

# --- NuGet packages --------------------------------------------------------
function Get-NuGet([string]$id, [string]$version) {
    $lower = $id.ToLowerInvariant()
    $zip = Join-Path $dl "$lower.$version.zip"
    $out = Join-Path $dl "$lower.$version"
    if (-not (Test-Path $out)) {
        Write-Host "Downloading $id $version..."
        Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/$lower/$version/$lower.$version.nupkg" -OutFile $zip
        Expand-Archive $zip $out
    }
    $out
}

$ort = Get-NuGet "Microsoft.ML.OnnxRuntime.DirectML" $OrtVersion
$ortOut = Join-Path $deps "onnxruntime"
New-Item -ItemType Directory -Force "$ortOut\include", "$ortOut\lib", "$ortOut\bin" | Out-Null
Copy-Item "$ort\build\native\include\*" "$ortOut\include" -Recurse -Force
Copy-Item "$ort\runtimes\win-x64\native\onnxruntime.lib" "$ortOut\lib" -Force
Copy-Item "$ort\runtimes\win-x64\native\onnxruntime.dll" "$ortOut\bin" -Force

$dml = Get-NuGet "Microsoft.AI.DirectML" $DmlVersion
$dmlOut = Join-Path $deps "directml"
New-Item -ItemType Directory -Force "$dmlOut\include", "$dmlOut\bin" | Out-Null
Copy-Item "$dml\include\*" "$dmlOut\include" -Recurse -Force
Copy-Item "$dml\bin\x64-win\DirectML.dll" "$dmlOut\bin" -Force

# --- model -----------------------------------------------------------------
$models = Join-Path $deps "models"
New-Item -ItemType Directory -Force $models | Out-Null
$model = Join-Path $models ([IO.Path]::GetFileName(([Uri]$ModelUrl).AbsolutePath))
if (-not (Test-Path $model)) {
    Write-Host "Downloading model $ModelUrl..."
    Invoke-WebRequest $ModelUrl -OutFile $model
}

# --- audio model (DeepFilterNet3 streaming ONNX export) --------------------
$audioModels = Join-Path $deps "models-audio"
New-Item -ItemType Directory -Force $audioModels | Out-Null
$audioModel = Join-Path $audioModels "deepfilternet3.onnx"
if (-not (Test-Path $audioModel)) {
    Write-Host "Downloading audio model $AudioModelUrl..."
    $extract = Join-Path $dl "dfn3"
    if (Test-Path $extract) { Remove-Item -Recurse -Force $extract }
    New-Item -ItemType Directory -Force $extract | Out-Null
    $tar = Join-Path $extract "dfn3.tar"
    Invoke-WebRequest $AudioModelUrl -OutFile $tar
    tar -xf $tar -C $extract "DeepFilterNet3_torchDF_onnx/denoiser_model.onnx"
    if ($LASTEXITCODE) { throw "could not extract the audio model" }
    Copy-Item (Join-Path $extract "DeepFilterNet3_torchDF_onnx\denoiser_model.onnx") $audioModel
}

Write-Host "Dependencies ready in $deps"
