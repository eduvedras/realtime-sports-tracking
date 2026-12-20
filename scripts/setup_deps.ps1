# Downloads the native toolchain into third_party/ (git-ignored). No admin rights, no installers:
# every piece is a redistributable archive, so the build is reproducible from a clean machine.
#   CUDA 13.0.3   NVIDIA redist zips (driver 581 supports CUDA 13.0)   nvcc, cudart, CCCL, NVTX, Nsight Systems
#   TensorRT      10.16.1 zip for CUDA 13.x
#   FFmpeg        8.1 shared build (BtbN) with NVDEC/NVENC, headers and import libs
#   Eigen 3.4.0, nlohmann/json 3.11.3   header-only
# Usage: powershell -ExecutionPolicy Bypass -File scripts\setup_deps.ps1
$ErrorActionPreference = "Stop"
$root = Resolve-Path "$PSScriptRoot\.."
$tp = Join-Path $root "third_party"
$dl = Join-Path $tp "_downloads"
New-Item -ItemType Directory -Force $tp, $dl | Out-Null

function Get-File($url, $name) {
    $out = Join-Path $dl $name
    if (-not (Test-Path $out)) {
        Write-Host "download $name"
        curl.exe -fL --retry 3 --ssl-no-revoke -o "$out.part" $url
        if ($LASTEXITCODE -ne 0) { throw "download failed: $url" }
        Move-Item "$out.part" $out
    }
    return $out
}

function Expand-Into($zip, $dest, [switch]$Flatten) {
    # Flatten: the archive holds one top folder; merge its contents into $dest.
    $tmp = Join-Path $dl ("x_" + [IO.Path]::GetFileNameWithoutExtension($zip))
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    tar.exe -xf $zip -C (New-Item -ItemType Directory -Force $tmp).FullName
    if ($LASTEXITCODE -ne 0) { throw "extract failed: $zip" }
    $src = if ($Flatten) { (Get-ChildItem $tmp -Directory | Select-Object -First 1).FullName } else { $tmp }
    New-Item -ItemType Directory -Force $dest | Out-Null
    robocopy $src $dest /E /NFL /NDL /NJH /NJS /NP | Out-Null
    Remove-Item -Recurse -Force $tmp
}

# CUDA toolkit pieces, merged into one tree that CMake's FindCUDAToolkit understands.
$cuda = Join-Path $tp "cuda"
if (-not (Test-Path "$cuda\bin\nvcc.exe")) {
    $redist = "https://developer.download.nvidia.com/compute/cuda/redist"
    $manifest = curl.exe -s --ssl-no-revoke "$redist/redistrib_13.0.3.json" | ConvertFrom-Json
    foreach ($c in "cuda_nvcc", "cuda_crt", "libnvvm", "cuda_cudart", "cuda_cccl", "cuda_nvtx",
                   "cuda_profiler_api", "cuda_nvrtc", "nsight_systems") {
        $rel = $manifest.$c.'windows-x86_64'.relative_path
        Expand-Into (Get-File "$redist/$rel" (Split-Path $rel -Leaf)) $cuda -Flatten
    }
}

$trt = Join-Path $tp "tensorrt"
if (-not (Test-Path "$trt\include\NvInfer.h")) {
    $url = "https://developer.download.nvidia.com/compute/machine-learning/tensorrt/10.16.1/zip/TensorRT-10.16.1.11.Windows.amd64.cuda-13.2.zip"
    Expand-Into (Get-File $url "tensorrt-10.16.1.zip") $trt -Flatten
}

$ff = Join-Path $tp "ffmpeg"
if (-not (Test-Path "$ff\include\libavcodec\avcodec.h")) {
    $url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-gpl-shared-8.1.zip"
    Expand-Into (Get-File $url "ffmpeg-8.1-shared.zip") $ff -Flatten
}

$eigen = Join-Path $tp "eigen"
if (-not (Test-Path "$eigen\Eigen\Core")) {
    Expand-Into (Get-File "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip" "eigen-3.4.0.zip") $eigen -Flatten
}

$json = Join-Path $tp "nlohmann\include\nlohmann"
if (-not (Test-Path "$json\json.hpp")) {
    New-Item -ItemType Directory -Force $json | Out-Null
    Copy-Item (Get-File "https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp" "json.hpp") "$json\json.hpp"
}

Write-Host "third_party ready:"
Get-ChildItem $tp -Directory | Where-Object Name -ne "_downloads" | ForEach-Object { "  " + $_.Name }
Write-Host "Runtime DLLs: add these to PATH (scripts\env.ps1 does it for the current shell):"
Write-Host "  $cuda\bin;$trt\bin;$trt\lib;$ff\bin"
