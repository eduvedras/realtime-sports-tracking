# Dot-source in a PowerShell session: . .\scripts\env.ps1
# Puts the third_party toolchain on PATH and sets the variables CMake reads.
$tp = (Resolve-Path "$PSScriptRoot\..\third_party").Path
$env:CUDA_PATH = "$tp\cuda"
$env:CUDAToolkit_ROOT = "$tp\cuda"
$env:TENSORRT_ROOT = "$tp\tensorrt"
$env:FFMPEG_ROOT = "$tp\ffmpeg"
$nsys = Get-ChildItem "$tp\cuda" -Recurse -Filter nsys.exe -ErrorAction SilentlyContinue | Select-Object -First 1
$extra = @("$tp\cuda\bin", "$tp\cuda\bin\x64", "$tp\tensorrt\bin", "$tp\tensorrt\lib", "$tp\ffmpeg\bin")
if ($nsys) { $extra += $nsys.DirectoryName }
$env:PATH = ($extra -join ";") + ";" + $env:PATH
