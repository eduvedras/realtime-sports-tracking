# Accuracy of every variant, scored by one code path (src/rtt/evaluate.py).
#
#   precision  PyTorch, TensorRT FP32, FP16, INT8 on the original JPEG frames, CPU decode + CPU letterbox
#              (closest to Ultralytics' own preprocessing): only the numeric precision changes.
#   path       FP16 on the H.264 videos the benchmark uses: CPU path (row 1) vs. full GPU path (row 6):
#              checks that the optimizations don't change accuracy (NV12 sampling differs from swscale).
#
# Each C++ run covers every frame of all 45 val sequences: tracks for HOTA, detections every 10th frame
# for mAP. Results are appended to results/accuracy_detection.jsonl and results/accuracy_tracking.jsonl.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\eval_all.ps1
param([string]$Models = "models", [string]$Exe = "out\build\windows\rtt_run.exe", [switch]$SkipPytorch)
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..")
. "$PSScriptRoot\env.ps1"
# Windows PowerShell turns each stderr line of a native program (FFmpeg warnings, uv, progress bars) into
# an error record when output is redirected; under "Stop" that kills the script. Exit codes are checked instead.
$ErrorActionPreference = "Continue"
function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
$root = "results\_eval"
$seqs = Get-ChildItem data\sportsmot\val -Directory | Sort-Object Name

function Invoke-Variant($name, $engine, $inputFor, $extra) {
    if (-not (Test-Path $engine)) { Write-Host "skip $name`: $engine missing"; return }
    $dets = "$root\$name\dets"; $tracks = "$root\$name\tracks"
    New-Item -ItemType Directory -Force $dets, $tracks | Out-Null
    foreach ($s in $seqs) {
        & $Exe --engine $engine --input (& $inputFor $s) @extra --warmup 0 --dets-stride 10 `
            --out-dets "$dets\$($s.Name).txt" --out-mot "$tracks\$($s.Name).txt" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "rtt_run failed: $name $($s.Name)" }
    }
    uv run --no-sync rtt-eval map --dets-dir $dets --name $name; Assert-Ok "map $name"
    uv run --no-sync rtt-eval hota --tracks-dir $tracks --name $name; Assert-Ok "hota $name"
}

$jpeg = { param($s) "$($s.FullName)\img1\%06d.jpg" }
$video = { param($s) "data\videos\val\$($s.Name).mp4" }
$cpuPath = @("--decode", "cpu", "--overlay", "none", "--encode", "none")
$gpuPath = @("--decode", "nvdec", "--gpu-preprocess", "--pinned", "--pipelined", "--overlay", "gpu", "--encode", "nvenc")

if (-not $SkipPytorch) {
    uv run --no-sync rtt-eval pytorch-dets --out-dir "$root\pytorch\dets"; Assert-Ok "pytorch-dets"
    uv run --no-sync rtt-eval map --dets-dir "$root\pytorch\dets" --name "pytorch_fp32"; Assert-Ok "map pytorch"
}
foreach ($p in "fp32", "fp16", "int8") {
    Invoke-Variant "trt_$p" "$Models\yolo26s_sportsmot.$p.engine" $jpeg $cpuPath
}
Invoke-Variant "fp16_video_cpu_path" "$Models\yolo26s_sportsmot.fp16.engine" $video $cpuPath
Invoke-Variant "fp16_video_gpu_path" "$Models\yolo26s_sportsmot.fp16.engine" $video $gpuPath
