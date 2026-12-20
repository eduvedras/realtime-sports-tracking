# Runs every row of the results table: each row adds one optimization to the previous one.
# Each configuration is measured two ways, 3 runs each, keeping the median run:
#   throughput  frames as fast as the pipeline takes them    -> results/bench/rowN.json     (FPS)
#   live        frames released at 25 fps, like a camera      -> results/bench/rowN_rt.json  (latency)
# Unpaced runs fill every queue, so their end-to-end latency is mostly queueing time (Little's law); latency
# is only meaningful at the live rate.
# Usage (from the repo root, after building): powershell -ExecutionPolicy Bypass -File scripts\bench_all.ps1
param(
    [string]$Video = "data\videos\bench.mp4",
    [string]$Models = "models",
    [int]$Runs = 3,
    [string]$Exe = "out\build\windows\rtt_run.exe"
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"
# Native stderr lines become error records under redirection in Windows PowerShell; "Stop" would turn an
# FFmpeg warning into a failed benchmark. Every rtt_run call checks its exit code instead.
$ErrorActionPreference = "Continue"
$out = "results\bench"
New-Item -ItemType Directory -Force $out, "results\_runs" | Out-Null

$fp32 = "$Models\yolo26s_sportsmot.fp32.engine"
$fp16 = "$Models\yolo26s_sportsmot.fp16.engine"
$int8 = "$Models\yolo26s_sportsmot.int8.engine"
$gpuTail = @("--decode", "nvdec", "--gpu-preprocess", "--pinned", "--overlay", "gpu", "--encode", "nvenc")

$rows = @(
    @{ n = 0; label = "Baseline: CPU decode, CPU pre/overlay/encode, TensorRT FP32, sequential";
       args = @("--engine", $fp32, "--decode", "cpu", "--overlay", "cpu", "--encode", "cpu") },
    @{ n = 1; label = "+ FP16 engine";
       args = @("--engine", $fp16, "--decode", "cpu", "--overlay", "cpu", "--encode", "cpu") },
    @{ n = 2; label = "+ pinned memory, async copies";
       args = @("--engine", $fp16, "--decode", "cpu", "--pinned", "--overlay", "cpu", "--encode", "cpu") },
    @{ n = 3; label = "+ fused CUDA preprocessing kernel";
       args = @("--engine", $fp16, "--decode", "cpu", "--pinned", "--gpu-preprocess", "--overlay", "cpu", "--encode", "cpu") },
    @{ n = 4; label = "+ NVDEC decode (frames stay on the GPU for inference)";
       args = @("--engine", $fp16, "--decode", "nvdec", "--pinned", "--gpu-preprocess", "--overlay", "cpu", "--encode", "cpu") },
    @{ n = 5; label = "+ GPU overlay + NVENC (zero-copy end to end)";
       args = @("--engine", $fp16) + $gpuTail },
    @{ n = 6; label = "+ pipelining: 3 threads, 4 frames in flight";
       args = @("--engine", $fp16) + $gpuTail + @("--pipelined", "--slots", "4") },
    @{ n = 7; label = "+ INT8 engine (explicit Q/DQ)";
       args = @("--engine", $int8) + $gpuTail + @("--pipelined", "--slots", "4") }
)

function Invoke-Runs($name, $label, $cfgArgs, $key) {
    # Not "$runs": PowerShell names are case-insensitive, so it would overwrite the -Runs parameter.
    $results = @()
    for ($i = 0; $i -lt $Runs; $i++) {
        $json = "results\_runs\${name}_$i.json"
        & $Exe --input $Video @cfgArgs --label $label --bench $json --out-video "results\_runs\${name}.mp4" | Write-Host
        if ($LASTEXITCODE -ne 0) { throw "rtt_run failed for $name" }
        $d = Get-Content $json | ConvertFrom-Json
        $results += @{ v = (& $key $d); p = $json }
    }
    if ($results.Count -ne $Runs) { throw "expected $Runs runs for $name, got $($results.Count)" }
    $sorted = $results | Sort-Object { $_.v }
    $median = $sorted[[int][math]::Floor($Runs / 2)]
    Copy-Item $median.p "$out\$name.json" -Force
    $spread = if ($sorted[0].v -gt 0) { 100 * ($sorted[-1].v - $sorted[0].v) / $sorted[0].v } else { 0 }
    Write-Host ("{0}: median {1:N2} (spread {2:N1}% over {3} runs)" -f $name, $median.v, $spread, $Runs)
}

function Invoke-Config($name, $label, $cfgArgs) {
    Invoke-Runs $name $label $cfgArgs { param($d) $d.fps }
    Invoke-Runs "${name}_rt" $label ($cfgArgs + @("--realtime")) { param($d) $d.e2e_ms.p50 }
}

foreach ($r in $rows) {
    $engine = $r.args[1]
    if (-not (Test-Path $engine)) { Write-Host "skip row $($r.n): $engine missing"; continue }
    Invoke-Config "row$($r.n)" $r.label $r.args
}

# Multi-camera batching: the same clip on N "cameras", one batch = one frame per camera.
$best = if (Test-Path $int8) { $int8 } else { $fp16 }
foreach ($c in 1, 2, 4, 8) {
    Invoke-Config "batch$c" "$c cameras, batched" (@("--engine", $best) + $gpuTail + @("--pipelined", "--slots", "4", "--cameras", "$c"))
}
