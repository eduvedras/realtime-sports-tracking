# Real-time sports player tracking

![Players tracked with boxes and track IDs through a few seconds of a college basketball game as the camera pans; the referee is correctly not tracked](docs/demo.webp)

<sub>Output of the full GPU pipeline (`rtt_run`, FP16, ~270 FPS) on footage the model never saw in training: 5.6 s at the original 25 fps, with the tracker's ID above each box. The model detects players only, so the referee gets no box. Footage: [*Hawaii Basketball – Highlights From Northern Arizona Game*](https://commons.wikimedia.org/wiki/File:Hawaii_Basketball_-_Highlights_From_Northern_Arizona_Game.webm) by Warrior Insider, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), via Wikimedia Commons; resized to 720p for the pipeline and to 800 px wide for this animation, with boxes and IDs drawn by this project.</sub>

Detect and track players in live sports video in C++/CUDA: YOLO26s on TensorRT, a C++ ByteTrack tracker, and a GPU pipeline from decode to overlay. Every optimization has its own flag and is measured against a naive baseline, so each row of the results table can be reproduced on its own.

**On a laptop RTX 3070: from 23.7 to 274.8 frames per second (11.6×) with no loss of accuracy, 16 ms median / 27 ms p99 end-to-end latency on a live 25 fps feed, and 8 cameras on one GPU.**

What's checked, not just measured:
- ONNX and PyTorch agree box for box (544 / 544).
- The C++ tracker reproduces Ultralytics' ByteTrack row for row (45,307 / 45,307).
- Every variant is scored by one evaluation path, cross-checked against Ultralytics' validator to 0.001 mAP.
- Pipelined and sequential runs write identical tracks.

## Results

<!-- RESULTS:BEGIN (summary of results/RESULTS.md, which `uv run rtt-report` generates) -->
Laptop RTX 3070 (8 GB), Windows 11 / WDDM, CUDA 13.0, TensorRT 10.16.1. Benchmark clip: 2,154 frames of 1280×720 H.264, one SportsMOT val sequence per sport. **Max FPS** from unpaced runs. **Live** latency is end to end, frame arrival to encoded output, with frames released at 25 fps like a camera. Median of 3 runs; spread under 5%.

| # | Each step adds one optimization | Max FPS | Speed-up | Live p50 / p99 (ms) | Keeps up with 25 fps |
|---|---|---:|---:|---:|:---:|
| 0 | Baseline: CPU decode, preprocess, overlay and encode; TensorRT FP32; sequential | 23.7 | 1.0× | 4,716 / 7,960 | no |
| 1 | FP16 engine | 25.1 | 1.1× | 855 / 1,640 | no |
| 2 | Pinned memory, async copies | 25.5 | 1.1× | 144 / 1,325 | no |
| 3 | Fused CUDA preprocessing kernel | 50.1 | 2.1× | 27.6 / 42.0 | yes |
| 4 | NVDEC decode into GPU memory | 65.3 | 2.8× | 23.3 / 34.6 | yes |
| 5 | GPU overlay + NVENC: the frame never leaves the GPU | 188.3 | 7.9× | 16.7 / 27.1 | yes |
| 6 | Pipelining: 3 threads, 4 frames in flight | **274.8** | **11.6×** | **16.4 / 26.8** | yes |
| 7 | INT8 engine (explicit Q/DQ) | 330.9 | 14.0× | 19.1 / 31.5 | yes |

**Accuracy** (SportsMOT val; mAP on every 10th frame, HOTA with TrackEval on full sequences):

| Variant | mAP50 | mAP50-95 | HOTA | IDF1 |
|---|---:|---:|---:|---:|
| PyTorch FP32 (Ultralytics) | 0.982 | 0.850 | n/a | n/a |
| TensorRT FP32 | 0.982 | 0.849 | 58.3 | 64.1 |
| TensorRT FP16 | 0.982 | 0.849 | 58.2 | 64.2 |
| TensorRT FP16, full GPU video path (row 6) | 0.982 | 0.848 | 58.8 | 65.3 |
| TensorRT INT8 | 0.975 | 0.830 | 57.0 | 63.1 |

**Multi-camera batching** (INT8, pipelined, one frame per camera per batch): 323 / 416 / 432 / 423 FPS in total for 1 / 2 / 4 / 8 cameras. Eight live cameras keep up at 25.3 / 33.4 ms p50 / p99.

![Per-stage time for each step](results/latency.png)

![Batching capacity and latency](results/batching.png)

Notes:
- **Stage times come from unpaced runs.** At 25 fps the laptop GPU idles most of each frame period and drops to low-power states (median SM clock 390 MHz vs. 1,710 MHz unpaced). Live latency includes that, which is why INT8 looks slower than FP16 live. Locked clocks would lower every live number.
- **Every metric goes through one code path** (`src/rtt/evaluate.py`). Its mAP agrees with Ultralytics' validator to 0.001 on the same frames.
- **Full table**, with every stage time and GPU memory: [`results/RESULTS.md`](results/RESULTS.md).
<!-- RESULTS:END -->

## Pipeline

```
            CPU path (baseline)                                 GPU path (all optimizations on)
 decode     FFmpeg software H.264 -> RGB24 (swscale)            NVDEC -> NV12 in GPU memory (zero-copy)
 preprocess letterbox + normalise on the CPU, upload            fused CUDA kernel: NV12->RGB, letterbox, /255, CHW
 inference  TensorRT FP32, synchronous                          TensorRT FP16/INT8, per-slot stream + context
 download   pageable cudaMemcpy                                 pinned buffer, cudaMemcpyAsync
 postproc   [B,300,6] -> boxes in frame coordinates (no NMS: YOLO26's one-to-one head)
 track      ByteTrack in C++ (Eigen Kalman filter, Hungarian assignment), one tracker per camera
 overlay    boxes + IDs drawn on the RGB frame (CPU)            CUDA kernel draws into the NV12 frame
 encode     libx264                                             NVENC, sharing the decoder's frame pool
```

Pipelined mode runs a decode thread per camera, a GPU thread and a post-processing thread, joined by bounded queues (backpressure) with several batches in flight. Each slot owns its CUDA stream, TensorRT execution context and buffers; CUDA events time each stage without stalling the GPU.

## Layout

| Path | What |
| --- | --- |
| `src/rtt/` | Python: dataset conversion, training, ONNX export, INT8 quantization, evaluation, report |
| `cpp/include/rtt`, `cpp/src` | C++/CUDA pipeline: video I/O, preprocess, TensorRT, tracking, overlay, pipeline |
| `cpp/apps` | `rtt_run`, `rtt_build_engine`, `rtt_track_replay`, `hello_trt` |
| `cpp/tests` | GoogleTest: Kalman filter vs. Ultralytics values, assignment vs. brute force, ByteTrack, GPU preprocess vs. CPU |
| `scripts/` | toolchain download, build, benchmark |
| `results/` | benchmark and accuracy numbers (JSON) and the generated table and charts |

## Reproduce (Windows)

Needs Visual Studio 2022 (C++ tools), an NVIDIA GPU and driver supporting CUDA 13, and [uv](https://docs.astral.sh/uv/). No installers or admin rights: the CUDA toolkit, TensorRT and FFmpeg are downloaded as archives into `third_party/`.

```powershell
.\scripts\setup_deps.ps1          # CUDA 13.0 redist, TensorRT 10.16, FFmpeg 8.1, Eigen, nlohmann/json -> third_party/
.\scripts\build.ps1 -Test         # Ninja + MSVC build, then the unit tests

uv sync
uv run rtt-data download          # SportsMOT train + val (~13 GB; accept the dataset terms on Hugging Face first)
uv run rtt-data convert           # YOLO-format view built from hard links
uv run rtt-train --batch 4        # fine-tune YOLO26s at 1280
uv run rtt-export                 # ONNX (end-to-end head, dynamic batch) + parity check vs. PyTorch
uv run rtt-videos                 # val sequences -> H.264 MP4s, plus the benchmark clip
.\scripts\quantize.ps1            # INT8 Q/DQ ONNX with NVIDIA ModelOpt (own venv; 32 calibration frames)

. .\scripts\env.ps1               # third_party on PATH for this shell
foreach ($p in "fp32", "fp16") {
    out\build\windows\rtt_build_engine.exe --onnx models\yolo26s_sportsmot.onnx --out models\yolo26s_sportsmot.$p.engine --precision $p }
out\build\windows\rtt_build_engine.exe --onnx models\yolo26s_sportsmot.int8.onnx --out models\yolo26s_sportsmot.int8.engine --precision int8
out\build\windows\rtt_run.exe --engine models\yolo26s_sportsmot.fp16.engine --input data\videos\bench.mp4 `
    --decode nvdec --gpu-preprocess --pinned --pipelined --overlay gpu --encode nvenc --out-video out.mp4

.\scripts\eval_all.ps1            # mAP + HOTA for PyTorch and every engine, one evaluation path
.\scripts\bench_all.ps1           # every row of the table, 3 runs each, median kept
uv run rtt-report                 # results/RESULTS.md + charts
```

Engines are built on the GPU that runs them; they are never shipped.

## Data and licences

- Code: AGPL-3.0, because it builds on [Ultralytics](https://github.com/ultralytics/ultralytics).
- [SportsMOT](https://github.com/MCG-NJU/SportsMOT) is CC BY-NC 4.0 with no redistribution. Its frames, annotations and any weights trained on it are not in this repo. Download the dataset yourself and train locally.
