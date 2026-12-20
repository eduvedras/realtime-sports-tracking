# Results

Max FPS and stage times (median ms) from unpaced runs; live p50/p99 = end-to-end latency with frames released at 25 fps per camera. Keeps up live = no backlog (p99 under 100 ms). Median of 3 runs.

| # | Configuration | Max FPS | Speed-up | Live p50 (ms) | Live p99 (ms) | Keeps up live | decode | preprocess | inference | download | postprocess | track | overlay | encode | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Baseline: CPU decode, CPU pre/overlay/encode, TensorRT FP32, sequential | 23.7 | 1.0x | 4716.4 | 7960.1 | no | 7.02 | 14.91 | 14.61 | 0.05 | 0.01 | 0.06 | 0.06 | 4.71 | 814 |
| 1 | + FP16 engine | 25.1 | 1.1x | 855.0 | 1640.3 | no | 7.34 | 15.73 | 9.71 | 0.06 | 0.01 | 0.07 | 0.07 | 4.99 | 464 |
| 2 | + pinned memory, async copies | 25.5 | 1.1x | 144.0 | 1324.7 | no | 7.37 | 15.02 | 9.64 | 0.07 | 0.01 | 0.07 | 0.07 | 4.95 | 464 |
| 3 | + fused CUDA preprocessing kernel | 50.1 | 2.1x | 27.6 | 42.0 | yes | 7.19 | 0.73 | 7.21 | 0.04 | 0.01 | 0.06 | 0.06 | 4.71 | 468 |
| 4 | + NVDEC decode (frames stay on the GPU for inference) | 65.3 | 2.8x | 23.3 | 34.6 | yes | 2.03 | 0.08 | 5.65 | 0.05 | 0.01 | 0.06 | 2.34 | 4.83 | 492 |
| 5 | + GPU overlay + NVENC (zero-copy end to end) | 188.3 | 7.9x | 16.7 | 27.1 | yes | 1.18 | 0.05 | 3.57 | 0.03 | 0.00 | 0.05 | 0.06 | 0.21 | 514 |
| 6 | + pipelining: 3 threads, 4 frames in flight | 274.8 | 11.6x | 16.4 | 26.8 | yes | 1.60 | 0.07 | 6.56 | 0.06 | 0.00 | 0.06 | 0.17 | 0.50 | 1754 |
| 7 | + INT8 engine (explicit Q/DQ) | 330.9 | 14.0x | 19.1 | 31.5 | yes | 1.42 | 0.06 | 4.46 | 0.05 | 0.00 | 0.05 | 0.08 | 0.37 | 1884 |

## Multi-camera batching

| # | Configuration | Max FPS | Speed-up | Live p50 (ms) | Live p99 (ms) | Keeps up live | decode | preprocess | inference | download | postprocess | track | overlay | encode | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 cameras, batched | 323.2 | 1.0x | 19.0 | 31.5 | yes | 1.36 | 0.06 | 4.11 | 0.05 | 0.00 | 0.05 | 0.07 | 0.34 | 1884 |
| 1 | 2 cameras, batched | 416.4 | 1.3x | 20.8 | 24.9 | yes | 2.21 | 0.14 | 10.36 | 0.06 | 0.00 | 0.05 | 0.10 | 0.40 | 1957 |
| 2 | 4 cameras, batched | 432.5 | 1.3x | 23.7 | 31.0 | yes | 3.75 | 0.36 | 18.93 | 0.06 | 0.00 | 0.06 | 0.10 | 0.33 | 2105 |
| 3 | 8 cameras, batched | 422.5 | 1.3x | 25.3 | 33.4 | yes | 5.91 | 0.45 | 27.56 | 0.05 | 0.00 | 0.05 | 0.15 | 0.28 | 2402 |

## Accuracy Detection

| name | mAP50 | mAP50_95 | gt_boxes |
|---|---|---|---|
| pytorch_fp32 | 0.9822 | 0.8496 | 29715 |
| trt_fp32 | 0.982 | 0.8489 | 29715 |
| trt_fp16 | 0.982 | 0.849 | 29715 |
| fp16_video_cpu_path | 0.9817 | 0.8478 | 29715 |
| fp16_video_gpu_path | 0.9821 | 0.8484 | 29715 |
| trt_int8 | 0.9747 | 0.8297 | 29715 |

## Accuracy Tracking

| tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| trt_fp32 | 58.29 | 74.98 | 45.38 | 90.74 | 64.14 | 2181 |
| trt_fp16 | 58.19 | 74.95 | 45.24 | 90.71 | 64.16 | 2220 |
| fp16_video_cpu_path | 57.33 | 74.64 | 44.1 | 90.69 | 63.18 | 2158 |
| fp16_video_gpu_path | 58.75 | 74.84 | 46.18 | 90.82 | 65.28 | 2165 |
| trt_int8 | 56.95 | 74.11 | 43.82 | 90.07 | 63.14 | 2117 |

Measured on NVIDIA GeForce RTX 3070 Laptop GPU, Windows (WDDM), CUDA 13.0, TensorRT 10.16.1.
