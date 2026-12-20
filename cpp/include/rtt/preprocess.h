#pragma once
// Frame -> network input tensor: letterbox (resize keeping aspect ratio + pad with grey 114),
// scale to [0,1], and reorder HWC (interleaved RGB) -> CHW planes, float32.
#include <cuda_runtime.h>

#include <cstdint>

#include "rtt/types.h"
#include "rtt/video_io.h"

namespace rtt {

// Reference CPU implementation (the baseline). rgb: packed RGB24 frame; out: 3 x in_h x in_w floats.
// Bilinear resize with half-pixel centres (same convention as OpenCV INTER_LINEAR).
void preprocess_cpu(const uint8_t* rgb, const Letterbox& lb, float* out);

// Fused CUDA kernels: one thread per output pixel does sampling, colour conversion, normalisation and
// the layout change in one pass, writing straight into TensorRT's input binding. One launch, one read
// of the source, one write of the output - instead of four separate passes through memory.
void preprocess_rgb_gpu(const uint8_t* rgb, int pitch, const Letterbox& lb, float* out, cudaStream_t s);
void preprocess_nv12_gpu(const uint8_t* y, int y_pitch, const uint8_t* uv, int uv_pitch, ColorInfo color,
                         const Letterbox& lb, float* out, cudaStream_t s);

}  // namespace rtt
