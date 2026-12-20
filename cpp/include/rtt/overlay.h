#pragma once
// Draw tracked boxes and their IDs on the frame: on a host RGB24 image (baseline), or in place on
// the NVDEC NV12 frame in GPU memory, so it can go straight to NVENC without leaving the GPU.
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "rtt/types.h"
#include "rtt/video_io.h"

namespace rtt {

struct OverlayItem {
  int x1, y1, x2, y2;
  int id;
  uint8_t r, g, b;     // box colour (from the track ID)
  uint8_t y, u, v;     // same colour in YUV, for NV12 frames
};

std::vector<OverlayItem> make_overlay_items(const Tracks& tracks, int width, int height, ColorInfo color);

void draw_overlay_cpu(uint8_t* rgb, int width, int height, const std::vector<OverlayItem>& items);

// items_dev: device copy of the items (n of them). One thread block per box.
void draw_overlay_nv12_gpu(uint8_t* y, int y_pitch, uint8_t* uv, int uv_pitch, int width, int height,
                           const OverlayItem* items_dev, int n, cudaStream_t s);

}  // namespace rtt
