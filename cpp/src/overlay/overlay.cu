#include <algorithm>
#include <cmath>

#include "rtt/cuda_utils.h"
#include "rtt/overlay.h"

namespace rtt {
namespace {

constexpr int kThick = 2;  // box line thickness (px)
constexpr int kScale = 3;  // digit pixel size: 3x5 font -> 9x15 px glyphs
constexpr int kMaxDigits = 6;

// 3x5 bitmap digits, row-major from the top-left, bit 14 = top-left pixel.
__host__ __device__ inline unsigned glyph(int d) {
  constexpr unsigned g[10] = {0x7B6F, 0x2C97, 0x73E7, 0x73CF, 0x5BC9, 0x79CF, 0x79EF, 0x7249, 0x7BEF, 0x7BCF};
  return g[d];
}

__host__ __device__ inline int digits_of(int id, int* out) {
  int n = 0;
  do {
    out[n++] = id % 10;
    id /= 10;
  } while (id > 0 && n < kMaxDigits);
  for (int i = 0; i < n / 2; ++i) {  // reverse to most-significant first
    const int t = out[i];
    out[i] = out[n - 1 - i];
    out[n - 1 - i] = t;
  }
  return n;
}

// Label sits above the box, or inside it when the box touches the top of the frame.
__host__ __device__ inline void label_origin(const OverlayItem& it, int& lx, int& ly) {
  lx = it.x1;
  ly = it.y1 - 5 * kScale - 3;
  if (ly < 0) ly = it.y1 + kThick + 1;
}

// Calls f(x, y) for every pixel of the box outline and the ID label.
// One template serves both the CUDA kernel (device lambda) and the CPU reference (host lambda);
// the pragma tells nvcc that each instantiation only calls f on the side it is compiled for.
#pragma nv_exec_check_disable
template <typename F>
__host__ __device__ inline void for_each_pixel(const OverlayItem& it, int width, int height, int start, int step, F f) {
  const int w = it.x2 - it.x1 + 1, h = it.y2 - it.y1 + 1;
  const int edge = 2 * kThick * (w + h);  // top+bottom rows, then left+right columns
  int d[kMaxDigits];
  const int nd = digits_of(it.id, d);
  const int glyph_px = 15 * kScale * kScale;
  const int total = edge + nd * glyph_px;
  int lx, ly;
  label_origin(it, lx, ly);
  for (int i = start; i < total; i += step) {
    int x, y;
    if (i < 2 * kThick * w) {  // horizontal edges
      const int t = i / w;
      x = it.x1 + i % w;
      y = t < kThick ? it.y1 + t : it.y2 - (t - kThick);
    } else if (i < edge) {  // vertical edges
      const int j = i - 2 * kThick * w;
      const int t = j / h;
      y = it.y1 + j % h;
      x = t < kThick ? it.x1 + t : it.x2 - (t - kThick);
    } else {  // digits
      const int j = i - edge;
      const int k = j / glyph_px, p = j % glyph_px;
      const int gx = (p % (3 * kScale)) / kScale, gy = (p / (3 * kScale)) / kScale;
      if (!((glyph(d[k]) >> (14 - (gy * 3 + gx))) & 1u)) continue;
      x = lx + k * 4 * kScale + p % (3 * kScale);
      y = ly + p / (3 * kScale);
    }
    if (x >= 0 && y >= 0 && x < width && y < height) f(x, y);
  }
}

__global__ void nv12_overlay_kernel(uint8_t* yp, int y_pitch, uint8_t* uvp, int uv_pitch, int width, int height,
                                    const OverlayItem* items) {
  const OverlayItem it = items[blockIdx.x];
  for_each_pixel(it, width, height, threadIdx.x, blockDim.x, [&](int x, int y) {
    yp[size_t(y) * y_pitch + x] = it.y;
    // Chroma is shared by 2x2 luma pixels; neighbours write the same value, so races are benign.
    uint8_t* c = uvp + size_t(y / 2) * uv_pitch + (x / 2) * 2;
    c[0] = it.u;
    c[1] = it.v;
  });
}

}  // namespace

std::vector<OverlayItem> make_overlay_items(const Tracks& tracks, int width, int height, ColorInfo color) {
  std::vector<OverlayItem> items;
  for (const auto& t : tracks) {
    OverlayItem it{};
    it.x1 = std::clamp(int(std::lround(t.box.x1)), 0, width - 1);
    it.y1 = std::clamp(int(std::lround(t.box.y1)), 0, height - 1);
    it.x2 = std::clamp(int(std::lround(t.box.x2)), 0, width - 1);
    it.y2 = std::clamp(int(std::lround(t.box.y2)), 0, height - 1);
    if (it.x2 <= it.x1 || it.y2 <= it.y1) continue;
    it.id = t.track_id;
    // Distinct, stable colour per ID: golden-angle hue steps, full saturation.
    const float hue = std::fmod(t.track_id * 137.508f, 360.f) / 60.f;
    const float xx = 1.f - std::fabs(std::fmod(hue, 2.f) - 1.f);
    float r = 0, g = 0, b = 0;
    switch (int(hue)) {
      case 0: r = 1, g = xx; break;
      case 1: r = xx, g = 1; break;
      case 2: g = 1, b = xx; break;
      case 3: g = xx, b = 1; break;
      case 4: r = xx, b = 1; break;
      default: r = 1, b = xx; break;
    }
    it.r = uint8_t(r * 255), it.g = uint8_t(g * 255), it.b = uint8_t(b * 255);
    // RGB -> YUV with the frame's matrix and range, so the colour looks the same after encoding.
    const float kr = color.bt709 ? 0.2126f : 0.299f, kb = color.bt709 ? 0.0722f : 0.114f;
    const float Y = kr * it.r + (1 - kr - kb) * it.g + kb * it.b;
    const float U = (it.b - Y) / (2 * (1 - kb)), V = (it.r - Y) / (2 * (1 - kr));
    const float ys = color.full_range ? 1.f : 219.f / 255.f, cs = color.full_range ? 1.f : 224.f / 255.f;
    const float yo = color.full_range ? 0.f : 16.f;
    it.y = uint8_t(std::clamp(Y * ys + yo, 0.f, 255.f));
    it.u = uint8_t(std::clamp(U * cs + 128.f, 0.f, 255.f));
    it.v = uint8_t(std::clamp(V * cs + 128.f, 0.f, 255.f));
    items.push_back(it);
  }
  return items;
}

void draw_overlay_cpu(uint8_t* rgb, int width, int height, const std::vector<OverlayItem>& items) {
  for (const auto& it : items)
    for_each_pixel(it, width, height, 0, 1, [&](int x, int y) {
      uint8_t* p = rgb + (size_t(y) * width + x) * 3;
      p[0] = it.r, p[1] = it.g, p[2] = it.b;
    });
}

void draw_overlay_nv12_gpu(uint8_t* y, int y_pitch, uint8_t* uv, int uv_pitch, int width, int height,
                           const OverlayItem* items_dev, int n, cudaStream_t s) {
  if (n <= 0) return;
  nv12_overlay_kernel<<<n, 256, 0, s>>>(y, y_pitch, uv, uv_pitch, width, height, items_dev);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtt
