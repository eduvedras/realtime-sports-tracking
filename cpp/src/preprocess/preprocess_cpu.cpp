#include <algorithm>
#include <cmath>

#include "rtt/preprocess.h"

namespace rtt {

Letterbox Letterbox::compute(int src_w, int src_h, int in_w, int in_h) {
  // Ultralytics LetterBox(auto=False, scaleup=True, center=True).
  Letterbox lb;
  lb.src_w = src_w;
  lb.src_h = src_h;
  lb.in_w = in_w;
  lb.in_h = in_h;
  lb.scale = std::min(float(in_h) / src_h, float(in_w) / src_w);
  lb.rs_w = int(std::lround(src_w * lb.scale));
  lb.rs_h = int(std::lround(src_h * lb.scale));
  const float dw = (in_w - lb.rs_w) / 2.f, dh = (in_h - lb.rs_h) / 2.f;
  lb.pad_x = std::round(dw - 0.1f);
  lb.pad_y = std::round(dh - 0.1f);
  return lb;
}

void preprocess_cpu(const uint8_t* rgb, const Letterbox& lb, float* out) {
  const int plane = lb.in_w * lb.in_h;
  const int px = int(lb.pad_x), py = int(lb.pad_y);
  const float sx = float(lb.src_w) / lb.rs_w, sy = float(lb.src_h) / lb.rs_h;
  const float pad = 114.f / 255.f;
  for (int y = 0; y < lb.in_h; ++y) {
    const int ry = y - py;
    // Source row and vertical weight (half-pixel centres, clamped at the borders like OpenCV).
    float fy = (ry + 0.5f) * sy - 0.5f;
    int y0 = int(std::floor(fy));
    fy -= y0;
    if (y0 < 0) y0 = 0, fy = 0;
    if (y0 >= lb.src_h - 1) y0 = lb.src_h - 1, fy = 0;
    const int y1 = std::min(y0 + 1, lb.src_h - 1);
    for (int x = 0; x < lb.in_w; ++x) {
      const int rx = x - px;
      const int o = y * lb.in_w + x;
      if (ry < 0 || ry >= lb.rs_h || rx < 0 || rx >= lb.rs_w) {
        out[o] = out[plane + o] = out[2 * plane + o] = pad;
        continue;
      }
      float fx = (rx + 0.5f) * sx - 0.5f;
      int x0 = int(std::floor(fx));
      fx -= x0;
      if (x0 < 0) x0 = 0, fx = 0;
      if (x0 >= lb.src_w - 1) x0 = lb.src_w - 1, fx = 0;
      const int x1 = std::min(x0 + 1, lb.src_w - 1);
      const uint8_t* p00 = rgb + (size_t(y0) * lb.src_w + x0) * 3;
      const uint8_t* p01 = rgb + (size_t(y0) * lb.src_w + x1) * 3;
      const uint8_t* p10 = rgb + (size_t(y1) * lb.src_w + x0) * 3;
      const uint8_t* p11 = rgb + (size_t(y1) * lb.src_w + x1) * 3;
      for (int c = 0; c < 3; ++c) {
        const float top = p00[c] + (p01[c] - p00[c]) * fx;
        const float bot = p10[c] + (p11[c] - p10[c]) * fx;
        out[c * plane + o] = std::nearbyint(top + (bot - top) * fy) / 255.f;
      }
    }
  }
}

}  // namespace rtt
