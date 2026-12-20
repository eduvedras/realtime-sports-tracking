// Fused letterbox + colour conversion + normalisation + HWC->CHW, one thread per output pixel.
#include "rtt/cuda_utils.h"
#include "rtt/preprocess.h"

namespace rtt {
namespace {

struct Geometry {
  int in_w, in_h, src_w, src_h, rs_w, rs_h, pad_x, pad_y;
  float sx, sy;  // source pixels per resized pixel
};

Geometry make_geometry(const Letterbox& lb) {
  return {lb.in_w, lb.in_h, lb.src_w, lb.src_h, lb.rs_w, lb.rs_h, int(lb.pad_x), int(lb.pad_y),
          float(lb.src_w) / lb.rs_w, float(lb.src_h) / lb.rs_h};
}

// Bilinear source coordinate with half-pixel centres, clamped like OpenCV INTER_LINEAR.
__device__ __forceinline__ void source_coord(int r, float scale, int size, int& i0, int& i1, float& f) {
  float p = (r + 0.5f) * scale - 0.5f;
  i0 = __float2int_rd(p);
  f = p - i0;
  if (i0 < 0) i0 = 0, f = 0.f;
  if (i0 >= size - 1) i0 = size - 1, f = 0.f;
  i1 = min(i0 + 1, size - 1);
}

__device__ __forceinline__ float lerp2(float a, float b, float c, float d, float fx, float fy) {
  const float top = a + (b - a) * fx;
  const float bot = c + (d - c) * fx;
  return top + (bot - top) * fy;
}

__device__ __forceinline__ void write_pixel(float* out, int plane, int o, float r, float g, float b) {
  // Round to 8-bit levels first: the model was trained on uint8 images, so this keeps the GPU path
  // numerically identical in spirit to decode->uint8 RGB->float.
  out[o] = fminf(fmaxf(rintf(r), 0.f), 255.f) * (1.f / 255.f);
  out[plane + o] = fminf(fmaxf(rintf(g), 0.f), 255.f) * (1.f / 255.f);
  out[2 * plane + o] = fminf(fmaxf(rintf(b), 0.f), 255.f) * (1.f / 255.f);
}

__global__ void rgb_kernel(const uint8_t* __restrict__ rgb, int pitch, Geometry g, float* __restrict__ out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= g.in_w || y >= g.in_h) return;
  const int plane = g.in_w * g.in_h, o = y * g.in_w + x;
  const int rx = x - g.pad_x, ry = y - g.pad_y;
  if (rx < 0 || ry < 0 || rx >= g.rs_w || ry >= g.rs_h) {
    write_pixel(out, plane, o, 114.f, 114.f, 114.f);
    return;
  }
  int x0, x1, y0, y1;
  float fx, fy;
  source_coord(rx, g.sx, g.src_w, x0, x1, fx);
  source_coord(ry, g.sy, g.src_h, y0, y1, fy);
  const uint8_t* r0 = rgb + size_t(y0) * pitch;
  const uint8_t* r1 = rgb + size_t(y1) * pitch;
  float c[3];
#pragma unroll
  for (int k = 0; k < 3; ++k)
    c[k] = lerp2(r0[x0 * 3 + k], r0[x1 * 3 + k], r1[x0 * 3 + k], r1[x1 * 3 + k], fx, fy);
  write_pixel(out, plane, o, c[0], c[1], c[2]);
}

struct YuvCoeffs {
  float y_off, y_scale, c_scale;  // Y' = (Y - y_off) * y_scale; Cb/Cr = (U/V - 128) * c_scale
  float rv, gu, gv, bu;           // R = Y' + rv*Cr; G = Y' - gu*Cb - gv*Cr; B = Y' + bu*Cb
};

YuvCoeffs make_coeffs(ColorInfo c) {
  YuvCoeffs k{};
  k.y_off = c.full_range ? 0.f : 16.f;
  k.y_scale = c.full_range ? 1.f : 255.f / 219.f;
  k.c_scale = c.full_range ? 1.f : 255.f / 224.f;
  if (c.bt709) {
    k.rv = 1.5748f, k.gu = 0.187324f, k.gv = 0.468124f, k.bu = 1.8556f;
  } else {  // BT.601
    k.rv = 1.402f, k.gu = 0.344136f, k.gv = 0.714136f, k.bu = 1.772f;
  }
  return k;
}

__global__ void nv12_kernel(const uint8_t* __restrict__ yp, int y_pitch, const uint8_t* __restrict__ uvp,
                            int uv_pitch, YuvCoeffs k, Geometry g, float* __restrict__ out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= g.in_w || y >= g.in_h) return;
  const int plane = g.in_w * g.in_h, o = y * g.in_w + x;
  const int rx = x - g.pad_x, ry = y - g.pad_y;
  if (rx < 0 || ry < 0 || rx >= g.rs_w || ry >= g.rs_h) {
    write_pixel(out, plane, o, 114.f, 114.f, 114.f);
    return;
  }
  // Luma: bilinear at full resolution.
  int x0, x1, y0, y1;
  float fx, fy;
  source_coord(rx, g.sx, g.src_w, x0, x1, fx);
  source_coord(ry, g.sy, g.src_h, y0, y1, fy);
  const float Y = lerp2(yp[size_t(y0) * y_pitch + x0], yp[size_t(y0) * y_pitch + x1], yp[size_t(y1) * y_pitch + x0],
                        yp[size_t(y1) * y_pitch + x1], fx, fy);
  // Chroma: the UV plane is half resolution in both axes, so sample at half the source coordinate.
  const float sxc = (x0 + fx), syc = (y0 + fy);
  const int cw = g.src_w / 2, ch = g.src_h / 2;
  float cx = (sxc + 0.5f) * 0.5f - 0.5f, cy = (syc + 0.5f) * 0.5f - 0.5f;
  int cx0 = __float2int_rd(cx), cy0 = __float2int_rd(cy);
  float cfx = cx - cx0, cfy = cy - cy0;
  if (cx0 < 0) cx0 = 0, cfx = 0.f;
  if (cy0 < 0) cy0 = 0, cfy = 0.f;
  if (cx0 >= cw - 1) cx0 = cw - 1, cfx = 0.f;
  if (cy0 >= ch - 1) cy0 = ch - 1, cfy = 0.f;
  const int cx1 = min(cx0 + 1, cw - 1), cy1 = min(cy0 + 1, ch - 1);
  const uint8_t* u0 = uvp + size_t(cy0) * uv_pitch;
  const uint8_t* u1 = uvp + size_t(cy1) * uv_pitch;
  const float U = lerp2(u0[2 * cx0], u0[2 * cx1], u1[2 * cx0], u1[2 * cx1], cfx, cfy);
  const float V = lerp2(u0[2 * cx0 + 1], u0[2 * cx1 + 1], u1[2 * cx0 + 1], u1[2 * cx1 + 1], cfx, cfy);

  const float yy = (Y - k.y_off) * k.y_scale;
  const float cb = (U - 128.f) * k.c_scale, cr = (V - 128.f) * k.c_scale;
  write_pixel(out, plane, o, yy + k.rv * cr, yy - k.gu * cb - k.gv * cr, yy + k.bu * cb);
}

dim3 grid_for(const Letterbox& lb, dim3 block) {
  return dim3((lb.in_w + block.x - 1) / block.x, (lb.in_h + block.y - 1) / block.y);
}

}  // namespace

void preprocess_rgb_gpu(const uint8_t* rgb, int pitch, const Letterbox& lb, float* out, cudaStream_t s) {
  const dim3 block(32, 8);  // 32 consecutive x per warp -> coalesced writes to each output plane
  rgb_kernel<<<grid_for(lb, block), block, 0, s>>>(rgb, pitch, make_geometry(lb), out);
  CUDA_CHECK(cudaGetLastError());
}

void preprocess_nv12_gpu(const uint8_t* y, int y_pitch, const uint8_t* uv, int uv_pitch, ColorInfo color,
                         const Letterbox& lb, float* out, cudaStream_t s) {
  const dim3 block(32, 8);
  nv12_kernel<<<grid_for(lb, block), block, 0, s>>>(y, y_pitch, uv, uv_pitch, make_coeffs(color), make_geometry(lb),
                                                   out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtt
