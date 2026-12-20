#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "rtt/cuda_utils.h"
#include "rtt/preprocess.h"

using namespace rtt;

// The fused CUDA kernel must reproduce the CPU reference: same letterbox, same bilinear sampling.
// Differences are allowed only from float rounding at exact .5 boundaries (one 8-bit level).
static void compare_rgb(int src_w, int src_h) {
  const Letterbox lb = Letterbox::compute(src_w, src_h, 1280, 736);
  std::mt19937 rng(7);
  std::vector<uint8_t> rgb(size_t(src_w) * src_h * 3);
  for (auto& v : rgb) v = uint8_t(rng() & 0xFF);
  const size_t n = size_t(3) * lb.in_w * lb.in_h;
  std::vector<float> ref(n), got(n);
  preprocess_cpu(rgb.data(), lb, ref.data());

  DeviceBuffer d_rgb(rgb.size()), d_out(n * sizeof(float));
  CUDA_CHECK(cudaMemcpy(d_rgb.get(), rgb.data(), rgb.size(), cudaMemcpyHostToDevice));
  preprocess_rgb_gpu(d_rgb.get<uint8_t>(), src_w * 3, lb, d_out.get<float>(), nullptr);
  CUDA_CHECK(cudaMemcpy(got.data(), d_out.get(), n * sizeof(float), cudaMemcpyDeviceToHost));

  size_t off_by_one = 0;
  for (size_t i = 0; i < n; ++i) {
    const float d = std::abs(ref[i] - got[i]) * 255.f;
    ASSERT_LE(d, 1.01f) << "index " << i;
    if (d > 0.5f) ++off_by_one;
  }
  EXPECT_LT(double(off_by_one) / n, 0.01) << "too many pixels differ by one level";
}

TEST(Preprocess, LetterboxMatchesUltralytics) {
  const Letterbox a = Letterbox::compute(1280, 720, 1280, 736);  // SportsMOT: no resize, 8 px bars
  EXPECT_FLOAT_EQ(a.scale, 1.f);
  EXPECT_EQ(a.rs_h, 720);
  EXPECT_FLOAT_EQ(a.pad_y, 8.f);
  EXPECT_FLOAT_EQ(a.pad_x, 0.f);
  const Letterbox b = Letterbox::compute(1920, 1080, 1280, 736);
  EXPECT_EQ(b.rs_w, 1280);
  EXPECT_EQ(b.rs_h, 720);
  EXPECT_FLOAT_EQ(b.pad_y, 8.f);
}

TEST(Preprocess, GpuRgbMatchesCpuNoResize) { compare_rgb(1280, 720); }
TEST(Preprocess, GpuRgbMatchesCpuDownscale) { compare_rgb(1920, 1080); }
TEST(Preprocess, GpuRgbMatchesCpuUpscale) { compare_rgb(640, 360); }

// End-to-end check of the two decode+preprocess paths on real video: CPU (software decode -> swscale RGB ->
// CPU letterbox) vs. GPU (NVDEC NV12 -> fused kernel). They differ by design in chroma upsampling (swscale
// upsamples chroma before converting; the kernel interpolates chroma at the sample point), so this test
// bounds the difference instead of requiring equality. Needs RTT_TEST_VIDEO (an H.264 file); skipped otherwise.
#include <cstdlib>
#include <cstdio>

#include "rtt/video_io.h"
extern "C" {
#include <libavutil/frame.h>
}

TEST(Preprocess, Nv12PathCloseToCpuPath) {
  const char* path = std::getenv("RTT_TEST_VIDEO");
  if (!path) GTEST_SKIP() << "set RTT_TEST_VIDEO to an H.264 file";
  VideoDecoder cpu(path, DecodeMode::Cpu), gpu(path, DecodeMode::Nvdec);
  const Letterbox lb = Letterbox::compute(cpu.width(), cpu.height(), 1280, 736);
  const size_t n = size_t(3) * lb.in_w * lb.in_h;
  std::vector<uint8_t> rgb(size_t(cpu.width()) * cpu.height() * 3);
  std::vector<float> ref(n), got(n);
  DeviceBuffer d_out(n * sizeof(float));
  RgbConverter conv;
  Frame fc, fg;
  double sum = 0, sum_luma = 0;
  float worst = 0;
  size_t count = 0, over4 = 0;
  for (int i = 0; i < 10; ++i) {
    ASSERT_TRUE(cpu.read(fc));
    ASSERT_TRUE(gpu.read(fg));
    conv.convert(fc, rgb.data());
    preprocess_cpu(rgb.data(), lb, ref.data());
    const AVFrame* av = fg.av();
    preprocess_nv12_gpu(av->data[0], av->linesize[0], av->data[1], av->linesize[1], fg.color(), lb,
                        d_out.get<float>(), nullptr);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.get(), n * sizeof(float), cudaMemcpyDeviceToHost));
    const size_t plane = n / 3;
    for (size_t k = 0; k < n; ++k) {
      const float d = std::fabs(ref[k] - got[k]) * 255.f;
      sum += d;
      worst = std::max(worst, d);
      over4 += d > 4.f;
    }
    // Luma-weighted grey (0.299 R + 0.587 G + 0.114 B) isolates the luma path from chroma differences.
    for (size_t k = 0; k < plane; ++k) {
      const float a = 0.299f * ref[k] + 0.587f * ref[plane + k] + 0.114f * ref[2 * plane + k];
      const float b = 0.299f * got[k] + 0.587f * got[plane + k] + 0.114f * got[2 * plane + k];
      sum_luma += std::fabs(a - b) * 255.f;
    }
    count += n;
  }
  const double mean = sum / count, mean_luma = sum_luma / (count / 3);
  const double share_over4 = double(over4) / count;
  std::printf("  mean |diff| %.3f levels, luma %.3f, max %.1f, share > 4 levels %.4f\n", mean, mean_luma, worst,
              share_over4);
  EXPECT_LT(mean_luma, 0.75);
  EXPECT_LT(mean, 1.5);
  EXPECT_LT(share_over4, 0.02);
}
