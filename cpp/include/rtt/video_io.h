#pragma once
// Video input/output on top of FFmpeg (libavformat/libavcodec).
//  - Decode on the CPU (software H.264, colour-converted to RGB24 by swscale), or
//  - Decode on NVDEC into NV12 frames that stay in GPU memory (zero-copy into the CUDA kernels).
//  - Encode RGB24 frames with libx264 on the CPU, or NV12 CUDA frames with NVENC (zero-copy).
#include <cstdint>
#include <memory>
#include <string>

struct AVFrame;
struct AVBufferRef;

namespace rtt {

enum class DecodeMode { Cpu, Nvdec };
enum class EncodeMode { None, Cpu, Nvenc };

// Colour description of YUV frames, needed to convert NV12 -> RGB the same way swscale does.
struct ColorInfo {
  bool bt709 = false;      // else BT.601
  bool full_range = false; // JPEG range [0,255] vs. video range [16,235]
};

// One decoded frame. Owns an FFmpeg frame reference; for NVDEC frames the pixels live in GPU memory
// (data[0] = Y plane, data[1] = interleaved UV plane, with pitches linesize[0..1]).
class Frame {
 public:
  Frame();
  ~Frame();
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;
  AVFrame* av() const { return av_; }
  bool on_gpu() const;
  int width() const;
  int height() const;
  ColorInfo color() const;
  int64_t index = -1;  // 0-based frame number in the stream

 private:
  AVFrame* av_;
};

class VideoDecoder {
 public:
  // path: a video file, or an image sequence pattern such as ".../img1/%06d.jpg".
  // extra_hw_frames: NVDEC surfaces the caller may hold at once (pipeline depth).
  VideoDecoder(const std::string& path, DecodeMode mode, int extra_hw_frames = 4);
  ~VideoDecoder();
  VideoDecoder(const VideoDecoder&) = delete;
  VideoDecoder& operator=(const VideoDecoder&) = delete;

  // Decode the next frame into `out` (CPU: YUV in host memory, NVDEC: NV12 in device memory).
  // Returns false at end of stream.
  bool read(Frame& out);
  int width() const;
  int height() const;
  double fps() const;
  DecodeMode mode() const { return mode_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  DecodeMode mode_;
};

// Converts a decoded frame (CPU YUV, or NVDEC NV12 downloaded to the host) to packed RGB24.
// Downloading an NVDEC frame is what the GPU-resident path avoids; it exists so every mix of
// CPU and GPU stages can be measured.
class RgbConverter {
 public:
  RgbConverter();
  ~RgbConverter();
  void convert(const Frame& src, uint8_t* rgb);  // rgb: width * height * 3 bytes

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class VideoEncoder {
 public:
  // fps: output frame rate. For NVENC the encoder is opened on the first frame, because it shares
  // the decoder's CUDA frame pool (hw_frames_ctx) and so needs a decoded frame to exist first.
  VideoEncoder(const std::string& path, EncodeMode mode, int width, int height, double fps);
  ~VideoEncoder();
  VideoEncoder(const VideoEncoder&) = delete;
  VideoEncoder& operator=(const VideoEncoder&) = delete;
  void write_rgb(const uint8_t* rgb);  // EncodeMode::Cpu
  void write_gpu(const Frame& frame);  // EncodeMode::Nvenc, an NVDEC frame
  void finish();                       // flush and close the file

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rtt
