#include "rtt/video_io.h"

#include <cuda_runtime.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

#include <stdexcept>
#include <string>

namespace rtt {
namespace {

std::string av_err(int err) {
  char buf[AV_ERROR_MAX_STRING_SIZE] = {};
  av_strerror(err, buf, sizeof(buf));
  return buf;
}

void check(int err, const char* what) {
  if (err < 0) throw std::runtime_error(std::string(what) + ": " + av_err(err));
}

AVPixelFormat pick_cuda_format(AVCodecContext*, const AVPixelFormat* fmts) {
  for (const AVPixelFormat* p = fmts; *p != AV_PIX_FMT_NONE; ++p)
    if (*p == AV_PIX_FMT_CUDA) return *p;
  return AV_PIX_FMT_NONE;  // NVDEC can't decode this stream
}

}  // namespace

// ---------------------------------------------------------------------------------------------- Frame

Frame::Frame() : av_(av_frame_alloc()) {
  if (!av_) throw std::bad_alloc();
}
Frame::~Frame() { av_frame_free(&av_); }
bool Frame::on_gpu() const { return av_->format == AV_PIX_FMT_CUDA; }
int Frame::width() const { return av_->width; }
int Frame::height() const { return av_->height; }
ColorInfo Frame::color() const {
  ColorInfo c;
  c.bt709 = av_->colorspace == AVCOL_SPC_BT709;
  c.full_range = av_->color_range == AVCOL_RANGE_JPEG || av_->format == AV_PIX_FMT_YUVJ420P;
  return c;
}

// --------------------------------------------------------------------------------------- VideoDecoder

struct VideoDecoder::Impl {
  AVFormatContext* fmt = nullptr;
  AVCodecContext* codec = nullptr;
  AVBufferRef* hw_device = nullptr;
  cudaStream_t cuda_stream = nullptr;  // NVDEC copies decoded surfaces on it; owned by the device context
  AVPacket* pkt = av_packet_alloc();
  int stream = -1;
  bool flushing = false, done = false;
  int64_t next_index = 0;

  ~Impl() {
    av_packet_free(&pkt);
    avcodec_free_context(&codec);
    avformat_close_input(&fmt);
    av_buffer_unref(&hw_device);
  }
};

VideoDecoder::VideoDecoder(const std::string& path, DecodeMode mode, int extra_hw_frames)
    : impl_(std::make_unique<Impl>()), mode_(mode) {
  AVDictionary* opts = nullptr;
  if (path.find('%') != std::string::npos) av_dict_set(&opts, "framerate", "25", 0);  // image sequence
  const int err = avformat_open_input(&impl_->fmt, path.c_str(), nullptr, &opts);
  av_dict_free(&opts);
  check(err, ("open " + path).c_str());
  check(avformat_find_stream_info(impl_->fmt, nullptr), "find_stream_info");

  const AVCodec* dec = nullptr;
  impl_->stream = av_find_best_stream(impl_->fmt, AVMEDIA_TYPE_VIDEO, -1, -1, &dec, 0);
  check(impl_->stream, "find video stream");

  impl_->codec = avcodec_alloc_context3(dec);
  check(avcodec_parameters_to_context(impl_->codec, impl_->fmt->streams[impl_->stream]->codecpar), "codec params");
  if (mode == DecodeMode::Nvdec) {
    // Share the CUDA runtime's primary context (the one our kernels and TensorRT use), so decoded device
    // pointers are valid in our kernels without any copy or context switch.
    // AV_CUDA_USE_PRIMARY_CONTEXT is not usable here: FFmpeg insists on CU_CTX_SCHED_BLOCKING_SYNC and fails
    // ("incompatible flags") once the runtime has created the primary context with default flags, e.g. when the
    // engine is loaded first. Instead make the runtime's primary context current (cudaFree(0) initialises it)
    // and let FFmpeg adopt the current context as is.
    if (cudaFree(nullptr) != cudaSuccess) throw std::runtime_error("CUDA runtime initialisation failed");
    check(av_hwdevice_ctx_create(&impl_->hw_device, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr,
                                 AV_CUDA_USE_CURRENT_CONTEXT),
          "create CUDA device for NVDEC");
    // Give the decoder its own non-blocking stream. Left at its default (the legacy NULL stream), every copy
    // FFmpeg makes would synchronise with all other blocking-stream work on the device, serialising decode
    // behind in-flight inference. read() synchronises this stream, so a returned frame is complete.
    // The stream belongs to the device context, which outlives the decoder when NVENC shares its frame pool.
    auto* dev = reinterpret_cast<AVHWDeviceContext*>(impl_->hw_device->data);
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
      throw std::runtime_error("cudaStreamCreate failed");
    static_cast<AVCUDADeviceContext*>(dev->hwctx)->stream = s;
    dev->user_opaque = s;
    dev->free = [](AVHWDeviceContext* d) { cudaStreamDestroy(static_cast<cudaStream_t>(d->user_opaque)); };
    impl_->cuda_stream = s;
    impl_->codec->hw_device_ctx = av_buffer_ref(impl_->hw_device);
    impl_->codec->get_format = pick_cuda_format;
    impl_->codec->extra_hw_frames = extra_hw_frames;  // surfaces we may hold while they flow down the pipeline
  }
  check(avcodec_open2(impl_->codec, dec, nullptr), "open decoder");
}

VideoDecoder::~VideoDecoder() = default;

bool VideoDecoder::read(Frame& out) {
  Impl& d = *impl_;
  av_frame_unref(out.av());
  while (!d.done) {
    const int r = avcodec_receive_frame(d.codec, out.av());
    if (r == 0) {
      // NVDEC: FFmpeg copied the surface into the frame pool asynchronously on our stream; finish it here, on
      // the decode thread, so consumers on other streams need no extra synchronisation.
      if (d.cuda_stream && cudaStreamSynchronize(d.cuda_stream) != cudaSuccess)
        throw std::runtime_error("NVDEC stream synchronisation failed");
      out.index = d.next_index++;
      return true;
    }
    if (r == AVERROR_EOF) {
      d.done = true;
      break;
    }
    if (r != AVERROR(EAGAIN)) check(r, "receive_frame");
    if (d.flushing) continue;  // EAGAIN while flushing shouldn't happen; loop until EOF
    // Feed the next packet of our stream (or the flush packet at end of file).
    while (true) {
      const int rr = av_read_frame(d.fmt, d.pkt);
      if (rr == AVERROR_EOF) {
        check(avcodec_send_packet(d.codec, nullptr), "send flush packet");
        d.flushing = true;
        break;
      }
      check(rr, "read_frame");
      if (d.pkt->stream_index != d.stream) {
        av_packet_unref(d.pkt);
        continue;
      }
      const int sr = avcodec_send_packet(d.codec, d.pkt);
      av_packet_unref(d.pkt);
      check(sr, "send_packet");
      break;
    }
  }
  return false;
}

int VideoDecoder::width() const { return impl_->codec->width; }
int VideoDecoder::height() const { return impl_->codec->height; }
double VideoDecoder::fps() const {
  const AVStream* s = impl_->fmt->streams[impl_->stream];
  AVRational r = s->avg_frame_rate.num ? s->avg_frame_rate : s->r_frame_rate;
  return r.num ? av_q2d(r) : 25.0;
}

// --------------------------------------------------------------------------------------- RgbConverter

struct RgbConverter::Impl {
  SwsContext* sws = nullptr;
  int w = 0, h = 0, fmt = -1;  // what sws was built for
  ColorInfo color;
  AVFrame* host = av_frame_alloc();  // NV12 download target for GPU frames
  ~Impl() {
    sws_freeContext(sws);
    av_frame_free(&host);
  }
};

RgbConverter::RgbConverter() : impl_(std::make_unique<Impl>()) {}
RgbConverter::~RgbConverter() = default;

void RgbConverter::convert(const Frame& src, uint8_t* rgb) {
  const AVFrame* f = src.av();
  if (src.on_gpu()) {
    av_frame_unref(impl_->host);
    check(av_hwframe_transfer_data(impl_->host, f, 0), "download NVDEC frame");
    f = impl_->host;
  }
  const ColorInfo c = src.color();
  // The JPEG-range "J" formats are deprecated aliases: swscale swaps them for the plain format internally, which
  // defeats sws_getCachedContext (it rebuilt the context on every frame). Use the plain format and set the range
  // explicitly below; rebuild only when the input changes.
  AVPixelFormat fmt = static_cast<AVPixelFormat>(f->format);
  if (fmt == AV_PIX_FMT_YUVJ420P) fmt = AV_PIX_FMT_YUV420P;
  else if (fmt == AV_PIX_FMT_YUVJ422P) fmt = AV_PIX_FMT_YUV422P;
  else if (fmt == AV_PIX_FMT_YUVJ444P) fmt = AV_PIX_FMT_YUV444P;
  Impl& m = *impl_;
  if (!m.sws || m.w != f->width || m.h != f->height || m.fmt != fmt || m.color.bt709 != c.bt709 ||
      m.color.full_range != c.full_range) {
    sws_freeContext(m.sws);
    m.sws = sws_getContext(f->width, f->height, fmt, f->width, f->height, AV_PIX_FMT_RGB24,
                           SWS_BILINEAR | SWS_ACCURATE_RND, nullptr, nullptr, nullptr);
    if (!m.sws) throw std::runtime_error("sws_getContext failed");
    // Make the YUV->RGB matrix and range explicit, so the CUDA kernel can reproduce them exactly.
    const int* coeffs = sws_getCoefficients(c.bt709 ? SWS_CS_ITU709 : SWS_CS_ITU601);
    sws_setColorspaceDetails(m.sws, coeffs, c.full_range ? 1 : 0, sws_getCoefficients(SWS_CS_DEFAULT), 1, 0,
                             1 << 16, 1 << 16);
    m.w = f->width, m.h = f->height, m.fmt = fmt, m.color = c;
  }
  uint8_t* dst[4] = {rgb, nullptr, nullptr, nullptr};
  int dst_stride[4] = {f->width * 3, 0, 0, 0};
  sws_scale(impl_->sws, f->data, f->linesize, 0, f->height, dst, dst_stride);
}

// --------------------------------------------------------------------------------------- VideoEncoder

struct VideoEncoder::Impl {
  EncodeMode mode;
  std::string path;
  int width, height;
  AVRational rate;
  AVFormatContext* oc = nullptr;
  AVCodecContext* enc = nullptr;
  AVStream* st = nullptr;
  AVFrame* yuv = nullptr;  // CPU path staging frame
  SwsContext* sws = nullptr;
  AVPacket* pkt = av_packet_alloc();
  int64_t pts = 0;
  bool open = false, finished = false;

  ~Impl() {
    sws_freeContext(sws);
    av_frame_free(&yuv);
    av_packet_free(&pkt);
    avcodec_free_context(&enc);
    if (oc) {
      if (!(oc->oformat->flags & AVFMT_NOFILE)) avio_closep(&oc->pb);
      avformat_free_context(oc);
    }
  }

  void open_encoder(AVBufferRef* hw_frames) {
    check(avformat_alloc_output_context2(&oc, nullptr, nullptr, path.c_str()), "output context");
    const char* name = mode == EncodeMode::Nvenc ? "h264_nvenc" : "libx264";
    const AVCodec* codec = avcodec_find_encoder_by_name(name);
    if (!codec) throw std::runtime_error(std::string("encoder not available: ") + name);
    enc = avcodec_alloc_context3(codec);
    enc->width = width;
    enc->height = height;
    enc->framerate = rate;
    enc->time_base = av_inv_q(rate);
    enc->gop_size = 50;
    enc->max_b_frames = 0;  // no reordering delay: a live overlay feed wants each frame out at once
    if (mode == EncodeMode::Nvenc) {
      enc->pix_fmt = AV_PIX_FMT_CUDA;
      enc->sw_pix_fmt = AV_PIX_FMT_NV12;
      enc->hw_frames_ctx = av_buffer_ref(hw_frames);  // share NVDEC's frame pool: no copies
      av_opt_set(enc->priv_data, "preset", "p4", 0);
      av_opt_set(enc->priv_data, "tune", "ll", 0);
    } else {
      enc->pix_fmt = AV_PIX_FMT_YUV420P;
      av_opt_set(enc->priv_data, "preset", "veryfast", 0);
      av_opt_set(enc->priv_data, "tune", "zerolatency", 0);
    }
    if (oc->oformat->flags & AVFMT_GLOBALHEADER) enc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    check(avcodec_open2(enc, codec, nullptr), "open encoder");
    st = avformat_new_stream(oc, nullptr);
    st->time_base = enc->time_base;
    check(avcodec_parameters_from_context(st->codecpar, enc), "encoder params");
    if (!(oc->oformat->flags & AVFMT_NOFILE)) check(avio_open(&oc->pb, path.c_str(), AVIO_FLAG_WRITE), "open output");
    check(avformat_write_header(oc, nullptr), "write header");
    open = true;
  }

  void drain() {
    while (true) {
      const int r = avcodec_receive_packet(enc, pkt);
      if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return;
      check(r, "receive_packet");
      av_packet_rescale_ts(pkt, enc->time_base, st->time_base);
      pkt->stream_index = st->index;
      check(av_interleaved_write_frame(oc, pkt), "write packet");
    }
  }
};

VideoEncoder::VideoEncoder(const std::string& path, EncodeMode mode, int width, int height, double fps)
    : impl_(std::make_unique<Impl>()) {
  impl_->mode = mode;
  impl_->path = path;
  impl_->width = width;
  impl_->height = height;
  impl_->rate = av_d2q(fps, 100000);
  if (mode == EncodeMode::Cpu) impl_->open_encoder(nullptr);
}

VideoEncoder::~VideoEncoder() {
  try {
    finish();
  } catch (...) {
  }
}

void VideoEncoder::write_rgb(const uint8_t* rgb) {
  Impl& e = *impl_;
  if (!e.yuv) {
    e.yuv = av_frame_alloc();
    e.yuv->format = AV_PIX_FMT_YUV420P;
    e.yuv->width = e.width;
    e.yuv->height = e.height;
    check(av_frame_get_buffer(e.yuv, 0), "frame buffer");
    e.sws = sws_getContext(e.width, e.height, AV_PIX_FMT_RGB24, e.width, e.height, AV_PIX_FMT_YUV420P, SWS_BILINEAR,
                           nullptr, nullptr, nullptr);
  }
  check(av_frame_make_writable(e.yuv), "frame writable");
  const uint8_t* src[4] = {rgb, nullptr, nullptr, nullptr};
  const int stride[4] = {e.width * 3, 0, 0, 0};
  sws_scale(e.sws, src, stride, 0, e.height, e.yuv->data, e.yuv->linesize);
  e.yuv->pts = e.pts++;
  check(avcodec_send_frame(e.enc, e.yuv), "send_frame");
  e.drain();
}

void VideoEncoder::write_gpu(const Frame& frame) {
  Impl& e = *impl_;
  if (!e.open) e.open_encoder(frame.av()->hw_frames_ctx);
  AVFrame* ref = av_frame_clone(frame.av());  // the encoder keeps its own reference until done
  ref->pts = e.pts++;
  ref->pict_type = AV_PICTURE_TYPE_NONE;
  const int r = avcodec_send_frame(e.enc, ref);
  av_frame_free(&ref);
  check(r, "send_frame (NVENC)");
  e.drain();
}

void VideoEncoder::finish() {
  Impl& e = *impl_;
  if (!e.open || e.finished) return;
  e.finished = true;
  check(avcodec_send_frame(e.enc, nullptr), "flush encoder");
  e.drain();
  check(av_write_trailer(e.oc), "write trailer");
}

}  // namespace rtt
