#include "rtt/pipeline.h"

extern "C" {
#include <libavutil/frame.h>
}
#include <NvInfer.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <thread>

#include "rtt/bounded_queue.h"
#include "rtt/byte_tracker.h"
#include "rtt/cuda_utils.h"
#include "rtt/overlay.h"
#include "rtt/preprocess.h"
#include "rtt/trt_engine.h"

namespace rtt {
namespace {

// NVTX ranges show up as named spans on the Nsight Systems timeline.
struct NvtxRange {
  explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
};

constexpr int kMaxOverlayItems = 512;

// A decoded frame travelling down the pipeline, plus the host RGB copy that CPU stages need.
struct FrameItem {
  Frame frame;
  HostBuffer rgb;
  bool rgb_valid = false;
  int camera = 0;
  Clock::time_point t_start;  // when its decode started
  double decode_ms = 0;
};

// Per-camera state: input, output, tracker. Trackers are per camera: IDs live in one video.
struct Camera {
  std::unique_ptr<VideoDecoder> dec;
  std::unique_ptr<VideoEncoder> enc;
  ByteTracker tracker;
  Letterbox lb;
  Clock::time_point t0;  // --realtime: when frame 0 "arrived"
  int64_t delivered = 0;  // --realtime: frames released so far
  FILE* mot = nullptr;
  FILE* dets = nullptr;
  ~Camera() {
    if (mot) std::fclose(mot);
    if (dets) std::fclose(dets);
  }
};

// One batch in flight: its own execution context, stream, buffers and timing events.
struct Slot {
  std::unique_ptr<TrtContext> ctx;
  CudaStream stream;
  HostBuffer tensor_host;  // CPU preprocessing output
  DeviceBuffer rgb_dev;    // RGB frames uploaded for GPU preprocessing (CPU decode)
  HostBuffer out_host;     // detector output copied back
  HostBuffer items_host;   // overlay boxes
  DeviceBuffer items_dev;
  CudaEvent ev_start, ev_pre, ev_inf, ev_d2h;
  std::vector<FrameItem*> frames;
  double cpu_pre_ms = 0;
};

std::string with_camera_suffix(const std::string& path, int cam, int cameras) {
  if (path.empty() || cameras == 1) return path;
  const auto dot = path.find_last_of('.');
  const std::string tag = "_cam" + std::to_string(cam);
  return dot == std::string::npos ? path + tag : path.substr(0, dot) + tag + path.substr(dot);
}

void copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s, bool pinned) {
  if (pinned)
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, s));  // DMA straight from page-locked memory
  else {  // pageable: staged through a driver buffer; blocking, but ordered on the slot's (non-blocking) stream
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
}

double used_gpu_mb() {
  size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return double(total - free) / (1 << 20);
}

void validate(const PipelineConfig& c) {
  const bool nvdec = c.decode == DecodeMode::Nvdec;
  if (c.overlay == OverlayMode::Gpu && !nvdec) throw std::invalid_argument("--overlay gpu needs --decode nvdec");
  if (c.encode == EncodeMode::Nvenc && !nvdec) throw std::invalid_argument("--encode nvenc needs --decode nvdec");
  if (c.encode == EncodeMode::Nvenc && c.overlay == OverlayMode::Cpu)
    throw std::invalid_argument("--encode nvenc encodes the GPU frame: use --overlay gpu or none");
  if (c.encode == EncodeMode::Cpu && c.overlay == OverlayMode::Gpu)
    throw std::invalid_argument("--overlay gpu draws on the GPU frame: use --encode nvenc or none");
  if (!c.pipelined && c.cameras != 1) throw std::invalid_argument("multiple cameras need --pipelined");
  if (c.pipelined && c.frame_stride != 1) throw std::invalid_argument("--frame-stride is for sequential runs");
  if (c.inputs.empty()) throw std::invalid_argument("no input");
}

class Runner {
 public:
  explicit Runner(const PipelineConfig& cfg) : cfg_(cfg) {
    validate(cfg_);
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(nullptr));  // create the CUDA context before measuring memory
    mem_before_ = used_gpu_mb();
    engine_ = std::make_unique<TrtEngine>(cfg_.engine);
    if (cfg_.cameras > engine_->max_batch())
      throw std::invalid_argument("engine max batch " + std::to_string(engine_->max_batch()) + " < cameras");

    const int extra = cfg_.pipelined ? cfg_.slots + 4 : 2;
    for (int c = 0; c < cfg_.cameras; ++c) {
      auto cam = std::make_unique<Camera>();
      const std::string& in = cfg_.inputs[std::min<size_t>(c, cfg_.inputs.size() - 1)];
      cam->dec = std::make_unique<VideoDecoder>(in, cfg_.decode, extra);
      w_ = cam->dec->width();
      h_ = cam->dec->height();
      cam->lb = Letterbox::compute(w_, h_, engine_->input_w(), engine_->input_h());
      if (cfg_.encode != EncodeMode::None) {
        std::string out = cfg_.out_video.empty() ? std::string("rtt_out.mp4") : cfg_.out_video;
        cam->enc = std::make_unique<VideoEncoder>(with_camera_suffix(out, c, cfg_.cameras), cfg_.encode, w_, h_,
                                                  cam->dec->fps());
      }
      if (!cfg_.out_mot.empty()) cam->mot = std::fopen(with_camera_suffix(cfg_.out_mot, c, cfg_.cameras).c_str(), "w");
      if (!cfg_.out_dets.empty())
        cam->dets = std::fopen(with_camera_suffix(cfg_.out_dets, c, cfg_.cameras).c_str(), "w");
      cams_.push_back(std::move(cam));
    }

    const int nslots = cfg_.pipelined ? cfg_.slots : 1;
    const size_t chw = size_t(3) * engine_->input_h() * engine_->input_w();
    const size_t rgb_bytes = size_t(w_) * h_ * 3;
    for (int i = 0; i < nslots; ++i) {
      auto s = std::make_unique<Slot>();
      s->ctx = std::make_unique<TrtContext>(*engine_);
      if (!cfg_.gpu_preprocess) s->tensor_host.resize(chw * cfg_.cameras * sizeof(float), cfg_.pinned);
      if (cfg_.gpu_preprocess && cfg_.decode == DecodeMode::Cpu) s->rgb_dev.resize(rgb_bytes * cfg_.cameras);
      s->out_host.resize(size_t(cfg_.cameras) * engine_->max_dets() * 6 * sizeof(float), cfg_.pinned);
      if (cfg_.overlay == OverlayMode::Gpu) {
        s->items_host.resize(kMaxOverlayItems * sizeof(OverlayItem), true);
        s->items_dev.resize(kMaxOverlayItems * sizeof(OverlayItem));
      }
      free_slots_.push_back(std::move(s));
    }
    // Frame pool: decoded frames waiting + frames inside in-flight slots.
    const int per_cam = cfg_.pipelined ? cfg_.slots + 2 : 1;
    const bool need_rgb = cfg_.decode == DecodeMode::Cpu || !cfg_.gpu_preprocess || cfg_.overlay == OverlayMode::Cpu ||
                          cfg_.encode == EncodeMode::Cpu;
    for (int c = 0; c < cfg_.cameras; ++c)
      for (int i = 0; i < per_cam; ++i) {
        auto f = std::make_unique<FrameItem>();
        f->camera = c;
        if (need_rgb) f->rgb.resize(rgb_bytes, cfg_.pinned);
        pool_.push_back(std::move(f));
      }
  }

  PipelineResult run() { return cfg_.pipelined ? run_pipelined() : run_sequential(); }

 private:
  // ---- stage implementations, shared by both modes

  bool decode(FrameItem& f, RgbConverter& conv) {
    NvtxRange r("decode");
    Camera& cam = *cams_[f.camera];
    if (cfg_.realtime) {
      // Behave like a live source: frame k becomes available at t0 + k / fps, never earlier. Latency is
      // measured from that arrival time, so a pipeline that falls behind shows its growing backlog.
      const auto now = Clock::now();
      if (cam.delivered == 0) cam.t0 = now;
      const auto arrival = cam.t0 + std::chrono::duration_cast<Clock::duration>(
                                        std::chrono::duration<double>(cam.delivered / cam.dec->fps()));
      ++cam.delivered;
      if (arrival > now) std::this_thread::sleep_until(arrival);
      f.t_start = arrival;
    } else {
      f.t_start = Clock::now();
    }
    const auto t_read = Clock::now();  // decode cost excludes the wait for the frame to arrive
    f.rgb_valid = false;
    if (!cam.dec->read(f.frame)) return false;
    if (cfg_.decode == DecodeMode::Cpu) {  // the CPU pipeline works on RGB: conversion is part of decoding
      conv.convert(f.frame, f.rgb.get<uint8_t>());
      f.rgb_valid = true;
    }
    f.decode_ms = ms_between(t_read, Clock::now());
    return true;
  }

  void ensure_rgb(FrameItem& f, RgbConverter& conv) {
    if (f.rgb_valid) return;
    conv.convert(f.frame, f.rgb.get<uint8_t>());  // downloads the NVDEC frame first
    f.rgb_valid = true;
  }

  // Writes frame f into batch position b of the slot's input tensor (enqueued on the slot stream).
  void preprocess(Slot& s, int b, FrameItem& f, RgbConverter& conv) {
    NvtxRange r("preprocess");
    const Letterbox& lb = cams_[f.camera]->lb;
    const size_t chw = size_t(3) * lb.in_h * lb.in_w;
    float* dst = s.ctx->input() + b * chw;
    if (!cfg_.gpu_preprocess) {
      const auto t0 = Clock::now();
      ensure_rgb(f, conv);
      float* host = s.tensor_host.get<float>() + b * chw;
      preprocess_cpu(f.rgb.get<uint8_t>(), lb, host);
      s.cpu_pre_ms += ms_between(t0, Clock::now());
      copy(dst, host, chw * sizeof(float), cudaMemcpyHostToDevice, s.stream.get(), cfg_.pinned);
    } else if (f.frame.on_gpu()) {
      const AVFrame* av = f.frame.av();
      preprocess_nv12_gpu(av->data[0], av->linesize[0], av->data[1], av->linesize[1], f.frame.color(), lb, dst,
                          s.stream.get());
    } else {
      const size_t bytes = size_t(lb.src_w) * lb.src_h * 3;
      uint8_t* rgb_dev = s.rgb_dev.get<uint8_t>() + b * bytes;
      copy(rgb_dev, f.rgb.get(), bytes, cudaMemcpyHostToDevice, s.stream.get(), cfg_.pinned);
      preprocess_rgb_gpu(rgb_dev, lb.src_w * 3, lb, dst, s.stream.get());
    }
  }

  void infer(Slot& s, int batch) {
    NvtxRange r("inference");
    s.ctx->infer(batch, s.stream.get());
  }

  void download(Slot& s, int batch) {
    const size_t bytes = size_t(batch) * engine_->max_dets() * 6 * sizeof(float);
    copy(s.out_host.get(), s.ctx->output(), bytes, cudaMemcpyDeviceToHost, s.stream.get(), cfg_.pinned);
  }

  // Detections -> tracker -> overlay -> encode for frame b of a finished slot. Records stage times.
  void finish_frame(Slot& s, int b, FrameItem& f, RgbConverter& conv, StageStats& st, bool record) {
    Camera& cam = *cams_[f.camera];
    const int frame_no = int(f.frame.index) + 1;  // MOT frames are 1-based

    auto t0 = Clock::now();
    Detections dets;
    {
      NvtxRange r("postprocess");
      dets = decode_detections(s.out_host.get<float>() + size_t(b) * engine_->max_dets() * 6, engine_->max_dets(),
                               cam.lb, cfg_.det_conf);
    }
    if (cam.dets && f.frame.index % cfg_.dets_stride == 0)
      for (const auto& d : dets)
        std::fprintf(cam.dets, "%d,-1,%.2f,%.2f,%.2f,%.2f,%.5f,-1,-1,-1\n", frame_no, d.box.x1, d.box.y1,
                     d.box.width(), d.box.height(), d.score);
    auto t1 = Clock::now();

    Tracks tracks;
    {
      NvtxRange r("track");
      tracks = cam.tracker.update(dets);
    }
    auto t2 = Clock::now();
    if (cam.mot)
      for (const auto& t : tracks)
        std::fprintf(cam.mot, "%d,%d,%.2f,%.2f,%.2f,%.2f,%.5f,-1,-1,-1\n", frame_no, t.track_id, t.box.x1, t.box.y1,
                     t.box.width(), t.box.height(), t.score);

    {
      NvtxRange r("overlay");
      if (cfg_.overlay != OverlayMode::None) {
        auto items = make_overlay_items(tracks, w_, h_, f.frame.color());
        if (cfg_.overlay == OverlayMode::Cpu) {
          ensure_rgb(f, conv);
          draw_overlay_cpu(f.rgb.get<uint8_t>(), w_, h_, items);
        } else {
          const int n = std::min<int>(int(items.size()), kMaxOverlayItems);
          std::memcpy(s.items_host.get(), items.data(), n * sizeof(OverlayItem));
          CUDA_CHECK(cudaMemcpyAsync(s.items_dev.get(), s.items_host.get(), n * sizeof(OverlayItem),
                                     cudaMemcpyHostToDevice, s.stream.get()));
          AVFrame* av = f.frame.av();
          draw_overlay_nv12_gpu(av->data[0], av->linesize[0], av->data[1], av->linesize[1], w_, h_,
                                s.items_dev.get<OverlayItem>(), n, s.stream.get());
          s.stream.sync();  // NVENC reads the frame outside our stream: finish drawing first
        }
      }
    }
    auto t3 = Clock::now();

    {
      NvtxRange r("encode");
      if (cfg_.encode == EncodeMode::Cpu) {
        ensure_rgb(f, conv);
        cam.enc->write_rgb(f.rgb.get<uint8_t>());
      } else if (cfg_.encode == EncodeMode::Nvenc) {
        cam.enc->write_gpu(f.frame);
      }
    }
    auto t4 = Clock::now();

    if (record) {
      st.add("postprocess", ms_between(t0, t1));
      st.add("track", ms_between(t1, t2));
      st.add("overlay", ms_between(t2, t3));
      st.add("encode", ms_between(t3, t4));
      e2e_.push_back(ms_between(f.t_start, t4));
    }
  }

  PipelineResult collect(StageStats st, Clock::time_point t_begin, Clock::time_point t_end, int counted) {
    PipelineResult res;
    for (auto& c : cams_)
      if (c->enc) c->enc->finish();
    res.frames = counted;
    res.wall_ms = ms_between(t_begin, t_end);
    res.fps = counted > 0 ? counted / (res.wall_ms / 1000.0) : 0;
    res.stages = std::move(st);
    res.e2e = std::move(e2e_);
    res.gpu_mem_mb = peak_mem_ - mem_before_;
    return res;
  }

  // ---- sequential: one frame at a time, synchronising after every stage (the baseline)

  PipelineResult run_sequential() {
    Slot& s = *free_slots_.front();
    FrameItem& f = *pool_.front();
    RgbConverter conv;
    StageStats st;
    int n = 0, counted = 0;
    Clock::time_point t_begin = Clock::now();
    while ((cfg_.max_frames < 0 || n < cfg_.max_frames) && decode(f, conv)) {
      if (cfg_.frame_stride > 1 && f.frame.index % cfg_.frame_stride != 0) continue;
      const bool record = n >= cfg_.warmup;
      if (n == cfg_.warmup) t_begin = f.t_start;
      auto t0 = Clock::now();
      s.cpu_pre_ms = 0;
      preprocess(s, 0, f, conv);
      s.stream.sync();
      auto t1 = Clock::now();
      infer(s, 1);
      s.stream.sync();
      auto t2 = Clock::now();
      download(s, 1);
      s.stream.sync();
      auto t3 = Clock::now();
      if (record) {
        st.add("decode", f.decode_ms);
        st.add("preprocess", ms_between(t0, t1));
        st.add("inference", ms_between(t1, t2));
        st.add("download", ms_between(t2, t3));
      }
      finish_frame(s, 0, f, conv, st, record);
      if (record) ++counted;
      if (n == cfg_.warmup + 10) peak_mem_ = used_gpu_mb();
      ++n;
    }
    if (peak_mem_ == 0) peak_mem_ = used_gpu_mb();
    return collect(std::move(st), t_begin, Clock::now(), counted);
  }

  // ---- pipelined: decode threads -> GPU thread -> post thread, `slots` batches in flight

  PipelineResult run_pipelined() {
    const int C = cfg_.cameras;
    std::vector<std::unique_ptr<BoundedQueue<FrameItem*>>> free_frames, decoded;
    for (int c = 0; c < C; ++c) {
      free_frames.push_back(std::make_unique<BoundedQueue<FrameItem*>>(pool_.size()));
      decoded.push_back(std::make_unique<BoundedQueue<FrameItem*>>(cfg_.slots));
    }
    for (auto& f : pool_) free_frames[f->camera]->push(f.get());
    BoundedQueue<Slot*> free_slots(free_slots_.size()), ready(free_slots_.size());
    for (auto& s : free_slots_) free_slots.push(s.get());

    std::atomic<bool> stop{false};
    std::exception_ptr error;
    std::mutex error_m;
    auto fail = [&](std::exception_ptr e) {
      std::lock_guard lk(error_m);
      if (!error) error = e;
      stop = true;
      for (auto& q : free_frames) q->close();
      for (auto& q : decoded) q->close();
      free_slots.close();
      ready.close();
    };

    // Decode: one thread per camera, blocked by the frame pool when downstream is busy (backpressure).
    std::vector<std::thread> decoders;
    for (int c = 0; c < C; ++c)
      decoders.emplace_back([&, c] {
        try {
          RgbConverter conv;
          int n = 0;
          while (!stop && (cfg_.max_frames < 0 || n < cfg_.max_frames)) {
            auto f = free_frames[c]->pop();
            if (!f) break;
            if (!decode(**f, conv)) break;
            decoded[c]->push(*f);
            ++n;
          }
          decoded[c]->close();
        } catch (...) {
          fail(std::current_exception());
        }
      });

    // GPU stage: build a batch (one frame per camera), preprocess + infer + copy back, all async on the
    // slot's stream. The thread never waits for the GPU; the post thread does.
    StageStats gpu_stats;  // only touched by the post thread
    std::thread gpu([&] {
      try {
        RgbConverter conv;
        while (!stop) {
          auto slot = free_slots.pop();
          if (!slot) break;
          Slot& s = **slot;
          s.frames.clear();
          s.cpu_pre_ms = 0;
          for (int c = 0; c < C; ++c) {
            auto f = decoded[c]->pop();
            if (!f) break;
            s.frames.push_back(*f);
          }
          if (int(s.frames.size()) < C) {  // a camera ended: stop in lockstep
            for (auto* f : s.frames) free_frames[f->camera]->push(f);
            break;
          }
          s.ev_start.record(s.stream.get());
          for (int b = 0; b < C; ++b) preprocess(s, b, *s.frames[b], conv);
          s.ev_pre.record(s.stream.get());
          infer(s, C);
          s.ev_inf.record(s.stream.get());
          download(s, C);
          s.ev_d2h.record(s.stream.get());
          ready.push(&s);
        }
        ready.close();
      } catch (...) {
        fail(std::current_exception());
      }
    });

    // Post stage: wait for each slot's GPU work in order, then track, draw, encode, recycle.
    StageStats st;
    RgbConverter conv;
    int done = 0, counted = 0;
    Clock::time_point t_begin = Clock::now();
    try {
      while (true) {
        auto slot = ready.pop();
        if (!slot) break;
        Slot& s = **slot;
        s.ev_d2h.sync();
        const bool record = done >= cfg_.warmup * C;
        if (done == cfg_.warmup * C) t_begin = s.frames.front()->t_start;
        if (record) {
          for (auto* f : s.frames) st.add("decode", f->decode_ms);
          // Durations on the GPU timeline, per batch. The slot's stream is idle when ev_start is recorded,
          // so start->pre also covers CPU preprocessing (the upload can't start before it's done).
          st.add("preprocess", CudaEvent::elapsed_ms(s.ev_start, s.ev_pre));
          st.add("inference", CudaEvent::elapsed_ms(s.ev_pre, s.ev_inf));
          st.add("download", CudaEvent::elapsed_ms(s.ev_inf, s.ev_d2h));
        }
        for (int b = 0; b < int(s.frames.size()); ++b) {
          finish_frame(s, b, *s.frames[b], conv, st, record);
          if (record) ++counted;
          ++done;
        }
        if (done >= (cfg_.warmup + 10) * C && peak_mem_ == 0) peak_mem_ = used_gpu_mb();
        for (auto* f : s.frames) {
          av_frame_unref(f->frame.av());  // give the NVDEC surface back to the decoder's pool
          free_frames[f->camera]->push(f);
        }
        s.frames.clear();
        free_slots.push(&s);
      }
    } catch (...) {
      fail(std::current_exception());
    }
    const auto t_end = Clock::now();
    stop = true;
    for (auto& q : free_frames) q->close();
    free_slots.close();
    for (auto& q : decoded) q->close();
    gpu.join();
    for (auto& t : decoders) t.join();
    if (error) std::rethrow_exception(error);
    if (peak_mem_ == 0) peak_mem_ = used_gpu_mb();
    return collect(std::move(st), t_begin, t_end, counted);
  }

  PipelineConfig cfg_;
  std::unique_ptr<TrtEngine> engine_;
  std::vector<std::unique_ptr<Camera>> cams_;
  std::vector<std::unique_ptr<Slot>> free_slots_;
  std::vector<std::unique_ptr<FrameItem>> pool_;
  std::vector<double> e2e_;
  int w_ = 0, h_ = 0;
  double mem_before_ = 0, peak_mem_ = 0;
};

const char* to_string(DecodeMode m) { return m == DecodeMode::Cpu ? "cpu" : "nvdec"; }
const char* to_string(EncodeMode m) {
  return m == EncodeMode::None ? "none" : m == EncodeMode::Cpu ? "cpu" : "nvenc";
}
const char* to_string(OverlayMode m) {
  return m == OverlayMode::None ? "none" : m == OverlayMode::Cpu ? "cpu" : "gpu";
}

nlohmann::json to_json(const Summary& s) {
  return {{"n", s.n}, {"mean", s.mean}, {"p50", s.p50}, {"p90", s.p90}, {"p99", s.p99}, {"max", s.max}};
}

}  // namespace

PipelineResult run_pipeline(const PipelineConfig& cfg) {
  Runner r(cfg);
  return r.run();
}

void write_result_json(const PipelineConfig& c, const PipelineResult& r, const std::string& path) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int driver = 0, runtime = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  const int trt = getInferLibVersion();

  nlohmann::json j;
  j["label"] = c.label;
  j["config"] = {{"engine", c.engine},
                 {"inputs", c.inputs},
                 {"cameras", c.cameras},
                 {"decode", to_string(c.decode)},
                 {"gpu_preprocess", c.gpu_preprocess},
                 {"pinned", c.pinned},
                 {"pipelined", c.pipelined},
                 {"slots", c.slots},
                 {"overlay", to_string(c.overlay)},
                 {"encode", to_string(c.encode)},
                 {"realtime", c.realtime},
                 {"warmup", c.warmup}};
  j["env"] = {{"gpu", prop.name},
              {"cuda_driver", std::to_string(driver / 1000) + "." + std::to_string((driver % 1000) / 10)},
              {"cuda_runtime", std::to_string(runtime / 1000) + "." + std::to_string((runtime % 1000) / 10)},
              {"tensorrt", std::to_string(trt / 10000) + "." + std::to_string((trt / 100) % 100) + "." +
                               std::to_string(trt % 100)},
#ifdef _WIN32
              {"os", "Windows (WDDM)"}
#else
              {"os", "Linux"}
#endif
  };
  j["frames"] = r.frames;
  j["wall_ms"] = r.wall_ms;
  j["fps"] = r.fps;
  j["gpu_mem_mb"] = r.gpu_mem_mb;
  j["e2e_ms"] = to_json(summarize(r.e2e));
  for (const auto& [name, v] : r.stages.samples()) j["stages_ms"][name] = to_json(summarize(v));
  std::ofstream(path) << j.dump(2) << "\n";
}

}  // namespace rtt
