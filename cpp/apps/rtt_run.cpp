// Run the tracking pipeline on a video (or image sequence) and report per-stage latency.
//
//   rtt_run --engine models/yolo26s.fp16.engine --input clip.mp4 --decode nvdec --gpu-preprocess
//           --pipelined --overlay gpu --encode nvenc --out-video out.mp4 --out-mot tracks.txt
//           --bench results/run.json --label "pipelined"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "rtt/pipeline.h"

extern "C" {
#include <libavutil/log.h>
}

#ifdef _WIN32
#include <windows.h>
#include <timeapi.h>  // timeBeginPeriod: 1 ms sleep granularity instead of 15.6 ms (for --realtime pacing)
#endif

namespace {

void usage() {
  std::puts(
      "rtt_run --engine FILE --input FILE [--input FILE ...] [options]\n"
      "  --decode cpu|nvdec        video decoding (default cpu)\n"
      "  --gpu-preprocess          fused CUDA letterbox/normalise kernel (default: CPU)\n"
      "  --pinned                  page-locked host buffers + async copies\n"
      "  --pipelined               decode / GPU / post threads, several frames in flight\n"
      "  --slots N                 batches in flight when pipelined (default 4)\n"
      "  --cameras N               process N streams together, batched (needs --pipelined)\n"
      "  --overlay none|cpu|gpu    draw boxes and IDs (default cpu)\n"
      "  --encode none|cpu|nvenc   output encoding (default cpu)\n"
      "  --out-video FILE --out-mot FILE --out-dets FILE --bench FILE --label TEXT\n"
      "  --warmup N (default 50)  --max-frames N  --det-conf X (default 0.001)\n"
      "  --frame-stride N          process every Nth frame only (sequential)\n"
      "  --dets-stride N           write detections for every Nth frame only (all frames still tracked)");
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  timeBeginPeriod(1);
#endif
  av_log_set_level(AV_LOG_WARNING);  // keep FFmpeg's per-stream info (x264 stats, ...) out of the output
  rtt::PipelineConfig c;
  std::string bench;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        return argv[++i];
      };
      if (a == "--engine") c.engine = val();
      else if (a == "--input") c.inputs.push_back(val());
      else if (a == "--decode") c.decode = val() == "nvdec" ? rtt::DecodeMode::Nvdec : rtt::DecodeMode::Cpu;
      else if (a == "--gpu-preprocess") c.gpu_preprocess = true;
      else if (a == "--pinned") c.pinned = true;
      else if (a == "--pipelined") c.pipelined = true;
      else if (a == "--realtime") c.realtime = true;
      else if (a == "--slots") c.slots = std::stoi(val());
      else if (a == "--cameras") c.cameras = std::stoi(val());
      else if (a == "--overlay") {
        const std::string v = val();
        c.overlay = v == "none" ? rtt::OverlayMode::None : v == "gpu" ? rtt::OverlayMode::Gpu : rtt::OverlayMode::Cpu;
      } else if (a == "--encode") {
        const std::string v = val();
        c.encode = v == "none" ? rtt::EncodeMode::None : v == "nvenc" ? rtt::EncodeMode::Nvenc : rtt::EncodeMode::Cpu;
      } else if (a == "--out-video") c.out_video = val();
      else if (a == "--out-mot") c.out_mot = val();
      else if (a == "--out-dets") c.out_dets = val();
      else if (a == "--bench") bench = val();
      else if (a == "--label") c.label = val();
      else if (a == "--warmup") c.warmup = std::stoi(val());
      else if (a == "--max-frames") c.max_frames = std::stoi(val());
      else if (a == "--det-conf") c.det_conf = std::stof(val());
      else if (a == "--frame-stride") c.frame_stride = std::stoi(val());
      else if (a == "--dets-stride") c.dets_stride = std::stoi(val());
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::invalid_argument("unknown option " + a);
    }
    if (c.engine.empty() || c.inputs.empty()) {
      usage();
      return 2;
    }
    const rtt::PipelineResult r = rtt::run_pipeline(c);
    std::printf("%s: %d frames, %.1f FPS, e2e p50 %.2f ms p99 %.2f ms, GPU mem %.0f MB\n",
                c.label.empty() ? "run" : c.label.c_str(), r.frames, r.fps, rtt::summarize(r.e2e).p50,
                rtt::summarize(r.e2e).p99, r.gpu_mem_mb);
    for (const auto& [name, v] : r.stages.samples()) {
      const auto s = rtt::summarize(v);
      std::printf("  %-12s mean %7.3f  p50 %7.3f  p99 %7.3f ms\n", name.c_str(), s.mean, s.p50, s.p99);
    }
    if (!bench.empty()) rtt::write_result_json(c, r, bench);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
