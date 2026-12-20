#pragma once
// The end-to-end pipeline: decode -> preprocess -> inference -> postprocess -> track -> overlay -> encode.
// Every optimisation is a switch in PipelineConfig, so each row of the results table is one config.
#include <string>
#include <vector>

#include "rtt/bench.h"
#include "rtt/video_io.h"

namespace rtt {

enum class OverlayMode { None, Cpu, Gpu };

struct PipelineConfig {
  std::string engine;
  std::vector<std::string> inputs;  // one per camera; a single input is replicated across cameras
  int cameras = 1;

  DecodeMode decode = DecodeMode::Cpu;
  bool gpu_preprocess = false;
  bool pinned = false;     // page-locked host buffers + cudaMemcpyAsync
  bool pipelined = false;  // stage threads + several frames in flight on separate CUDA streams
  int slots = 4;           // frames (batches) in flight when pipelined
  OverlayMode overlay = OverlayMode::Cpu;
  EncodeMode encode = EncodeMode::Cpu;

  float det_conf = 0.001f;  // keep low-score boxes: mAP needs them, ByteTrack uses those > 0.1
  int warmup = 50;          // frames excluded from statistics (engine/JIT/allocator warm-up)
  int max_frames = -1;      // per camera; -1 = whole input
  int frame_stride = 1;     // process every Nth frame only (detection-accuracy runs; sequential mode)
  bool realtime = false;    // release frames at the source frame rate, like a live camera (latency runs)

  std::string out_video;    // "" = no file (encode still runs if encode != None, to a temp path)
  std::string out_mot;      // tracks, MOTChallenge format (per camera: _camK suffix when cameras > 1)
  std::string out_dets;     // raw detections, MOT det format
  int dets_stride = 1;      // write detections for every Nth frame only (mAP is scored on every 10th)
  std::string label;        // name of the results-table row
};

struct PipelineResult {
  int frames = 0;           // total across cameras, after warm-up
  double wall_ms = 0;
  double fps = 0;           // frames per second across all cameras
  StageStats stages;        // per-stage latency samples (ms)
  std::vector<double> e2e;  // per-frame end-to-end latency (ms): decode start -> encoded
  double gpu_mem_mb = 0;    // device memory used by the process for this run
};

PipelineResult run_pipeline(const PipelineConfig& cfg);
void write_result_json(const PipelineConfig& cfg, const PipelineResult& r, const std::string& path);

}  // namespace rtt
