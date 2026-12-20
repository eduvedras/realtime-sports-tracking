#pragma once
// TensorRT runtime wrapper. One engine (the optimised, GPU-specific plan) can serve several
// execution contexts; each context owns its activation memory and I/O buffers, so different
// pipeline slots can run inference on different CUDA streams without sharing state.
#include <NvInfer.h>

#include <memory>
#include <string>

#include "rtt/cuda_utils.h"
#include "rtt/types.h"

namespace rtt {

class TrtLogger final : public nvinfer1::ILogger {
 public:
  explicit TrtLogger(Severity min = Severity::kWARNING) : min_(min) {}
  void log(Severity severity, const char* msg) noexcept override;

 private:
  Severity min_;
};

class TrtEngine {
 public:
  explicit TrtEngine(const std::string& engine_path);
  ~TrtEngine();
  int input_w() const { return in_w_; }
  int input_h() const { return in_h_; }
  int max_batch() const { return max_batch_; }
  int max_dets() const { return max_dets_; }  // 300 for YOLO26's end-to-end head
  nvinfer1::ICudaEngine& engine() { return *engine_; }
  const std::string& input_name() const { return input_name_; }
  const std::string& output_name() const { return output_name_; }
  size_t device_memory_bytes() const;

 private:
  TrtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::string input_name_, output_name_;
  int in_w_ = 0, in_h_ = 0, max_batch_ = 1, max_dets_ = 0;
};

class TrtContext {
 public:
  explicit TrtContext(TrtEngine& engine);
  ~TrtContext();
  float* input() const { return input_.get<float>(); }  // [max_batch, 3, H, W]
  float* output() const { return output_.get<float>(); } // [max_batch, max_dets, 6]
  void infer(int batch, cudaStream_t stream);

 private:
  TrtEngine& engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx_;
  DeviceBuffer input_, output_;
  int last_batch_ = -1;
};

// Decode one image's [max_dets, 6] output (x1, y1, x2, y2, score, class in input pixels) into
// detections in original-frame pixels. No NMS: the end-to-end head already emits one box per object.
Detections decode_detections(const float* out, int max_dets, const Letterbox& lb, float conf_thresh);

}  // namespace rtt
