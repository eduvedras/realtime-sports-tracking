#include "rtt/trt_engine.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace rtt {

void TrtLogger::log(Severity severity, const char* msg) noexcept {
  if (severity <= min_) std::fprintf(stderr, "[TRT] %s\n", msg);
}

TrtEngine::TrtEngine(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open engine " + path);
  std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  runtime_.reset(nvinfer1::createInferRuntime(logger_));
  engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine_) throw std::runtime_error("failed to deserialize " + path + " (built for another GPU/TensorRT?)");

  for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
    const char* name = engine_->getIOTensorName(i);
    if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
      input_name_ = name;
    else
      output_name_ = name;
  }
  const auto max = engine_->getProfileShape(input_name_.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
  max_batch_ = int(max.d[0]);
  in_h_ = int(max.d[2]);
  in_w_ = int(max.d[3]);
  const auto out = engine_->getTensorShape(output_name_.c_str());  // [-1, 300, 6]
  max_dets_ = int(out.d[1]);
  if (out.nbDims != 3 || out.d[2] != 6)
    throw std::runtime_error("expected an end-to-end detector output [batch, N, 6]");
}

TrtEngine::~TrtEngine() = default;

size_t TrtEngine::device_memory_bytes() const { return size_t(engine_->getDeviceMemorySizeV2()); }

TrtContext::TrtContext(TrtEngine& engine) : engine_(engine) {
  ctx_.reset(engine.engine().createExecutionContext());
  if (!ctx_) throw std::runtime_error("createExecutionContext failed");
  const size_t in_elems = size_t(engine.max_batch()) * 3 * engine.input_h() * engine.input_w();
  const size_t out_elems = size_t(engine.max_batch()) * engine.max_dets() * 6;
  input_.resize(in_elems * sizeof(float));
  output_.resize(out_elems * sizeof(float));
  ctx_->setTensorAddress(engine.input_name().c_str(), input_.get());
  ctx_->setTensorAddress(engine.output_name().c_str(), output_.get());
}

TrtContext::~TrtContext() = default;

void TrtContext::infer(int batch, cudaStream_t stream) {
  if (batch != last_batch_) {
    nvinfer1::Dims4 dims{batch, 3, engine_.input_h(), engine_.input_w()};
    if (!ctx_->setInputShape(engine_.input_name().c_str(), dims)) throw std::runtime_error("setInputShape failed");
    last_batch_ = batch;
  }
  if (!ctx_->enqueueV3(stream)) throw std::runtime_error("enqueueV3 failed");
}

Detections decode_detections(const float* out, int max_dets, const Letterbox& lb, float conf_thresh) {
  Detections dets;
  for (int i = 0; i < max_dets; ++i) {
    const float* r = out + i * 6;
    if (r[4] < conf_thresh) continue;  // rows are sorted by score, but don't rely on it
    Detection d;
    d.box.x1 = std::clamp((r[0] - lb.pad_x) / lb.scale, 0.f, float(lb.src_w));
    d.box.y1 = std::clamp((r[1] - lb.pad_y) / lb.scale, 0.f, float(lb.src_h));
    d.box.x2 = std::clamp((r[2] - lb.pad_x) / lb.scale, 0.f, float(lb.src_w));
    d.box.y2 = std::clamp((r[3] - lb.pad_y) / lb.scale, 0.f, float(lb.src_h));
    d.score = r[4];
    d.cls = int(r[5]);
    dets.push_back(d);
  }
  return dets;
}

}  // namespace rtt
