// Build a TensorRT engine from the ONNX detector.
//
//   rtt_build_engine --onnx models/yolo26s_sportsmot.onnx --out models/yolo26s.fp16.engine --precision fp16
//
// Precision: fp32, fp16, or int8 (expects an ONNX graph with Q/DQ nodes from ModelOpt: explicit
// quantization, where the scales come from calibration done ahead of time, not at build time).
// The input has a dynamic batch dimension; the optimisation profile fixes H x W and the batch range.
#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "rtt/trt_engine.h"

int main(int argc, char** argv) {
  std::string onnx, out, precision = "fp16", cache = "models/timing.cache";
  int min_batch = 1, opt_batch = 1, max_batch = 8, height = 736, width = 1280;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        return argv[++i];
      };
      if (a == "--onnx") onnx = val();
      else if (a == "--out") out = val();
      else if (a == "--precision") precision = val();
      else if (a == "--opt-batch") opt_batch = std::stoi(val());
      else if (a == "--max-batch") max_batch = std::stoi(val());
      else if (a == "--height") height = std::stoi(val());
      else if (a == "--width") width = std::stoi(val());
      else if (a == "--timing-cache") cache = val();
      else throw std::invalid_argument("unknown option " + a);
    }
    if (onnx.empty() || out.empty()) {
      std::puts("rtt_build_engine --onnx FILE --out FILE [--precision fp32|fp16|int8] [--opt-batch N] [--max-batch N]");
      return 2;
    }

    rtt::TrtLogger logger(nvinfer1::ILogger::Severity::kWARNING);
    std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
    std::unique_ptr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(0)};
    std::unique_ptr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, logger)};
    if (!parser->parseFromFile(onnx.c_str(), int(nvinfer1::ILogger::Severity::kWARNING))) {
      for (int i = 0; i < parser->getNbErrors(); ++i) std::fprintf(stderr, "%s\n", parser->getError(i)->desc());
      throw std::runtime_error("failed to parse " + onnx);
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, size_t(2) << 30);
    if (precision == "fp16" || precision == "int8") config->setFlag(nvinfer1::BuilderFlag::kFP16);
    if (precision == "int8") config->setFlag(nvinfer1::BuilderFlag::kINT8);  // Q/DQ layers run in INT8

    const char* input = network->getInput(0)->getName();
    auto* profile = builder->createOptimizationProfile();
    profile->setDimensions(input, nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims4{min_batch, 3, height, width});
    profile->setDimensions(input, nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims4{opt_batch, 3, height, width});
    profile->setDimensions(input, nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims4{max_batch, 3, height, width});
    config->addOptimizationProfile(profile);

    // Timing cache: kernel-selection results are reused across builds, so rebuilding takes seconds.
    std::vector<char> blob;
    if (std::ifstream f{cache, std::ios::binary}) blob.assign(std::istreambuf_iterator<char>(f), {});
    std::unique_ptr<nvinfer1::ITimingCache> timing{config->createTimingCache(blob.data(), blob.size())};
    config->setTimingCache(*timing, false);

    std::printf("building %s engine (batch %d..%d, opt %d, %dx%d)...\n", precision.c_str(), min_batch, max_batch,
                opt_batch, width, height);
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<nvinfer1::IHostMemory> plan{builder->buildSerializedNetwork(*network, *config)};
    if (!plan) throw std::runtime_error("engine build failed");
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ofstream(out, std::ios::binary).write(static_cast<const char*>(plan->data()), plan->size());

    std::unique_ptr<nvinfer1::IHostMemory> cache_blob{config->getTimingCache()->serialize()};
    std::ofstream(cache, std::ios::binary).write(static_cast<const char*>(cache_blob->data()), cache_blob->size());
    std::printf("wrote %s (%.1f MB) in %.0f s\n", out.c_str(), plan->size() / 1048576.0, secs);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
