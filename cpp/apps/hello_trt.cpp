// Toolchain check: proves CUDA and TensorRT headers, libraries and DLLs are all found,
// and prints the versions and GPU that every benchmark will be labelled with.
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <memory>

namespace {

class Logger final : public nvinfer1::ILogger {
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) std::fprintf(stderr, "[TRT] %s\n", msg);
  }
};

bool check(cudaError_t err, const char* what) {
  if (err == cudaSuccess) return true;
  std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
  return false;
}

}  // namespace

int main() {
  int runtime = 0, driver = 0, device = 0;
  if (!check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion") ||
      !check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion") ||
      !check(cudaGetDevice(&device), "cudaGetDevice"))
    return 1;

  cudaDeviceProp prop{};
  if (!check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties")) return 1;

  const int trt = getInferLibVersion();  // e.g. 101300 = 10.13.0
  std::printf("TensorRT   %d.%d.%d\n", trt / 10000, (trt / 100) % 100, trt % 100);
  std::printf("CUDA       runtime %d.%d, driver supports %d.%d\n", runtime / 1000, (runtime % 1000) / 10,
              driver / 1000, (driver % 1000) / 10);
  std::printf("GPU        %s, sm_%d%d, %d SMs, %.1f GB\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount, static_cast<double>(prop.totalGlobalMem) / (1 << 30));

  // Creating a builder and a parser loads nvinfer and nvonnxparser for real (DLL check on Windows).
  Logger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
  std::unique_ptr<nvinfer1::INetworkDefinition> network{builder ? builder->createNetworkV2(0) : nullptr};
  std::unique_ptr<nvonnxparser::IParser> parser{network ? nvonnxparser::createParser(*network, logger) : nullptr};
  if (!parser) {
    std::fprintf(stderr, "could not create TensorRT builder/parser\n");
    return 1;
  }
  std::printf("OK         builder and ONNX parser created\n");
  return 0;
}
