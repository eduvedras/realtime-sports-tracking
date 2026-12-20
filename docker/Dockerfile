# Linux build of the C++ pipeline. The NGC TensorRT image brings CUDA, TensorRT and the ONNX parser;
# FFmpeg comes from Ubuntu (built with NVDEC/NVENC through nv-codec-headers, loaded at run time).
#   docker build -f docker/Dockerfile -t rtt .
#   docker run --gpus all -v %cd%/models:/app/models -v %cd%/data:/app/data rtt \
#     rtt_build_engine --onnx models/yolo26s_sportsmot.onnx --out models/linux.fp16.engine --precision fp16
# Engines are GPU- and TensorRT-version-specific: always build them inside the container, on the target GPU.
ARG TRT_IMAGE=nvcr.io/nvidia/tensorrt:25.10-py3
FROM ${TRT_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake ninja-build git libeigen3-dev nlohmann-json3-dev \
      libavformat-dev libavcodec-dev libavutil-dev libswscale-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY CMakeLists.txt CMakePresets.json ./
COPY cpp ./cpp
RUN cmake --preset linux -DTENSORRT_ROOT=/usr -DFFMPEG_ROOT=/usr -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89" && \
    cmake --build out/build/linux -j && \
    cp out/build/linux/rtt_run out/build/linux/rtt_build_engine out/build/linux/rtt_tests /usr/local/bin/

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
CMD ["rtt_tests"]
