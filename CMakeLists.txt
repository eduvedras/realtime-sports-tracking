cmake_minimum_required(VERSION 3.26)
project(realtime_sports_tracking LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)  # sm_86 on the RTX 3070; Docker builds pass an explicit list
endif()

# Dependencies live in third_party/ (scripts/setup_deps.ps1) unless the environment points elsewhere.
set(TP ${CMAKE_SOURCE_DIR}/third_party)
set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT folder (include/, lib/)")
set(FFMPEG_ROOT "$ENV{FFMPEG_ROOT}" CACHE PATH "FFmpeg dev folder (include/, lib/)")
if(NOT TENSORRT_ROOT)
  set(TENSORRT_ROOT ${TP}/tensorrt)
endif()
if(NOT FFMPEG_ROOT)
  set(FFMPEG_ROOT ${TP}/ffmpeg)
endif()

find_package(CUDAToolkit REQUIRED)

# TensorRT
find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT} PATH_SUFFIXES include REQUIRED)
find_library(TENSORRT_NVINFER NAMES nvinfer_10 nvinfer HINTS ${TENSORRT_ROOT} PATH_SUFFIXES lib lib64 REQUIRED)
find_library(TENSORRT_ONNXPARSER NAMES nvonnxparser_10 nvonnxparser HINTS ${TENSORRT_ROOT} PATH_SUFFIXES lib lib64 REQUIRED)
add_library(tensorrt INTERFACE)
target_include_directories(tensorrt SYSTEM INTERFACE ${TENSORRT_INCLUDE_DIR})
target_link_libraries(tensorrt INTERFACE ${TENSORRT_NVINFER} ${TENSORRT_ONNXPARSER} CUDA::cudart)

# FFmpeg (shared libraries)
find_path(FFMPEG_INCLUDE_DIR libavcodec/avcodec.h HINTS ${FFMPEG_ROOT} PATH_SUFFIXES include REQUIRED)
add_library(ffmpeg INTERFACE)
target_include_directories(ffmpeg SYSTEM INTERFACE ${FFMPEG_INCLUDE_DIR})
foreach(lib avformat avcodec avutil swscale)
  find_library(FFMPEG_${lib} NAMES ${lib} HINTS ${FFMPEG_ROOT} PATH_SUFFIXES lib REQUIRED)
  target_link_libraries(ffmpeg INTERFACE ${FFMPEG_${lib}})
endforeach()

# Header-only
find_path(EIGEN_INCLUDE_DIR Eigen/Core HINTS ${TP}/eigen /usr/include/eigen3 REQUIRED)
find_path(JSON_INCLUDE_DIR nlohmann/json.hpp HINTS ${TP}/nlohmann/include /usr/include REQUIRED)

if(MSVC)
  add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/permissive-> $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda> $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# Tracking: plain C++, no CUDA - it runs on the CPU between GPU stages.
add_library(rtt_track STATIC cpp/src/track/kalman.cpp cpp/src/track/assignment.cpp cpp/src/track/byte_tracker.cpp)
target_include_directories(rtt_track PUBLIC cpp/include)
target_include_directories(rtt_track SYSTEM PUBLIC ${EIGEN_INCLUDE_DIR})  # SYSTEM: no warnings from Eigen itself

add_library(rtt_core STATIC
  cpp/src/io/video_io.cpp
  cpp/src/preprocess/preprocess_cpu.cpp
  cpp/src/preprocess/preprocess.cu
  cpp/src/infer/trt_engine.cpp
  cpp/src/overlay/overlay.cu
  cpp/src/pipeline/bench.cpp
  cpp/src/pipeline/pipeline.cpp)
target_include_directories(rtt_core PUBLIC cpp/include)
target_include_directories(rtt_core SYSTEM PUBLIC ${JSON_INCLUDE_DIR})
target_link_libraries(rtt_core PUBLIC rtt_track tensorrt ffmpeg CUDA::cudart CUDA::nvtx3)

add_executable(hello_trt cpp/apps/hello_trt.cpp)
target_link_libraries(hello_trt PRIVATE tensorrt)
add_executable(rtt_build_engine cpp/apps/rtt_build_engine.cpp)
target_link_libraries(rtt_build_engine PRIVATE rtt_core)
add_executable(rtt_run cpp/apps/rtt_run.cpp)
target_link_libraries(rtt_run PRIVATE rtt_core)
if(WIN32)
  target_link_libraries(rtt_run PRIVATE winmm)  # timeBeginPeriod
endif()
add_executable(rtt_track_replay cpp/apps/rtt_track.cpp)
target_link_libraries(rtt_track_replay PRIVATE rtt_track)

# Tests
option(RTT_BUILD_TESTS "Build unit tests" ON)
if(RTT_BUILD_TESTS)
  include(FetchContent)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
                       DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(rtt_tests cpp/tests/test_tracking.cpp cpp/tests/test_preprocess.cpp)
  target_link_libraries(rtt_tests PRIVATE rtt_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(rtt_tests DISCOVERY_MODE PRE_TEST)
endif()
