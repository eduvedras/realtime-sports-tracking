#pragma once
#include <vector>

namespace rtt {

// Axis-aligned box in original-frame pixels.
struct Box {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  float width() const { return x2 - x1; }
  float height() const { return y2 - y1; }
};

struct Detection {
  Box box;
  float score = 0;
  int cls = 0;
};

struct TrackedObject {
  Box box;  // Kalman-filtered state, not the raw detection
  int track_id = 0;
  float score = 0;
  int cls = 0;
};

// How a frame was letterboxed into the network input: input = frame * scale + pad.
struct Letterbox {
  float scale = 1.f;
  float pad_x = 0.f, pad_y = 0.f;  // left / top padding in input pixels
  int in_w = 0, in_h = 0;          // network input size
  int src_w = 0, src_h = 0;        // original frame size
  int rs_w = 0, rs_h = 0;          // frame size after resizing, before padding

  // Matches Ultralytics LetterBox(center=True): round(pad - 0.1) on the top/left side.
  static Letterbox compute(int src_w, int src_h, int in_w, int in_h);
};

using Detections = std::vector<Detection>;
using Tracks = std::vector<TrackedObject>;

}  // namespace rtt
