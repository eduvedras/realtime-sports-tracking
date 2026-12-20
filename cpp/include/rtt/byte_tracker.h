#pragma once
// ByteTrack (Zhang et al., 2022): associate every detection box, including low-score ones.
// High-score boxes are matched first (IoU fused with score); tracks left over get a second chance
// against low-score boxes (IoU only), which recovers occluded or blurred players instead of dropping them.
// Logic and defaults mirror Ultralytics' BYTETracker (bytetrack.yaml) so results can be compared 1:1.
#include <memory>
#include <vector>

#include "rtt/kalman.h"
#include "rtt/types.h"

namespace rtt {

struct ByteTrackConfig {
  float track_high_thresh = 0.25f;  // first-stage detections: score >= high
  float track_low_thresh = 0.1f;    // second-stage detections: low < score < high
  float new_track_thresh = 0.25f;   // min score to start a new track
  int track_buffer = 30;            // frames a lost track survives before removal
  float match_thresh = 0.8f;        // cost limit for the first stage
  bool fuse_score = true;           // first-stage cost = 1 - IoU * score
};

class ByteTracker {
 public:
  explicit ByteTracker(ByteTrackConfig cfg = {});
  // Feed one frame's detections (any score; filtering is done here). Returns activated, tracked objects.
  Tracks update(const Detections& dets);
  void reset();

 private:
  enum class State { New, Tracked, Lost, Removed };
  struct Track {
    float tlwh[4] = {};  // detection box (top-left, size) until the Kalman state exists
    bool has_state = false;
    Vec8 mean = Vec8::Zero();
    Mat8 cov = Mat8::Zero();
    State state = State::New;
    bool activated = false;
    int id = 0;
    float score = 0;
    int cls = 0;
    int frame_id = 0, start_frame = 0, tracklet_len = 0;
    Box xyxy() const;  // from the Kalman mean when present, else the detection box
  };
  using TrackPtr = std::shared_ptr<Track>;
  using Pool = std::vector<TrackPtr>;

  void activate(Track& t);
  void update_track(Track& t, const Track& det);
  void reactivate(Track& t, const Track& det);
  std::vector<float> cost(const Pool& tracks, const Pool& dets, bool fuse) const;

  ByteTrackConfig cfg_;
  KalmanXYAH kf_;
  int frame_id_ = 0;
  int next_id_ = 1;
  Pool tracked_, lost_;
};

float iou(const Box& a, const Box& b);

}  // namespace rtt
