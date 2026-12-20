#pragma once
// Constant-velocity Kalman filter over (cx, cy, aspect, height) — the ByteTrack/DeepSORT "XYAH" filter.
// State: [cx, cy, a, h, vcx, vcy, va, vh]. Noise scales with box height, so far (small) and near (large)
// players get proportionate uncertainty. Ported 1:1 from Ultralytics KalmanFilterXYAH so the C++ tracker
// can be checked against the Python reference frame by frame.
#include <Eigen/Core>

namespace rtt {

using Vec4 = Eigen::Matrix<double, 4, 1>;
using Vec8 = Eigen::Matrix<double, 8, 1>;
using Mat8 = Eigen::Matrix<double, 8, 8>;

class KalmanXYAH {
 public:
  KalmanXYAH();
  void initiate(const Vec4& measurement, Vec8& mean, Mat8& cov) const;
  void predict(Vec8& mean, Mat8& cov) const;
  void update(Vec8& mean, Mat8& cov, const Vec4& measurement) const;

 private:
  Mat8 motion_;  // F: x' = x + v * dt, dt = 1 frame
  double std_pos_ = 1.0 / 20;
  double std_vel_ = 1.0 / 160;
};

}  // namespace rtt
