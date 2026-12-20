#include "rtt/kalman.h"

#include <Eigen/Cholesky>

namespace rtt {

KalmanXYAH::KalmanXYAH() {
  motion_.setIdentity();
  for (int i = 0; i < 4; ++i) motion_(i, 4 + i) = 1.0;
}

void KalmanXYAH::initiate(const Vec4& z, Vec8& mean, Mat8& cov) const {
  mean << z, Vec4::Zero();
  const double h = z(3);
  Vec8 std;
  std << 2 * std_pos_ * h, 2 * std_pos_ * h, 1e-2, 2 * std_pos_ * h,  //
      10 * std_vel_ * h, 10 * std_vel_ * h, 1e-5, 10 * std_vel_ * h;
  cov = std.array().square().matrix().asDiagonal();
}

void KalmanXYAH::predict(Vec8& mean, Mat8& cov) const {
  const double h = mean(3);
  Vec8 std;
  std << std_pos_ * h, std_pos_ * h, 1e-2, std_pos_ * h,  //
      std_vel_ * h, std_vel_ * h, 1e-5, std_vel_ * h;
  Mat8 q = std.array().square().matrix().asDiagonal();
  mean = motion_ * mean;
  cov = motion_ * cov * motion_.transpose() + q;
}

void KalmanXYAH::update(Vec8& mean, Mat8& cov, const Vec4& z) const {
  // Project to measurement space (H = [I4 0]): S = P[:4,:4] + R.
  const double h = mean(3);
  Vec4 r;
  r << std_pos_ * h, std_pos_ * h, 1e-1, std_pos_ * h;
  const Eigen::Matrix4d s = cov.topLeftCorner<4, 4>() + Eigen::Matrix4d(r.array().square().matrix().asDiagonal());
  // K = P H^T S^-1, computed as solve(S, (P H^T)^T)^T. S is symmetric positive definite -> Cholesky.
  const Eigen::Matrix<double, 8, 4> pht = cov.leftCols<4>();
  const Eigen::Matrix<double, 8, 4> k = s.llt().solve(pht.transpose()).transpose();
  const Vec4 innovation = z - mean.head<4>();
  mean += k * innovation;
  cov -= k * s * k.transpose();
}

}  // namespace rtt
