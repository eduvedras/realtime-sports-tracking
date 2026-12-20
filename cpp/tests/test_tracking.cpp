#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <random>

#include "rtt/assignment.h"
#include "rtt/byte_tracker.h"
#include "rtt/kalman.h"

using namespace rtt;

// Reference numbers from Ultralytics KalmanFilterXYAH (NumPy, float64):
// initiate([100, 200, 0.5, 80]) -> predict -> update([103, 198, 0.52, 82]) -> predict.
TEST(Kalman, MatchesUltralyticsReference) {
  KalmanXYAH kf;
  Vec8 m;
  Mat8 p;
  kf.initiate(Vec4(100, 200, 0.5, 80), m, p);
  kf.predict(m, p);
  kf.update(m, p, Vec4(103, 198, 0.52, 82));
  kf.predict(m, p);
  const double mean[8] = {103.22314049586777, 197.8512396694215, 0.5003921572510572, 82.14876033057851,
                          0.6198347107438017, -0.4132231404958678, 1.9607842945021166e-10, 0.4132231404958678};
  const double diag[8] = {57.282323611775155, 57.282323611775155, 0.0002960789235678547, 57.282323611775155,
                          20.34567551097944, 20.34567551097944, 2.999999990196079e-10, 20.34567551097944};
  for (int i = 0; i < 8; ++i) {
    EXPECT_NEAR(m(i), mean[i], 1e-9 * std::max(1.0, std::abs(mean[i]))) << "mean " << i;
    EXPECT_NEAR(p(i, i), diag[i], 1e-9 * std::max(1.0, std::abs(diag[i]))) << "cov " << i;
  }
  EXPECT_NEAR(p(0, 4), 23.390495867768593, 1e-9);
  EXPECT_NEAR(p(3, 7), 23.390495867768593, 1e-9);
}

// Brute force over all permutations, for small square problems.
static double brute_force(const std::vector<double>& c, int n) {
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  double best = 1e300;
  do {
    double s = 0;
    for (int i = 0; i < n; ++i) s += c[i * n + perm[i]];
    best = std::min(best, s);
  } while (std::next_permutation(perm.begin(), perm.end()));
  return best;
}

TEST(Assignment, SquareIsOptimal) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> u(0, 1);
  for (int trial = 0; trial < 200; ++trial) {
    const int n = 1 + trial % 7;
    std::vector<double> c(n * n);
    for (auto& v : c) v = u(rng);
    const auto x = solve_square_lap(c, n);
    double s = 0;
    std::vector<char> used(n, 0);
    for (int i = 0; i < n; ++i) {
      ASSERT_GE(x[i], 0);
      ASSERT_FALSE(used[x[i]]);
      used[x[i]] = 1;
      s += c[i * n + x[i]];
    }
    EXPECT_NEAR(s, brute_force(c, n), 1e-12);
  }
}

TEST(Assignment, CostLimitLeavesPairsUnmatched) {
  // Row 1 only fits col 1, at a cost above the limit -> stays unmatched.
  const std::vector<float> c = {0.1f, 0.9f,  //
                                0.95f, 0.85f};
  const auto r = linear_assignment(c, 2, 2, 0.8);
  ASSERT_EQ(r.matches.size(), 1u);
  EXPECT_EQ(r.matches[0], std::make_pair(0, 0));
  EXPECT_EQ(r.unmatched_rows, std::vector<int>{1});
  EXPECT_EQ(r.unmatched_cols, std::vector<int>{1});
}

TEST(Assignment, Rectangular) {
  const std::vector<float> c = {0.2f, 0.1f, 0.7f};  // 1 x 3
  const auto r = linear_assignment(c, 1, 3, 0.8);
  ASSERT_EQ(r.matches.size(), 1u);
  EXPECT_EQ(r.matches[0].second, 1);
  EXPECT_EQ(r.unmatched_cols, (std::vector<int>{0, 2}));
}

TEST(ByteTrack, KeepsIdThroughMotionAndShortOcclusion) {
  ByteTracker t;
  int id = -1;
  for (int f = 0; f < 40; ++f) {
    Detections d;
    const float x = 100 + 4.f * f;
    // Frames 20-24: the player is occluded (no detection), then reappears where motion predicts.
    if (f < 20 || f >= 25) d.push_back({{x, 200, x + 40, 300}, 0.9f, 0});
    d.push_back({{600, 100, 640, 200}, 0.8f, 0});  // a second, static player
    const auto tr = t.update(d);
    if (f == 1) {
      ASSERT_EQ(tr.size(), 2u);
      id = tr[0].track_id;
    }
    if (f >= 25 && f > 1) {
      auto it = std::find_if(tr.begin(), tr.end(), [](const TrackedObject& o) { return o.box.x1 < 500; });
      ASSERT_NE(it, tr.end()) << "frame " << f;
      EXPECT_EQ(it->track_id, id) << "ID switch at frame " << f;
    }
  }
}

TEST(ByteTrack, LowScoreBoxKeepsTrackAlive) {
  ByteTracker t;
  t.update({{{100, 100, 140, 200}, 0.9f, 0}});
  t.update({{{102, 100, 142, 200}, 0.9f, 0}});
  // Score 0.15: below the first-stage threshold, but the second stage still matches it.
  const auto tr = t.update({{{104, 100, 144, 200}, 0.15f, 0}});
  ASSERT_EQ(tr.size(), 1u);
  EXPECT_EQ(tr[0].track_id, 1);
}
