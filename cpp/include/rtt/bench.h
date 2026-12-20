#pragma once
// Latency samples per pipeline stage, summarised as mean / p50 / p90 / p99 / max.
#include <chrono>
#include <map>
#include <string>
#include <vector>

namespace rtt {

using Clock = std::chrono::steady_clock;

inline double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Summary {
  size_t n = 0;
  double mean = 0, p50 = 0, p90 = 0, p99 = 0, max = 0;
};

Summary summarize(std::vector<double> v);

class StageStats {
 public:
  void add(const std::string& stage, double ms) { samples_[stage].push_back(ms); }
  const std::map<std::string, std::vector<double>>& samples() const { return samples_; }

 private:
  std::map<std::string, std::vector<double>> samples_;
};

}  // namespace rtt
