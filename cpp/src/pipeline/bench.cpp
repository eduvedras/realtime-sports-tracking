#include <algorithm>
#include <cmath>
#include <numeric>

#include "rtt/bench.h"

namespace rtt {

Summary summarize(std::vector<double> v) {
  Summary s;
  s.n = v.size();
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  auto pct = [&](double p) {  // nearest-rank percentile
    const size_t k = size_t(std::ceil(p / 100.0 * v.size()));
    return v[std::clamp<size_t>(k, 1, v.size()) - 1];
  };
  s.mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
  s.p50 = pct(50);
  s.p90 = pct(90);
  s.p99 = pct(99);
  s.max = v.back();
  return s;
}

}  // namespace rtt
