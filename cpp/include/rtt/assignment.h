#pragma once
// Linear assignment (min-cost bipartite matching) with a cost limit.
#include <utility>
#include <vector>

namespace rtt {

// Optimal assignment for a square cost matrix (row-major, n x n): returns col assigned to each row.
// Hungarian algorithm with potentials (shortest augmenting paths), O(n^3).
std::vector<int> solve_square_lap(const std::vector<double>& cost, int n);

struct AssignmentResult {
  std::vector<std::pair<int, int>> matches;  // (row, col)
  std::vector<int> unmatched_rows, unmatched_cols;
};

// Same semantics as lap.lapjv(cost, extend_cost=True, cost_limit=limit), which Ultralytics uses:
// the matrix is extended so that leaving a row or a column unmatched costs limit/2 each, so a pair is
// only matched when that beats leaving both unmatched (i.e. cost < limit), and the whole assignment is
// optimal under that rule. Not the same as "optimal assignment, then drop pairs above the limit".
AssignmentResult linear_assignment(const std::vector<float>& cost, int rows, int cols, double limit);

}  // namespace rtt
