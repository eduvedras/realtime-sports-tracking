#include "rtt/assignment.h"

#include <limits>

namespace rtt {

std::vector<int> solve_square_lap(const std::vector<double>& a, int n) {
  // 1-indexed potentials formulation (e-maxx). u: row potentials, v: col potentials,
  // p[j]: row matched to column j, way[j]: previous column on the augmenting path.
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0), v(n + 1, 0);
  std::vector<int> p(n + 1, 0), way(n + 1, 0);
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(n + 1, inf);
    std::vector<char> used(n + 1, 0);
    do {
      used[j0] = 1;
      const int i0 = p[j0];
      double delta = inf;
      int j1 = 0;
      for (int j = 1; j <= n; ++j) {
        if (used[j]) continue;
        const double cur = a[static_cast<size_t>(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (int j = 0; j <= n; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {  // augment along the path
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }
  std::vector<int> row_to_col(n, -1);
  for (int j = 1; j <= n; ++j)
    if (p[j] != 0) row_to_col[p[j] - 1] = j - 1;
  return row_to_col;
}

AssignmentResult linear_assignment(const std::vector<float>& cost, int rows, int cols, double limit) {
  AssignmentResult r;
  if (rows == 0 || cols == 0) {
    for (int i = 0; i < rows; ++i) r.unmatched_rows.push_back(i);
    for (int j = 0; j < cols; ++j) r.unmatched_cols.push_back(j);
    return r;
  }
  // Extended (rows+cols) square matrix, as lap.lapjv(extend_cost=True, cost_limit=limit) builds it:
  //   [ C            limit/2 ]
  //   [ limit/2      0       ]
  const int n = rows + cols;
  std::vector<double> ext(static_cast<size_t>(n) * n, limit / 2.0);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j) ext[static_cast<size_t>(i) * n + j] = cost[static_cast<size_t>(i) * cols + j];
  for (int i = rows; i < n; ++i)
    for (int j = cols; j < n; ++j) ext[static_cast<size_t>(i) * n + j] = 0.0;

  const std::vector<int> x = solve_square_lap(ext, n);
  std::vector<char> col_used(cols, 0);
  for (int i = 0; i < rows; ++i) {
    if (x[i] >= 0 && x[i] < cols) {
      r.matches.emplace_back(i, x[i]);
      col_used[x[i]] = 1;
    } else {
      r.unmatched_rows.push_back(i);
    }
  }
  for (int j = 0; j < cols; ++j)
    if (!col_used[j]) r.unmatched_cols.push_back(j);
  return r;
}

}  // namespace rtt
