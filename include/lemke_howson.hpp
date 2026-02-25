#pragma once
#include "game.hpp"
#include "tableau.hpp"
#include <functional>

namespace lcp {

/// Configuration for the Lemke-Howson solver.
struct SolverConfig {
  int dropping_label = 1;         // Initial label to drop (1-indexed)
  size_t max_iterations = 100000; // Safety limit
  bool verbose = false;           // Print each pivot step
  double tolerance = 1e-10;       // Numerical tolerance
};

/// Statistics from a solver run.
struct SolverStats {
  size_t num_pivots = 0;
  double elapsed_ms = 0.0;
  bool converged = false;
};

/// Solve a bimatrix game using the Lemke-Howson algorithm.
///
/// The algorithm:
///   1. Shift payoffs to be strictly positive.
///   2. Build two tableaux (one per player).
///   3. Drop a label and follow the pivoting path.
///   4. Terminate when we reach a new completely labeled vertex.
///   5. Recover the Nash equilibrium from the final tableaux.
///
/// Returns the Nash equilibrium and solver statistics.
std::pair<NashEquilibrium, SolverStats> solve(const BimatrixGame &game,
                                              const SolverConfig &config = {});

/// Find ALL Nash equilibria by trying every possible initial dropping label.
/// Note: Different labels may lead to the same equilibrium.
std::vector<std::pair<NashEquilibrium, SolverStats>>
solve_all(const BimatrixGame &game, const SolverConfig &config = {});

} // namespace lcp
