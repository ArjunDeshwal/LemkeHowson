#pragma once
#include "dense_matrix.hpp"
#include <string>
#include <vector>

namespace lcp {

/// Result of solving for a Nash Equilibrium.
struct NashEquilibrium {
  std::vector<double> strategy1; // Player 1's mixed strategy (probabilities)
  std::vector<double> strategy2; // Player 2's mixed strategy (probabilities)
  double expected_payoff1;       // Expected payoff for Player 1
  double expected_payoff2;       // Expected payoff for Player 2

  void print(std::ostream &os = std::cout) const;

  /// Verify this is actually a Nash equilibrium for the given game.
  /// Checks: (1) valid probabilities, (2) complementarity, (3) best response.
  bool verify(const DenseMatrix &A, const DenseMatrix &B,
              double tolerance = 1e-6) const;
};

/// A two-player bimatrix game (A, B) where:
///   - Player 1 has m strategies (rows)
///   - Player 2 has n strategies (columns)
///   - A(i,j) = payoff to Player 1 when P1 plays i, P2 plays j
///   - B(i,j) = payoff to Player 2 when P1 plays i, P2 plays j
struct BimatrixGame {
  std::string name;
  DenseMatrix A; // Payoff matrix for Player 1
  DenseMatrix B; // Payoff matrix for Player 2

  size_t m() const { return A.rows(); } // P1 strategy count
  size_t n() const { return A.cols(); } // P2 strategy count

  void print(std::ostream &os = std::cout) const;

  // Classic game factories
  static BimatrixGame matching_pennies();
  static BimatrixGame prisoners_dilemma();
  static BimatrixGame battle_of_sexes();
  static BimatrixGame rock_paper_scissors();
  static BimatrixGame coordination_game();

  // Random game generator
  static BimatrixGame random_game(size_t m, size_t n, unsigned seed = 42);
};

} // namespace lcp
