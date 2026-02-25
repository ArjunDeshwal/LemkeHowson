#include "game.hpp"
#include <cmath>
#include <iomanip>
#include <numeric>
#include <random>

namespace lcp {

void NashEquilibrium::print(std::ostream &os) const {
  os << std::fixed << std::setprecision(6);
  os << "  Player 1 strategy: (";
  for (size_t i = 0; i < strategy1.size(); ++i) {
    if (i > 0)
      os << ", ";
    os << strategy1[i];
  }
  os << ")" << std::endl;

  os << "  Player 2 strategy: (";
  for (size_t i = 0; i < strategy2.size(); ++i) {
    if (i > 0)
      os << ", ";
    os << strategy2[i];
  }
  os << ")" << std::endl;

  os << "  Expected payoffs:  P1 = " << expected_payoff1
     << ", P2 = " << expected_payoff2 << std::endl;
}

bool NashEquilibrium::verify(const DenseMatrix &A, const DenseMatrix &B,
                             double tolerance) const {
  size_t m = A.rows();
  size_t n = A.cols();

  if (strategy1.size() != m || strategy2.size() != n)
    return false;

  // Check valid probability distributions
  double sum1 = std::accumulate(strategy1.begin(), strategy1.end(), 0.0);
  double sum2 = std::accumulate(strategy2.begin(), strategy2.end(), 0.0);
  if (std::fabs(sum1 - 1.0) > tolerance || std::fabs(sum2 - 1.0) > tolerance)
    return false;
  for (double p : strategy1)
    if (p < -tolerance)
      return false;
  for (double p : strategy2)
    if (p < -tolerance)
      return false;

  // Compute expected payoffs for each pure strategy
  // Player 1: payoff_i = sum_j A(i,j) * y_j
  std::vector<double> payoff1(m, 0.0);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      payoff1[i] += A(i, j) * strategy2[j];
    }
  }

  // Player 2: payoff_j = sum_i B(i,j) * x_i
  std::vector<double> payoff2(n, 0.0);
  for (size_t j = 0; j < n; ++j) {
    for (size_t i = 0; i < m; ++i) {
      payoff2[j] += B(i, j) * strategy1[i];
    }
  }

  // Best response check: any strategy with positive probability
  // must achieve the maximum payoff (within tolerance)
  double max_p1 = *std::max_element(payoff1.begin(), payoff1.end());
  for (size_t i = 0; i < m; ++i) {
    if (strategy1[i] > tolerance && payoff1[i] < max_p1 - tolerance) {
      return false;
    }
  }

  double max_p2 = *std::max_element(payoff2.begin(), payoff2.end());
  for (size_t j = 0; j < n; ++j) {
    if (strategy2[j] > tolerance && payoff2[j] < max_p2 - tolerance) {
      return false;
    }
  }

  return true;
}

void BimatrixGame::print(std::ostream &os) const {
  os << "=== Game: " << name << " ===" << std::endl;
  os << "  Size: " << m() << " x " << n() << std::endl;
  os << "  Player 1 payoffs (A):" << std::endl;
  A.print(os);
  os << "  Player 2 payoffs (B):" << std::endl;
  B.print(os);
}

BimatrixGame BimatrixGame::matching_pennies() {
  BimatrixGame game;
  game.name = "Matching Pennies";
  game.A = DenseMatrix(2, 2);
  game.B = DenseMatrix(2, 2);
  // P1 wins if both match, P2 wins if different
  game.A(0, 0) = 1;
  game.A(0, 1) = -1;
  game.A(1, 0) = -1;
  game.A(1, 1) = 1;
  game.B(0, 0) = -1;
  game.B(0, 1) = 1;
  game.B(1, 0) = 1;
  game.B(1, 1) = -1;
  return game;
}

BimatrixGame BimatrixGame::prisoners_dilemma() {
  BimatrixGame game;
  game.name = "Prisoner's Dilemma";
  game.A = DenseMatrix(2, 2);
  game.B = DenseMatrix(2, 2);
  // Cooperate = 0, Defect = 1
  // (C,C)=3,3  (C,D)=0,5  (D,C)=5,0  (D,D)=1,1
  game.A(0, 0) = 3;
  game.A(0, 1) = 0;
  game.A(1, 0) = 5;
  game.A(1, 1) = 1;
  game.B(0, 0) = 3;
  game.B(0, 1) = 5;
  game.B(1, 0) = 0;
  game.B(1, 1) = 1;
  return game;
}

BimatrixGame BimatrixGame::battle_of_sexes() {
  BimatrixGame game;
  game.name = "Battle of the Sexes";
  game.A = DenseMatrix(2, 2);
  game.B = DenseMatrix(2, 2);
  // Opera = 0, Football = 1
  game.A(0, 0) = 3;
  game.A(0, 1) = 0;
  game.A(1, 0) = 0;
  game.A(1, 1) = 2;
  game.B(0, 0) = 2;
  game.B(0, 1) = 0;
  game.B(1, 0) = 0;
  game.B(1, 1) = 3;
  return game;
}

BimatrixGame BimatrixGame::rock_paper_scissors() {
  BimatrixGame game;
  game.name = "Rock-Paper-Scissors";
  game.A = DenseMatrix(3, 3);
  game.B = DenseMatrix(3, 3);
  // R=0, P=1, S=2
  game.A(0, 0) = 0;
  game.A(0, 1) = -1;
  game.A(0, 2) = 1;
  game.A(1, 0) = 1;
  game.A(1, 1) = 0;
  game.A(1, 2) = -1;
  game.A(2, 0) = -1;
  game.A(2, 1) = 1;
  game.A(2, 2) = 0;
  game.B(0, 0) = 0;
  game.B(0, 1) = 1;
  game.B(0, 2) = -1;
  game.B(1, 0) = -1;
  game.B(1, 1) = 0;
  game.B(1, 2) = 1;
  game.B(2, 0) = 1;
  game.B(2, 1) = -1;
  game.B(2, 2) = 0;
  return game;
}

BimatrixGame BimatrixGame::coordination_game() {
  BimatrixGame game;
  game.name = "Coordination Game";
  game.A = DenseMatrix(2, 2);
  game.B = DenseMatrix(2, 2);
  game.A(0, 0) = 2;
  game.A(0, 1) = 0;
  game.A(1, 0) = 0;
  game.A(1, 1) = 1;
  game.B(0, 0) = 2;
  game.B(0, 1) = 0;
  game.B(1, 0) = 0;
  game.B(1, 1) = 1;
  return game;
}

BimatrixGame BimatrixGame::random_game(size_t m, size_t n, unsigned seed) {
  BimatrixGame game;
  game.name = "Random " + std::to_string(m) + "x" + std::to_string(n);
  game.A = DenseMatrix(m, n);
  game.B = DenseMatrix(m, n);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(0.0, 10.0);

  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      game.A(i, j) = dist(rng);
      game.B(i, j) = dist(rng);
    }
  }

  return game;
}

} // namespace lcp
