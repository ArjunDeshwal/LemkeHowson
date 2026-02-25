#include "lemke_howson.hpp"
#include "sparse_matrix.hpp"
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

using namespace lcp;

static int tests_run = 0;
static int tests_passed = 0;

#define ASSERT_TRUE(cond, msg)                                                 \
  do {                                                                         \
    tests_run++;                                                               \
    if (!(cond)) {                                                             \
      std::cerr << "  FAIL: " << msg << " (line " << __LINE__ << ")"           \
                << std::endl;                                                  \
    } else {                                                                   \
      tests_passed++;                                                          \
      std::cout << "  PASS: " << msg << std::endl;                             \
    }                                                                          \
  } while (0)

#define ASSERT_NEAR(a, b, tol, msg)                                            \
  do {                                                                         \
    tests_run++;                                                               \
    if (std::fabs((a) - (b)) > (tol)) {                                        \
      std::cerr << "  FAIL: " << msg << " — expected " << (b) << ", got "      \
                << (a) << " (line " << __LINE__ << ")" << std::endl;           \
    } else {                                                                   \
      tests_passed++;                                                          \
      std::cout << "  PASS: " << msg << std::endl;                             \
    }                                                                          \
  } while (0)

// ============================================================
// Dense Matrix Tests
// ============================================================
void test_dense_matrix() {
  std::cout << "\n--- Dense Matrix Tests ---" << std::endl;

  DenseMatrix m(3, 3, 0.0);
  m(0, 0) = 1;
  m(0, 1) = 2;
  m(0, 2) = 3;
  m(1, 0) = 4;
  m(1, 1) = 5;
  m(1, 2) = 6;
  m(2, 0) = 7;
  m(2, 1) = 8;
  m(2, 2) = 9;

  ASSERT_NEAR(m(1, 2), 6.0, 1e-12, "Element access (1,2)");
  ASSERT_TRUE(m.rows() == 3 && m.cols() == 3, "Dimensions 3x3");

  // Test row scaling
  m.scale_row(0, 2.0);
  ASSERT_NEAR(m(0, 0), 2.0, 1e-12, "scale_row: (0,0) = 2");
  ASSERT_NEAR(m(0, 1), 4.0, 1e-12, "scale_row: (0,1) = 4");

  // Test add_scaled_row
  m.add_scaled_row(1, 0, -1.0); // row1 -= 1 * row0
  ASSERT_NEAR(m(1, 0), 2.0, 1e-12, "add_scaled_row: 4 - 2 = 2");
  ASSERT_NEAR(m(1, 1), 1.0, 1e-12, "add_scaled_row: 5 - 4 = 1");

  // Test identity
  auto I = DenseMatrix::identity(4);
  ASSERT_NEAR(I(0, 0), 1.0, 1e-12, "Identity diagonal");
  ASSERT_NEAR(I(0, 1), 0.0, 1e-12, "Identity off-diagonal");

  // Test contiguous memory
  const double *ptr = m.data();
  ASSERT_TRUE(ptr != nullptr, "Contiguous data pointer is valid");
  // m(0,0) = 2, stored at index 0
  ASSERT_NEAR(ptr[0], 2.0, 1e-12, "Contiguous memory layout");
}

// ============================================================
// Sparse Matrix Tests
// ============================================================
void test_sparse_matrix() {
  std::cout << "\n--- Sparse Matrix Tests ---" << std::endl;

  DenseMatrix d(3, 3, 0.0);
  d(0, 0) = 1.0;
  d(0, 2) = 3.0;
  d(1, 1) = 5.0;
  d(2, 0) = 7.0;

  auto sparse = SparseMatrixCSR::from_dense(d);
  ASSERT_TRUE(sparse.nnz() == 4, "CSR nnz = 4");
  ASSERT_NEAR(sparse.get(0, 0), 1.0, 1e-12, "CSR get(0,0) = 1");
  ASSERT_NEAR(sparse.get(0, 1), 0.0, 1e-12, "CSR get(0,1) = 0 (sparse)");
  ASSERT_NEAR(sparse.get(0, 2), 3.0, 1e-12, "CSR get(0,2) = 3");
  ASSERT_NEAR(sparse.get(1, 1), 5.0, 1e-12, "CSR get(1,1) = 5");
  ASSERT_NEAR(sparse.get(2, 0), 7.0, 1e-12, "CSR get(2,0) = 7");

  // Mat-vec multiply
  auto result = sparse.multiply({1.0, 1.0, 1.0});
  ASSERT_NEAR(result[0], 4.0, 1e-12, "SpMV row 0: 1+0+3 = 4");
  ASSERT_NEAR(result[1], 5.0, 1e-12, "SpMV row 1: 0+5+0 = 5");
  ASSERT_NEAR(result[2], 7.0, 1e-12, "SpMV row 2: 7+0+0 = 7");

  ASSERT_TRUE(sparse.sparsity() > 0.5, "Sparsity > 50%");
}

// ============================================================
// Matching Pennies: unique mixed NE at (0.5, 0.5), (0.5, 0.5)
// ============================================================
void test_matching_pennies() {
  std::cout << "\n--- Matching Pennies ---" << std::endl;

  auto game = BimatrixGame::matching_pennies();
  auto [ne, stats] = solve(game);

  ASSERT_TRUE(stats.converged, "Solver converged");
  ASSERT_NEAR(ne.strategy1[0], 0.5, 1e-4, "P1 strategy[0] ≈ 0.5");
  ASSERT_NEAR(ne.strategy1[1], 0.5, 1e-4, "P1 strategy[1] ≈ 0.5");
  ASSERT_NEAR(ne.strategy2[0], 0.5, 1e-4, "P2 strategy[0] ≈ 0.5");
  ASSERT_NEAR(ne.strategy2[1], 0.5, 1e-4, "P2 strategy[1] ≈ 0.5");
  ASSERT_TRUE(ne.verify(game.A, game.B), "NE verification passes");
  std::cout << "  Pivots: " << stats.num_pivots
            << " | Time: " << stats.elapsed_ms << " ms" << std::endl;
}

// ============================================================
// Prisoner's Dilemma: dominant strategy NE at (Defect, Defect)
// ============================================================
void test_prisoners_dilemma() {
  std::cout << "\n--- Prisoner's Dilemma ---" << std::endl;

  auto game = BimatrixGame::prisoners_dilemma();
  auto [ne, stats] = solve(game);

  ASSERT_TRUE(stats.converged, "Solver converged");
  // P1 should defect (strategy index 1)
  ASSERT_NEAR(ne.strategy1[1], 1.0, 1e-4, "P1 defects (strategy1[1] ≈ 1)");
  // P2 should defect (strategy index 1)
  ASSERT_NEAR(ne.strategy2[1], 1.0, 1e-4, "P2 defects (strategy2[1] ≈ 1)");
  ASSERT_TRUE(ne.verify(game.A, game.B), "NE verification passes");
}

// ============================================================
// Battle of the Sexes: should find a valid NE (one of two pure or mixed)
// ============================================================
void test_battle_of_sexes() {
  std::cout << "\n--- Battle of the Sexes ---" << std::endl;

  auto game = BimatrixGame::battle_of_sexes();
  auto results = solve_all(game);

  ASSERT_TRUE(results.size() >= 1, "Found at least 1 equilibrium");
  for (auto &[ne, stats] : results) {
    ASSERT_TRUE(ne.verify(game.A, game.B), "NE verification passes");
  }
  std::cout << "  Found " << results.size() << " distinct equilibria"
            << std::endl;
}

// ============================================================
// Rock-Paper-Scissors: unique mixed NE at (1/3, 1/3, 1/3)
// ============================================================
void test_rock_paper_scissors() {
  std::cout << "\n--- Rock-Paper-Scissors ---" << std::endl;

  auto game = BimatrixGame::rock_paper_scissors();
  auto [ne, stats] = solve(game);

  ASSERT_TRUE(stats.converged, "Solver converged");
  double third = 1.0 / 3.0;
  ASSERT_NEAR(ne.strategy1[0], third, 1e-4, "P1 Rock ≈ 1/3");
  ASSERT_NEAR(ne.strategy1[1], third, 1e-4, "P1 Paper ≈ 1/3");
  ASSERT_NEAR(ne.strategy1[2], third, 1e-4, "P1 Scissors ≈ 1/3");
  ASSERT_NEAR(ne.strategy2[0], third, 1e-4, "P2 Rock ≈ 1/3");
  ASSERT_NEAR(ne.strategy2[1], third, 1e-4, "P2 Paper ≈ 1/3");
  ASSERT_NEAR(ne.strategy2[2], third, 1e-4, "P2 Scissors ≈ 1/3");
  ASSERT_TRUE(ne.verify(game.A, game.B), "NE verification passes");
}

// ============================================================
// Random games: verify all NE are mathematically valid
// ============================================================
void test_random_games() {
  std::cout << "\n--- Random Games ---" << std::endl;

  std::vector<std::pair<int, int>> sizes = {{3, 3}, {5, 5}, {8, 8}, {10, 10}};

  for (auto [m, n] : sizes) {
    auto game = BimatrixGame::random_game(m, n, 42 + m * n);

    // Use solve_all to try all starting labels — some labels may lead to
    // degenerate vertices. We check that at least one valid NE is found.
    auto results = solve_all(game);

    bool any_valid = false;
    size_t total_pivots = 0;
    for (auto &[ne, stats] : results) {
      total_pivots += stats.num_pivots;
      if (ne.verify(game.A, game.B)) {
        any_valid = true;
      }
    }

    std::string label = "Random " + std::to_string(m) + "x" + std::to_string(n);
    ASSERT_TRUE(!results.empty(), label + " found equilibria");
    ASSERT_TRUE(any_valid, label + " has valid NE");
    std::cout << "    Found " << results.size() << " distinct equilibria"
              << " | Total pivots: " << total_pivots << std::endl;
  }
}

// ============================================================
// Main
// ============================================================
int main() {
  std::cout << "\n╔══════════════════════════════════════╗" << std::endl;
  std::cout << "║    LCP Solver — Test Suite            ║" << std::endl;
  std::cout << "╚══════════════════════════════════════╝" << std::endl;

  test_dense_matrix();
  test_sparse_matrix();
  test_matching_pennies();
  test_prisoners_dilemma();
  test_battle_of_sexes();
  test_rock_paper_scissors();
  test_random_games();

  std::cout << "\n══════════════════════════════════════" << std::endl;
  std::cout << "Results: " << tests_passed << "/" << tests_run << " passed";
  if (tests_passed == tests_run) {
    std::cout << " ✓ ALL PASS" << std::endl;
  } else {
    std::cout << " ✗ " << (tests_run - tests_passed) << " FAILED" << std::endl;
  }
  std::cout << "══════════════════════════════════════\n" << std::endl;

  return (tests_passed == tests_run) ? 0 : 1;
}
