#include "dense_matrix.hpp"
#include "lemke_howson.hpp"
#include "sparse_matrix.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace lcp;

/// Benchmark pivot operations on dense matrices
void bench_dense_pivots() {
  std::cout << "\n=== Dense Matrix Pivot Benchmark ===" << std::endl;
  std::cout << std::setw(8) << "Size" << std::setw(12) << "Pivots"
            << std::setw(15) << "Time (ms)" << std::setw(15) << "Pivots/sec"
            << std::endl;
  std::cout << std::string(50, '-') << std::endl;

  std::vector<size_t> sizes = {10, 50, 100, 200, 500};

  for (size_t n : sizes) {
    DenseMatrix mat(n, n + 1);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.1, 10.0);

    // Fill with random positive values
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j <= n; ++j) {
        mat(i, j) = dist(rng);
      }
    }

    // Prepare basic/non-basic labels
    std::vector<int> basic(n), nonbasic(n);
    for (size_t i = 0; i < n; ++i) {
      basic[i] = static_cast<int>(i + 1);
      nonbasic[i] = static_cast<int>(n + i + 1);
    }

    Tableau tab(mat, basic, nonbasic);

    size_t num_pivots = std::min(n * 2, (size_t)500);
    auto start = std::chrono::high_resolution_clock::now();

    for (size_t p = 0; p < num_pivots; ++p) {
      size_t col = p % n;
      auto row_opt = tab.find_pivot_row(col);
      if (row_opt.has_value()) {
        tab.pivot(*row_opt, col);
      }
    }

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed =
        std::chrono::duration<double, std::milli>(end - start).count();
    double rate = num_pivots / (elapsed / 1000.0);

    std::cout << std::setw(8) << n << std::setw(12) << num_pivots
              << std::setw(15) << std::fixed << std::setprecision(2) << elapsed
              << std::setw(15) << std::fixed << std::setprecision(0) << rate
              << std::endl;
  }
}

/// Benchmark CSR sparse matrix operations
void bench_sparse_ops() {
  std::cout << "\n=== Sparse Matrix (CSR) Benchmark ===" << std::endl;
  std::cout << std::setw(8) << "Size" << std::setw(12) << "NNZ" << std::setw(12)
            << "Sparsity" << std::setw(15) << "SpMV (µs)" << std::endl;
  std::cout << std::string(47, '-') << std::endl;

  std::vector<size_t> sizes = {50, 100, 500, 1000};

  for (size_t n : sizes) {
    DenseMatrix dense(n, n, 0.0);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> val_dist(1.0, 10.0);
    std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

    double fill_ratio = 0.1; // 10% non-zeros
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) {
        if (prob_dist(rng) < fill_ratio) {
          dense(i, j) = val_dist(rng);
        }
      }
    }

    auto sparse = SparseMatrixCSR::from_dense(dense);

    std::vector<double> x(n, 1.0);
    size_t iters = 1000;

    auto start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < iters; ++i) {
      auto result = sparse.multiply(x);
    }
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed_us =
        std::chrono::duration<double, std::micro>(end - start).count() / iters;

    std::cout << std::setw(8) << n << std::setw(12) << sparse.nnz()
              << std::setw(12) << std::fixed << std::setprecision(1)
              << sparse.sparsity() * 100 << "%" << std::setw(15) << std::fixed
              << std::setprecision(1) << elapsed_us << std::endl;
  }
}

/// Benchmark end-to-end Nash equilibrium solving for various game sizes
void bench_solver() {
  std::cout << "\n=== End-to-End Solver Benchmark ===" << std::endl;
  std::cout << std::setw(8) << "Size" << std::setw(12) << "Pivots"
            << std::setw(15) << "Time (ms)" << std::setw(12) << "Valid"
            << std::endl;
  std::cout << std::string(47, '-') << std::endl;

  std::vector<size_t> sizes = {2, 5, 10, 20, 50, 100};

  for (size_t n : sizes) {
    auto game = BimatrixGame::random_game(n, n, 42 + n);

    try {
      auto [ne, stats] = solve(game);
      bool valid = ne.verify(game.A, game.B);

      std::cout << std::setw(8) << (std::to_string(n) + "x" + std::to_string(n))
                << std::setw(12) << stats.num_pivots << std::setw(15)
                << std::fixed << std::setprecision(3) << stats.elapsed_ms
                << std::setw(12) << (valid ? "✓" : "✗") << std::endl;
    } catch (const std::exception &e) {
      std::cout << std::setw(8) << (std::to_string(n) + "x" + std::to_string(n))
                << "  ERROR: " << e.what() << std::endl;
    }
  }
}

int main() {
  std::cout << "\n╔══════════════════════════════════════════════╗"
            << std::endl;
  std::cout << "║  LCP Solver — Performance Benchmarks         ║" << std::endl;
  std::cout << "╚══════════════════════════════════════════════╝" << std::endl;

  bench_dense_pivots();
  bench_sparse_ops();
  bench_solver();

  std::cout << "\nBenchmark complete." << std::endl;
  return 0;
}
