#include "lemke_howson.hpp"
#include "sparse_matrix.hpp"
#include <iomanip>
#include <iostream>
#include <string>

using namespace lcp;

static void print_separator() {
  std::cout << "\n" << std::string(70, '=') << "\n" << std::endl;
}

static void solve_and_print(const BimatrixGame &game, bool verbose = false) {
  game.print();
  std::cout << std::endl;

  SolverConfig config;
  config.verbose = verbose;

  // Try all initial labels and collect unique equilibria
  auto results = solve_all(game, config);

  std::cout << "Found " << results.size() << " distinct Nash equilibri"
            << (results.size() == 1 ? "um" : "a") << ":\n"
            << std::endl;

  for (size_t k = 0; k < results.size(); ++k) {
    auto &[ne, stats] = results[k];
    std::cout << "  Equilibrium " << (k + 1) << ":" << std::endl;
    ne.print();
    std::cout << "  Pivots: " << stats.num_pivots << " | Time: " << std::fixed
              << std::setprecision(3) << stats.elapsed_ms << " ms" << std::endl;

    bool valid = ne.verify(game.A, game.B);
    std::cout << "  Verification: " << (valid ? "✓ VALID" : "✗ INVALID")
              << std::endl;
    std::cout << std::endl;
  }
}

int main(int argc, char *argv[]) {
  bool verbose = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--verbose" || arg == "-v") {
      verbose = true;
    }
    if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: lcp_solver [OPTIONS]\n"
                << "\nOptions:\n"
                << "  -v, --verbose   Show detailed pivot trace\n"
                << "  -h, --help      Show this help message\n"
                << "\nSolves classic 2-player games using the Lemke-Howson "
                   "algorithm.\n";
      return 0;
    }
  }

  std::cout << R"(
 ╔═══════════════════════════════════════════════════════════════════╗
 ║           LEMKE-HOWSON LCP SOLVER — Nash Equilibrium             ║
 ║                Native C++ Implementation                        ║
 ╚═══════════════════════════════════════════════════════════════════╝
)" << std::endl;

  // Solve classic games
  print_separator();
  std::cout << ">>> MATCHING PENNIES (unique mixed NE)" << std::endl;
  solve_and_print(BimatrixGame::matching_pennies(), verbose);

  print_separator();
  std::cout << ">>> PRISONER'S DILEMMA (dominant strategy NE)" << std::endl;
  solve_and_print(BimatrixGame::prisoners_dilemma(), verbose);

  print_separator();
  std::cout << ">>> BATTLE OF THE SEXES (multiple equilibria)" << std::endl;
  solve_and_print(BimatrixGame::battle_of_sexes(), verbose);

  print_separator();
  std::cout << ">>> ROCK-PAPER-SCISSORS (symmetric mixed NE)" << std::endl;
  solve_and_print(BimatrixGame::rock_paper_scissors(), verbose);

  print_separator();
  std::cout << ">>> COORDINATION GAME (pure strategy equilibria)" << std::endl;
  solve_and_print(BimatrixGame::coordination_game(), verbose);

  print_separator();
  std::cout << ">>> RANDOM 5x5 GAME" << std::endl;
  solve_and_print(BimatrixGame::random_game(5, 5, 42), verbose);

  print_separator();
  std::cout << ">>> RANDOM 10x10 GAME" << std::endl;
  solve_and_print(BimatrixGame::random_game(10, 10, 123), verbose);

  // Demo: CSR sparse matrix from a dense matrix
  print_separator();
  std::cout << ">>> SPARSE MATRIX DEMO" << std::endl;
  DenseMatrix demo(4, 4, 0.0);
  demo(0, 0) = 1.0;
  demo(0, 2) = 3.0;
  demo(1, 1) = 2.0;
  demo(2, 0) = 4.0;
  demo(2, 3) = 5.0;
  demo(3, 3) = 6.0;
  std::cout << "Dense matrix:" << std::endl;
  demo.print();
  auto sparse = SparseMatrixCSR::from_dense(demo);
  std::cout << "\nCSR representation:" << std::endl;
  sparse.print();

  std::cout << "\nSparse mat-vec multiply [1, 1, 1, 1]:" << std::endl;
  auto result = sparse.multiply({1.0, 1.0, 1.0, 1.0});
  std::cout << "  Result: [";
  for (size_t i = 0; i < result.size(); ++i) {
    if (i > 0)
      std::cout << ", ";
    std::cout << result[i];
  }
  std::cout << "]" << std::endl;

  print_separator();
  std::cout << "All games solved successfully!" << std::endl;

  return 0;
}
