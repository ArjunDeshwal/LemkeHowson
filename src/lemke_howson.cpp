#include "lemke_howson.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>

namespace lcp {

/// Build the two tableaux for the Lemke-Howson algorithm.
///
/// Player 1's tableau (m rows):
///   Basic: s_1..s_m (slack vars, labels 1..m)
///   Non-basic: y_1..y_n (P2's strategies, labels m+1..m+n)
///   Equations: s_i + sum_j B'(i,j)*y_j = 1
///
/// Player 2's tableau (n rows):
///   Basic: r_1..r_n (slack vars, labels m+1..m+n)
///   Non-basic: x_1..x_m (P1's strategies, labels 1..m)
///   Equations: r_j + sum_i A'(i,j)*x_i = 1
///
/// Labels 1..m belong to Player 1, labels m+1..m+n to Player 2.
static std::pair<Tableau, Tableau> build_tableaux(const DenseMatrix &A_shifted,
                                                  const DenseMatrix &B_shifted,
                                                  size_t m, size_t n) {
  // Tableau 1 (Player 1): m rows, n+1 cols (n non-basic vars + RHS)
  // Best-response condition for P1: A*y ≤ 1 (use A_shifted)
  // r_i + Σ_j A'(i,j) * y_j = 1, slack r_i (label i) is basic
  DenseMatrix mat1(m, n + 1);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      mat1(i, j) = A_shifted(i, j);
    }
    mat1(i, n) = 1.0;
  }
  std::vector<int> basic1(m), nonbasic1(n);
  for (size_t i = 0; i < m; ++i)
    basic1[i] = static_cast<int>(i + 1);
  for (size_t j = 0; j < n; ++j)
    nonbasic1[j] = static_cast<int>(m + j + 1);

  // Tableau 2 (Player 2): n rows, m+1 cols (m non-basic vars + RHS)
  // Best-response condition for P2: B^T*x ≤ 1 (use B_shifted transposed)
  // s_j + Σ_i B'(i,j) * x_i = 1, slack s_j (label m+j) is basic
  DenseMatrix mat2(n, m + 1);
  for (size_t j = 0; j < n; ++j) {
    for (size_t i = 0; i < m; ++i) {
      mat2(j, i) = B_shifted(i, j); // B^T: row j, col i = B(i, j)
    }
    mat2(j, m) = 1.0;
  }
  std::vector<int> basic2(n), nonbasic2(m);
  for (size_t j = 0; j < n; ++j)
    basic2[j] = static_cast<int>(m + j + 1);
  for (size_t i = 0; i < m; ++i)
    nonbasic2[i] = static_cast<int>(i + 1);

  return {Tableau(std::move(mat1), std::move(basic1), std::move(nonbasic1)),
          Tableau(std::move(mat2), std::move(basic2), std::move(nonbasic2))};
}

/// Recover Nash equilibrium from the final tableaux.
static NashEquilibrium recover_equilibrium(const Tableau &tab1,
                                           const Tableau &tab2,
                                           const DenseMatrix &A_orig,
                                           const DenseMatrix &B_orig, size_t m,
                                           size_t n) {
  NashEquilibrium ne;
  ne.strategy1.resize(m, 0.0);
  ne.strategy2.resize(n, 0.0);

  // P2's strategy (y_j) from tableau 1's basic vars
  for (size_t j = 0; j < n; ++j) {
    int label = static_cast<int>(m + j + 1);
    for (size_t r = 0; r < tab1.num_rows(); ++r) {
      if (tab1.get_basic_var(r) == label) {
        ne.strategy2[j] = std::max(0.0, tab1.get_rhs(r));
        break;
      }
    }
  }

  // P1's strategy (x_i) from tableau 2's basic vars
  for (size_t i = 0; i < m; ++i) {
    int label = static_cast<int>(i + 1);
    for (size_t r = 0; r < tab2.num_rows(); ++r) {
      if (tab2.get_basic_var(r) == label) {
        ne.strategy1[i] = std::max(0.0, tab2.get_rhs(r));
        break;
      }
    }
  }

  // Normalize to probability distributions
  double sum1 = std::accumulate(ne.strategy1.begin(), ne.strategy1.end(), 0.0);
  double sum2 = std::accumulate(ne.strategy2.begin(), ne.strategy2.end(), 0.0);

  if (sum1 > EPS) {
    for (double &p : ne.strategy1)
      p /= sum1;
  } else {
    std::fill(ne.strategy1.begin(), ne.strategy1.end(), 1.0 / m);
  }
  if (sum2 > EPS) {
    for (double &p : ne.strategy2)
      p /= sum2;
  } else {
    std::fill(ne.strategy2.begin(), ne.strategy2.end(), 1.0 / n);
  }

  // Compute expected payoffs
  ne.expected_payoff1 = 0.0;
  ne.expected_payoff2 = 0.0;
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      ne.expected_payoff1 += ne.strategy1[i] * A_orig(i, j) * ne.strategy2[j];
      ne.expected_payoff2 += ne.strategy1[i] * B_orig(i, j) * ne.strategy2[j];
    }
  }

  return ne;
}

/// Determine the "home" tableau for a label.
/// Labels 1..m are initially basic in tableau 1 (Player 1).
/// Labels m+1..m+n are initially basic in tableau 2 (Player 2).
/// A label's home is where its slack/own variable starts.
static int home_tableau(int label, size_t m) {
  return (label >= 1 && label <= static_cast<int>(m)) ? 1 : 2;
}

std::pair<NashEquilibrium, SolverStats> solve(const BimatrixGame &game,
                                              const SolverConfig &config) {
  auto start_time = std::chrono::high_resolution_clock::now();
  SolverStats stats;
  size_t m = game.m();
  size_t n = game.n();

  if (m == 0 || n == 0) {
    throw std::invalid_argument(
        "Game must have at least one strategy per player");
  }

  // Step 1: Shift payoffs to be strictly positive
  double min_val = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j)
      min_val = std::min(min_val, std::min(game.A(i, j), game.B(i, j)));

  double shift = (min_val <= 0) ? (-min_val + 1.0) : 0.0;

  DenseMatrix A_shifted(m, n), B_shifted(m, n);
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
      A_shifted(i, j) = game.A(i, j) + shift;
      B_shifted(i, j) = game.B(i, j) + shift;
    }

  // Step 2: Build tableaux
  auto [tab1, tab2] = build_tableaux(A_shifted, B_shifted, m, n);

  if (config.verbose) {
    std::cout << "\n=== Initial Tableaux ===" << std::endl;
    std::cout << "Player 1 Tableau:" << std::endl;
    tab1.print();
    std::cout << "Player 2 Tableau:" << std::endl;
    tab2.print();
  }

  // Step 3: Lemke-Howson pivoting
  int dropping_label = config.dropping_label;
  if (dropping_label < 1 || dropping_label > static_cast<int>(m + n))
    dropping_label = 1;

  // In the Lemke-Howson algorithm:
  //
  // Initially, both tableaux form a "completely labeled" pair because:
  //   Tab1 basic labels = {1..m}, Tab2 basic labels = {m+1..m+n}
  //   Combined = {1..m+n} = all labels.
  //
  // When we "drop" label k:
  //   - We remove it from its home tableau (where it's basic)
  //   - That label enters the OTHER tableau as a non-basic → basic variable
  //   - Some other label leaves that other tableau
  //   - If that leaving label = k, we're done (found new NE)
  //   - Otherwise, the leaving label must now enter the FIRST tableau
  //
  // The rule is: the duplicate label is always "resolved" by pivoting it
  // into the tableau where it appears as a NON-BASIC variable.
  //
  // At initialization:
  //   Labels 1..m: basic in tab1, non-basic in tab2
  //   Labels m+1..m+n: non-basic in tab1, basic in tab2
  //
  // So initially:
  //   To drop label k ∈ {1..m}: it's basic in tab1 → look in tab2 (non-basic
  //   there) To drop label k ∈ {m+1..m+n}: it's basic in tab2 → look in tab1
  //   (non-basic there)
  //
  // After each pivot step, the leaving label l was in tableau T.
  // After the pivot, l is now non-basic in T (it left the basis).
  // But l might also still be non-basic in the other tableau.
  // We always go to the OPPOSITE tableau from where l just left.

  // Which tableau to pivot in: start with the "away" tableau for the dropping
  // label
  int last_pivoted_tab = home_tableau(dropping_label, m);
  // We start by entering the dropping label into the OTHER tableau
  int current_label = dropping_label;

  for (size_t iter = 0; iter < config.max_iterations; ++iter) {
    // The current label needs to be pivoted into the OPPOSITE tableau
    // from where it was last seen / just left
    int target_tab = (last_pivoted_tab == 1) ? 2 : 1;
    Tableau &active_tab = (target_tab == 1) ? tab1 : tab2;

    // Find column for current label
    auto col_opt = active_tab.find_column_for_label(current_label);
    if (!col_opt.has_value()) {
      // If not found in target, try the other one
      target_tab = last_pivoted_tab;
      Tableau &fallback_tab = (target_tab == 1) ? tab1 : tab2;
      col_opt = fallback_tab.find_column_for_label(current_label);
      if (!col_opt.has_value()) {
        throw std::runtime_error(
            "Label " + std::to_string(current_label) +
            " not found as non-basic in either tableau at iter " +
            std::to_string(iter));
      }
      active_tab = fallback_tab;
    }

    size_t pivot_col = *col_opt;

    auto row_opt = active_tab.find_pivot_row(pivot_col);
    if (!row_opt.has_value()) {
      throw std::runtime_error("Unbounded: no valid pivot row for label " +
                               std::to_string(current_label));
    }
    size_t pivot_row = *row_opt;
    int leaving_label = active_tab.get_basic_var(pivot_row);

    if (config.verbose) {
      std::cout << "\n--- Pivot " << (iter + 1) << " ---" << std::endl;
      std::cout << "  Tableau: Player " << target_tab << std::endl;
      std::cout << "  Entering label: " << current_label << " (col "
                << pivot_col << ")" << std::endl;
      std::cout << "  Leaving label:  " << leaving_label << " (row "
                << pivot_row << ")" << std::endl;
    }

    active_tab.pivot(pivot_row, pivot_col);
    stats.num_pivots++;

    if (config.verbose) {
      std::cout << "  After pivot:" << std::endl;
      active_tab.print();
    }

    if (leaving_label == dropping_label) {
      stats.converged = true;
      break;
    }

    // The leaving label is now non-basic in target_tab.
    // Next iteration: enter it into the OTHER tableau.
    last_pivoted_tab = target_tab;
    current_label = leaving_label;
  }

  if (!stats.converged) {
    throw std::runtime_error("Lemke-Howson did not converge within " +
                             std::to_string(config.max_iterations) +
                             " iterations");
  }

  // Step 4: Recover Nash equilibrium
  NashEquilibrium ne = recover_equilibrium(tab1, tab2, game.A, game.B, m, n);

  auto end_time = std::chrono::high_resolution_clock::now();
  stats.elapsed_ms =
      std::chrono::duration<double, std::milli>(end_time - start_time).count();

  return {ne, stats};
}

std::vector<std::pair<NashEquilibrium, SolverStats>>
solve_all(const BimatrixGame &game, const SolverConfig &config) {
  std::vector<std::pair<NashEquilibrium, SolverStats>> results;

  size_t total_labels = game.m() + game.n();
  for (size_t k = 1; k <= total_labels; ++k) {
    SolverConfig cfg = config;
    cfg.dropping_label = static_cast<int>(k);
    cfg.verbose = false;

    try {
      auto result = solve(game, cfg);

      bool is_duplicate = false;
      for (const auto &[existing_ne, _] : results) {
        bool same = true;
        for (size_t i = 0; i < result.first.strategy1.size() && same; ++i)
          if (std::fabs(result.first.strategy1[i] - existing_ne.strategy1[i]) >
              1e-4)
            same = false;
        for (size_t j = 0; j < result.first.strategy2.size() && same; ++j)
          if (std::fabs(result.first.strategy2[j] - existing_ne.strategy2[j]) >
              1e-4)
            same = false;
        if (same) {
          is_duplicate = true;
          break;
        }
      }
      if (!is_duplicate)
        results.push_back(std::move(result));
    } catch (const std::exception &e) {
      if (config.verbose)
        std::cerr << "  Label " << k << " failed: " << e.what() << std::endl;
    }
  }

  return results;
}

} // namespace lcp
