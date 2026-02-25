#pragma once
#include "dense_matrix.hpp"
#include <optional>
#include <set>
#include <vector>

namespace lcp {

/// Numerical tolerance for zero-checks in pivoting.
constexpr double EPS = 1e-10;

/// Tableau for one player in the Lemke-Howson algorithm.
///
/// Structure: The tableau is an augmented matrix [coefficients | RHS]
/// where each row corresponds to a basic variable.
///
/// Labels: Each variable has a label in {1, ..., m+n}.
/// Labels 1..m correspond to Player 1's strategies.
/// Labels (m+1)..(m+n) correspond to Player 2's strategies.
///
/// A vertex is "completely labeled" when the set of labels of basic variables
/// with RHS = 0, combined with non-basic variables, covers {1, ..., m+n}.
class Tableau {
public:
  /// Construct a tableau with the given coefficient matrix and RHS.
  /// basic_vars[i] = label of the basic variable in row i.
  Tableau(DenseMatrix matrix, std::vector<int> basic_vars,
          std::vector<int> non_basic_vars);

  /// Perform a pivot: entering variable at column `col`, leaving from `row`.
  /// This is a full Gauss-Jordan elimination step.
  void pivot(size_t row, size_t col);

  /// Find the pivot row for a given column using the minimum ratio test.
  /// Returns nullopt if no valid pivot exists (unbounded).
  /// Uses lexicographic rule for degeneracy handling.
  std::optional<size_t> find_pivot_row(size_t col) const;

  /// Find which column corresponds to a given label in this tableau.
  /// Returns nullopt if the label is not a non-basic variable here.
  std::optional<size_t> find_column_for_label(int label) const;

  /// Get the set of labels currently in the basis.
  std::set<int> get_basis_labels() const;

  /// Get the labels that are "binding" (basic var with RHS ≈ 0).
  std::set<int> get_binding_labels() const;

  /// Get all non-basic labels.
  std::set<int> get_non_basic_labels() const;

  /// Get the RHS value for a given row.
  double get_rhs(size_t row) const;

  /// Get the basic variable label for a given row.
  int get_basic_var(size_t row) const;

  /// Get the non-basic variable label for a given column.
  int get_non_basic_var(size_t col) const;

  /// Get the value of a basic variable (its RHS value).
  double get_basic_value(int label) const;

  /// Number of rows (constraints).
  size_t num_rows() const { return matrix_.rows(); }

  /// Number of columns (including RHS).
  size_t num_cols() const { return matrix_.cols(); }

  /// Print the tableau state for debugging.
  void print(std::ostream &os = std::cout) const;

private:
  DenseMatrix matrix_;          // The augmented tableau matrix
  std::vector<int> basic_vars_; // basic_vars_[row] = label
  std::vector<int>
      non_basic_vars_; // non_basic_vars_[col] = label (excl. RHS col)
};

} // namespace lcp
