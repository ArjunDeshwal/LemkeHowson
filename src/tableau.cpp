#include "tableau.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace lcp {

Tableau::Tableau(DenseMatrix matrix, std::vector<int> basic_vars,
                 std::vector<int> non_basic_vars)
    : matrix_(std::move(matrix)), basic_vars_(std::move(basic_vars)),
      non_basic_vars_(std::move(non_basic_vars)) {}

void Tableau::pivot(size_t row, size_t col) {
  size_t nrows = matrix_.rows();
  size_t ncols = matrix_.cols();

  // Step 1: Scale the pivot row so the pivot element becomes 1.0
  double pivot_elem = matrix_(row, col);
  if (std::fabs(pivot_elem) < EPS) {
    throw std::runtime_error("Tableau::pivot: pivot element is zero");
  }
  matrix_.scale_row(row, 1.0 / pivot_elem);

  // Step 2: Eliminate the pivot column in all other rows
  // This is full Gauss-Jordan elimination
  for (size_t i = 0; i < nrows; ++i) {
    if (i == row)
      continue;
    double factor = -matrix_(i, col);
    if (std::fabs(factor) > EPS) {
      matrix_.add_scaled_row(i, row, factor);
    }
  }

  // Step 3: Swap labels — the entering non-basic var becomes basic and vice
  // versa
  std::swap(basic_vars_[row], non_basic_vars_[col]);
}

std::optional<size_t> Tableau::find_pivot_row(size_t col) const {
  size_t nrows = matrix_.rows();
  size_t rhs_col = matrix_.cols() - 1; // Last column is RHS

  // Minimum ratio test with lexicographic tie-breaking for degeneracy
  std::optional<size_t> best_row;
  double best_ratio = std::numeric_limits<double>::infinity();

  for (size_t i = 0; i < nrows; ++i) {
    double coeff = matrix_(i, col);
    // Only consider rows where the coefficient is strictly positive
    if (coeff > EPS) {
      double ratio = matrix_(i, rhs_col) / coeff;
      if (ratio < best_ratio - EPS) {
        best_ratio = ratio;
        best_row = i;
      } else if (std::fabs(ratio - best_ratio) < EPS) {
        // Lexicographic tie-breaking: compare by earlier columns
        // This handles degeneracy and prevents cycling
        if (best_row.has_value()) {
          for (size_t j = 0; j < matrix_.cols() - 1; ++j) {
            if (j == col)
              continue;
            double ratio_i = matrix_(i, j) / coeff;
            double ratio_best = matrix_(*best_row, j) / matrix_(*best_row, col);
            if (ratio_i < ratio_best - EPS) {
              best_row = i;
              break;
            } else if (ratio_i > ratio_best + EPS) {
              break;
            }
          }
        }
      }
    }
  }

  return best_row;
}

std::optional<size_t> Tableau::find_column_for_label(int label) const {
  for (size_t j = 0; j < non_basic_vars_.size(); ++j) {
    if (non_basic_vars_[j] == label)
      return j;
  }
  return std::nullopt;
}

std::set<int> Tableau::get_basis_labels() const {
  return std::set<int>(basic_vars_.begin(), basic_vars_.end());
}

std::set<int> Tableau::get_binding_labels() const {
  std::set<int> labels;
  size_t rhs_col = matrix_.cols() - 1;
  for (size_t i = 0; i < basic_vars_.size(); ++i) {
    if (std::fabs(matrix_(i, rhs_col)) < EPS) {
      labels.insert(basic_vars_[i]);
    }
  }
  return labels;
}

std::set<int> Tableau::get_non_basic_labels() const {
  return std::set<int>(non_basic_vars_.begin(), non_basic_vars_.end());
}

double Tableau::get_rhs(size_t row) const {
  return matrix_(row, matrix_.cols() - 1);
}

int Tableau::get_basic_var(size_t row) const { return basic_vars_[row]; }

int Tableau::get_non_basic_var(size_t col) const {
  return non_basic_vars_[col];
}

double Tableau::get_basic_value(int label) const {
  for (size_t i = 0; i < basic_vars_.size(); ++i) {
    if (basic_vars_[i] == label) {
      return matrix_(i, matrix_.cols() - 1);
    }
  }
  return 0.0; // Not in basis means value is 0
}

void Tableau::print(std::ostream &os) const {
  os << "  Basis: {";
  for (size_t i = 0; i < basic_vars_.size(); ++i) {
    if (i > 0)
      os << ", ";
    os << basic_vars_[i];
  }
  os << "}" << std::endl;
  os << "  Non-basis: {";
  for (size_t j = 0; j < non_basic_vars_.size(); ++j) {
    if (j > 0)
      os << ", ";
    os << non_basic_vars_[j];
  }
  os << "}" << std::endl;

  os << std::fixed << std::setprecision(4);
  os << "       ";
  for (size_t j = 0; j < non_basic_vars_.size(); ++j) {
    os << std::setw(8) << ("x" + std::to_string(non_basic_vars_[j]));
  }
  os << std::setw(8) << "RHS" << std::endl;

  for (size_t i = 0; i < matrix_.rows(); ++i) {
    os << "  x" << std::setw(2) << basic_vars_[i] << ": ";
    for (size_t j = 0; j < matrix_.cols(); ++j) {
      os << std::setw(8) << matrix_(i, j);
    }
    os << std::endl;
  }
}

} // namespace lcp
