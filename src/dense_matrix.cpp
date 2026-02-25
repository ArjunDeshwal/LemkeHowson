#include "dense_matrix.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>

namespace lcp {

DenseMatrix::DenseMatrix(size_t rows, size_t cols, double init_val)
    : rows_(rows), cols_(cols), data_(rows * cols, init_val) {}

double &DenseMatrix::operator()(size_t i, size_t j) {
  return data_[i * cols_ + j];
}

double DenseMatrix::operator()(size_t i, size_t j) const {
  return data_[i * cols_ + j];
}

void DenseMatrix::scale_row(size_t row, double factor) {
  // Direct pointer arithmetic for cache efficiency on contiguous memory
  double *row_start = data_.data() + row * cols_;
  for (size_t j = 0; j < cols_; ++j) {
    row_start[j] *= factor;
  }
}

void DenseMatrix::add_scaled_row(size_t dst, size_t src, double factor) {
  double *dst_start = data_.data() + dst * cols_;
  const double *src_start = data_.data() + src * cols_;
  for (size_t j = 0; j < cols_; ++j) {
    dst_start[j] += factor * src_start[j];
  }
}

void DenseMatrix::swap_rows(size_t r1, size_t r2) {
  if (r1 == r2)
    return;
  double *row1 = data_.data() + r1 * cols_;
  double *row2 = data_.data() + r2 * cols_;
  for (size_t j = 0; j < cols_; ++j) {
    std::swap(row1[j], row2[j]);
  }
}

std::vector<double> DenseMatrix::get_column(size_t col) const {
  std::vector<double> result(rows_);
  for (size_t i = 0; i < rows_; ++i) {
    result[i] = data_[i * cols_ + col];
  }
  return result;
}

void DenseMatrix::print(std::ostream &os, int precision) const {
  os << std::fixed << std::setprecision(precision);
  for (size_t i = 0; i < rows_; ++i) {
    os << "  [";
    for (size_t j = 0; j < cols_; ++j) {
      if (j > 0)
        os << ", ";
      os << std::setw(precision + 4) << data_[i * cols_ + j];
    }
    os << " ]" << std::endl;
  }
}

DenseMatrix DenseMatrix::identity(size_t n) {
  DenseMatrix I(n, n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    I(i, i) = 1.0;
  }
  return I;
}

} // namespace lcp
