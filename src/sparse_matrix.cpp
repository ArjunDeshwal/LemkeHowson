#include "sparse_matrix.hpp"
#include "dense_matrix.hpp"
#include <cmath>
#include <iomanip>
#include <stdexcept>

namespace lcp {

SparseMatrixCSR::SparseMatrixCSR(size_t rows, size_t cols)
    : rows_(rows), cols_(cols), row_ptrs_(rows + 1, 0) {}

SparseMatrixCSR SparseMatrixCSR::from_dense(const DenseMatrix &dense,
                                            double eps) {
  SparseMatrixCSR sparse(dense.rows(), dense.cols());

  sparse.values_.clear();
  sparse.col_indices_.clear();
  sparse.row_ptrs_.resize(dense.rows() + 1);

  size_t nnz = 0;
  for (size_t i = 0; i < dense.rows(); ++i) {
    sparse.row_ptrs_[i] = nnz;
    for (size_t j = 0; j < dense.cols(); ++j) {
      double val = dense(i, j);
      if (std::fabs(val) > eps) {
        sparse.values_.push_back(val);
        sparse.col_indices_.push_back(j);
        ++nnz;
      }
    }
  }
  sparse.row_ptrs_[dense.rows()] = nnz; // sentinel

  return sparse;
}

std::vector<double>
SparseMatrixCSR::multiply(const std::vector<double> &x) const {
  if (x.size() != cols_) {
    throw std::invalid_argument(
        "SparseMatrixCSR::multiply: dimension mismatch");
  }
  std::vector<double> result(rows_, 0.0);
  for (size_t i = 0; i < rows_; ++i) {
    double sum = 0.0;
    for (size_t k = row_ptrs_[i]; k < row_ptrs_[i + 1]; ++k) {
      sum += values_[k] * x[col_indices_[k]];
    }
    result[i] = sum;
  }
  return result;
}

double SparseMatrixCSR::sparsity() const {
  if (rows_ == 0 || cols_ == 0)
    return 1.0;
  return 1.0 - static_cast<double>(values_.size()) / (rows_ * cols_);
}

double SparseMatrixCSR::get(size_t i, size_t j) const {
  for (size_t k = row_ptrs_[i]; k < row_ptrs_[i + 1]; ++k) {
    if (col_indices_[k] == j)
      return values_[k];
    if (col_indices_[k] > j)
      break; // CSR is sorted by column
  }
  return 0.0;
}

void SparseMatrixCSR::print(std::ostream &os) const {
  os << "SparseMatrixCSR(" << rows_ << "x" << cols_
     << ", nnz=" << values_.size() << ", sparsity=" << std::fixed
     << std::setprecision(1) << sparsity() * 100 << "%)" << std::endl;
  os << "  values:      [";
  for (size_t i = 0; i < values_.size(); ++i) {
    if (i > 0)
      os << ", ";
    os << values_[i];
  }
  os << "]" << std::endl;
  os << "  col_indices: [";
  for (size_t i = 0; i < col_indices_.size(); ++i) {
    if (i > 0)
      os << ", ";
    os << col_indices_[i];
  }
  os << "]" << std::endl;
  os << "  row_ptrs:    [";
  for (size_t i = 0; i < row_ptrs_.size(); ++i) {
    if (i > 0)
      os << ", ";
    os << row_ptrs_[i];
  }
  os << "]" << std::endl;
}

} // namespace lcp
