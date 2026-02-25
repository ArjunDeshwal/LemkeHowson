#pragma once
#include <cstddef>
#include <iostream>
#include <vector>

namespace lcp {

class DenseMatrix;

/// Compressed Sparse Row (CSR) matrix representation.
///
/// Three arrays:
///   - values_:      non-zero values, packed row by row
///   - col_indices_: column index for each non-zero value
///   - row_ptrs_:    row_ptrs_[i] = start index in values_ for row i
///                   row_ptrs_[rows] = total number of non-zeros (sentinel)
///
/// Memory usage: O(nnz) instead of O(rows * cols) for sparse matrices.
class SparseMatrixCSR {
public:
  SparseMatrixCSR() : rows_(0), cols_(0) {}
  SparseMatrixCSR(size_t rows, size_t cols);

  // Convert from dense matrix (values below eps_threshold treated as zero)
  static SparseMatrixCSR from_dense(const DenseMatrix &dense,
                                    double eps = 1e-12);

  // Sparse matrix-vector multiply: result = A * x
  std::vector<double> multiply(const std::vector<double> &x) const;

  // Access
  size_t rows() const { return rows_; }
  size_t cols() const { return cols_; }
  size_t nnz() const { return values_.size(); }
  double sparsity() const; // fraction of zeros

  // Get element (slow — for verification only, O(nnz_in_row))
  double get(size_t i, size_t j) const;

  // Pretty print
  void print(std::ostream &os = std::cout) const;

private:
  size_t rows_;
  size_t cols_;
  std::vector<double> values_;
  std::vector<size_t> col_indices_;
  std::vector<size_t> row_ptrs_;
};

} // namespace lcp
