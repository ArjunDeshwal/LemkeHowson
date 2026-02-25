#pragma once
#include <cstddef>
#include <vector>
#include <string>
#include <iostream>

namespace lcp {

/// Dense matrix stored in contiguous 1D row-major memory for cache efficiency.
/// Element (i, j) is at index i * cols_ + j in the flat buffer.
class DenseMatrix {
public:
    DenseMatrix() : rows_(0), cols_(0) {}
    DenseMatrix(size_t rows, size_t cols, double init_val = 0.0);

    // Move semantics for zero-copy
    DenseMatrix(DenseMatrix&&) noexcept = default;
    DenseMatrix& operator=(DenseMatrix&&) noexcept = default;
    DenseMatrix(const DenseMatrix&) = default;
    DenseMatrix& operator=(const DenseMatrix&) = default;

    // Element access — row-major: data_[i * cols_ + j]
    double& operator()(size_t i, size_t j);
    double  operator()(size_t i, size_t j) const;

    // Dimensions
    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }

    // Row operations (the bread and butter of pivoting)
    void scale_row(size_t row, double factor);
    void add_scaled_row(size_t dst, size_t src, double factor);  // dst += factor * src
    void swap_rows(size_t r1, size_t r2);

    // Get a column as a vector
    std::vector<double> get_column(size_t col) const;

    // Get the raw data pointer for cache-friendly iteration
    double* data() { return data_.data(); }
    const double* data() const { return data_.data(); }

    // Pretty print
    void print(std::ostream& os = std::cout, int precision = 4) const;

    // Create identity matrix
    static DenseMatrix identity(size_t n);

private:
    size_t rows_;
    size_t cols_;
    std::vector<double> data_;  // contiguous 1D storage
};

} // namespace lcp
