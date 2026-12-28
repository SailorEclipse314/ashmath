// Matrices of ordinary 16-digit floats, for speed.
#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace ash {

class Floats {
public:
    Floats(std::size_t rows, std::size_t columns, bool complex = false);

    std::size_t rows, columns;
    std::vector<double> re, im;   // row by row; im is empty if all are real

    bool is_real() const { return im.empty(); }
    void make_complex() { im.resize(re.size()); }
    std::complex<double> at(std::size_t i, std::size_t j) const {
        std::size_t k = i * columns + j;
        return {re[k], im.empty() ? 0 : im[k]};
    }

    Floats transpose(bool conjugate) const;
    Floats scaled(std::complex<double> factor) const;
};

Floats add(const Floats& a, const Floats& b, double sign);   // a + sign * b
Floats multiply(const Floats& a, const Floats& b);
Floats solve(const Floats& a, const Floats& b);              // DivideByZero if singular

struct Scaled {   // fraction * 2**exponent, which may be too large for a float
    std::complex<double> fraction = 0;
    long exponent = 0;
};
Scaled determinant(const Floats& a);

struct Eigenvalues {
    std::vector<std::complex<double>> values;
    // Rows and columns whose block has the other eigenvalues, but numbers of such different sizes
    // that it needs more than 16 digits.
    std::vector<std::vector<std::size_t>> hard;
};
Eigenvalues eigenvalues(const Floats& a);

}  // namespace ash
