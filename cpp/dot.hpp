// Sums of products, worked out exactly and rounded once. This is what most of the
// work with matrices comes down to.
#pragma once

#include <vector>

#include "number.hpp"

namespace ash {

// Real numbers next to each other in memory, ready for sums of products.
class Strip {
public:
    // width: how many limbs a number may have to get its place in the block. The
    // others keep a copy of their own.
    void reset(std::size_t count, std::size_t width);
    void set(std::size_t i, const Real& x);     // each i once, after reset

    bool only_zeros() const { return empty_; }

private:
    friend class SumOfProducts;

    struct Item {
        const limb* at = nullptr;
        long long k = 0, top = 0;
        std::size_t n = 0;                      // 0 for the number 0
        limb sign = 0;                          // all bits set if negative
    };
    bool line_up(std::size_t i, const Real& x);

    std::vector<Item> items_;
    std::vector<limb> block_;                   // width_ limbs for each number, all as multiples of BASE**k_
    std::vector<std::vector<limb>> long_;
    std::size_t width_ = 0, used_ = 0;          // used_: how many limbs of those are ever needed
    long long k_ = 0;
    bool even_ = true, empty_ = true;           // even_: is everything in the block, with the same k_?
};

// Complex numbers in the same way.
struct Strips {
    Strip re, im;

    void reset(std::size_t count, std::size_t width) {
        re.reset(count, width);
        im.reset(count, width);
    }
    void set(std::size_t i, const Complex& z) {
        re.set(i, z.re);
        im.set(i, z.im);
    }
};

inline std::size_t strip_width(long long p) { return limbs_for(p) + 2; }

// first +- x[xs] y[ys] +- x[xs + 1] y[ys + 1] +- ... with count products. first may be null.
// It is rounded to p digits of the answer or of the largest product, whichever is larger. If everything
// is whole it stays exact. _dot in ashmath/core/matrix.py does the same.
//
// It throws TooFar if the numbers have such different sizes that the exact sum would be very long. Then the
// work should be done step by step.
struct TooFar {};
Complex dot(const Complex* first, const Strips& x, std::size_t xs, const Strips& y, std::size_t ys,
            std::size_t count, bool subtract, long long p);

}  // namespace ash
