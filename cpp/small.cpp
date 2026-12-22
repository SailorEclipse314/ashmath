// exp, sin and cos for up to 95 digits, where most work happens.
//
// These use binary fixed point in plain arrays. The argument is split as
// i/2**4 + j/2**9 + k/2**14 + r. The function's values at the first three come
// from tables, and r is so small that a short series does the rest.

#include "fixed.hpp"

namespace ash {
namespace {

using word = std::uint64_t;

constexpr int LEVELS = 3, SHIFTS[LEVELS] = {60, 55, 50};   // of the fraction's top word
constexpr int FIRST = 48, OTHERS = 32;                     // table sizes: x < 3, then < 1

// v[W - 1] is the whole part and the rest is the fraction, lowest word first.
template <int W>
struct Binary {
    word v[W] = {};
};

template <int W>
Binary<W> operator*(const Binary<W>& a, const Binary<W>& b) {   // rounds down
    word product[2 * W] = {};
    for (int i = 0; i < W; i++) {
        word carry = 0;
        for (int j = 0; j < W; j++) {
            Wide t = add_wide(add_wide(mul_wide(a.v[i], b.v[j]), product[i + j]), carry);
            product[i + j] = t.lo;
            carry = t.hi;
        }
        product[i + W] = carry;
    }
    Binary<W> r;
    for (int i = 0; i < W; i++) r.v[i] = product[i + W - 1];
    return r;
}

template <int W>
Binary<W> operator+(const Binary<W>& a, const Binary<W>& b) {
    Binary<W> r;
    word carry = 0;
    for (int i = 0; i < W; i++) {
        Wide t = add_wide({0, a.v[i]}, b.v[i]);
        t = add_wide(t, carry);
        r.v[i] = t.lo;
        carry = t.hi;
    }
    return r;
}

template <int W>
Binary<W> operator-(const Binary<W>& a, const Binary<W>& b) {   // a >= b
    Binary<W> r;
    word borrow = 0;
    for (int i = 0; i < W; i++) {
        word x = a.v[i] - b.v[i], y = x - borrow;
        borrow = (a.v[i] < b.v[i]) | (x < borrow);
        r.v[i] = y;
    }
    return r;
}

template <int W>
Binary<W> over(Binary<W> a, const Divisor& d) {
    word rest = 0;
    for (int i = W; i--;) a.v[i] = d.divide({rest, a.v[i]}, rest);
    return a;
}

template <int W>
Binary<W> from_decimal(const BigInt& x, std::size_t n) {   // x / BASE**n
    limb part[8];
    for (std::size_t i = 0; i < n; i++) part[i] = i < x.size() ? x[i] : 0;
    Binary<W> r;
    r.v[W - 1] = x.size() > n ? x[n] : 0;
    for (int w = W - 1; w--;) {   // each time the fraction * 2**64 has the next word on top
        word carry = 0;
        for (std::size_t i = 0; i < n; i++) carry = div_base({part[i], carry}, part[i]);
        r.v[w] = carry;
    }
    return r;
}

template <int W>
BigInt to_decimal(Binary<W> a, std::size_t n) {
    limb out[9];
    out[n] = a.v[W - 1];
    for (std::size_t i = n; i--;) {
        word carry = 0;
        for (int w = 0; w < W - 1; w++) {
            Wide t = add_wide(mul_wide(a.v[w], BASE), carry);
            a.v[w] = t.lo;
            carry = t.hi;
        }
        out[i] = carry;
    }
    return BigInt::from_limbs(out, n + 1);
}

constexpr int LONGEST = 8;
using Entry = Binary<LONGEST>;

struct Tables {
    Entry exp[LEVELS][FIRST], sin[LEVELS][FIRST], cos[LEVELS][FIRST];

    Tables() {
        constexpr std::size_t n = 8;   // limbs, more than an Entry needs
        for (int level = 0; level < LEVELS; level++)
            for (int i = 0; i < (level ? OTHERS : FIRST); i++) {
                limb unit = limb(1) << (64 - SHIFTS[level]);
                BigInt x = BigInt(i).raise_limbs(n).over(unit);
                exp[level][i] = from_decimal<LONGEST>(series_exp(x, n), n);
                if (level == 0 && i >= 16) continue;   // sin and cos are only for x < 1
                SinCos at = series_sin_cos(x, n);
                sin[level][i] = from_decimal<LONGEST>(at.sin, n);
                cos[level][i] = from_decimal<LONGEST>(at.cos, n);
            }
    }
};

const Tables& tables() {
    static const Tables made;
    return made;
}

template <int W>
Binary<W> shorten(const Entry& e) {
    Binary<W> r;
    for (int i = 0; i < W; i++) r.v[i] = e.v[LONGEST - W + i];
    return r;
}

// Take the table indexes off the top of x.
template <int W>
void split(Binary<W>& x, int (&index)[LEVELS]) {
    word top = x.v[W - 2];
    index[0] = (int)(x.v[W - 1] << 4 | top >> SHIFTS[0]);
    index[1] = (int)(top >> SHIFTS[1] & (OTHERS - 1));
    index[2] = (int)(top >> SHIFTS[2] & (OTHERS - 1));
    x.v[W - 1] = 0;
    x.v[W - 2] = top & ((word(1) << SHIFTS[2]) - 1);
}

constexpr word factorial(int n) { return n < 2 ? 1 : (word)n * factorial(n - 1); }

// 20! * (1 - x/((k+1)(k+2)) + ...) / k! and the like: the sum of
// (last! / i!) * x**j for i = last, last - step, ... first, by Horner's rule.
template <int W>
Binary<W> small_series(const Binary<W>& x, int first, int last, int step, bool alternate) {
    Binary<W> total;
    word coefficient = 1;
    total.v[W - 1] = 1;
    for (int i = last; i > first; i -= step) {
        for (int j = 0; j < step; j++) coefficient *= (word)(i - j);
        Binary<W> c;
        c.v[W - 1] = coefficient;
        total = total * x;
        total = alternate ? c - total : c + total;
    }
    return total;
}

const Divisor BY_19(factorial(19)), BY_20(factorial(20));

template <int W>
BigInt exp_with(const BigInt& x, std::size_t n) {
    Binary<W> r = from_decimal<W>(x, n);
    int index[LEVELS];
    split(r, index);
    Binary<W> total = over(small_series(r, 0, 20, 1, false), BY_20);
    for (int level = LEVELS; level--;)
        if (index[level]) total = total * shorten<W>(tables().exp[level][index[level]]);
    return to_decimal(total, n);
}

template <int W>
SinCos sin_cos_with(const BigInt& x, std::size_t n) {
    Binary<W> r = from_decimal<W>(x, n);
    int index[LEVELS];
    split(r, index);
    Binary<W> square = r * r;
    Binary<W> sin = r * over(small_series(square, 1, 19, 2, true), BY_19);
    Binary<W> cos = over(small_series(square, 0, 20, 2, true), BY_20);
    for (int level = LEVELS; level--;) {
        if (!index[level]) continue;
        Binary<W> s = shorten<W>(tables().sin[level][index[level]]);
        Binary<W> c = shorten<W>(tables().cos[level][index[level]]);
        Binary<W> next = sin * c + cos * s;
        cos = cos * c - sin * s;
        sin = next;
    }
    return {to_decimal(sin, n), to_decimal(cos, n)};
}

}  // namespace

// n + 1 words for the fraction leave about 60 bits to spare.
BigInt small_exp(const BigInt& x, std::size_t n) {
    switch (n) {
        case 1: return exp_with<3>(x, n);
        case 2: return exp_with<4>(x, n);
        case 3: return exp_with<5>(x, n);
        case 4: return exp_with<6>(x, n);
        default: return exp_with<7>(x, n);
    }
}

SinCos small_sin_cos(const BigInt& x, std::size_t n) {
    switch (n) {
        case 1: return sin_cos_with<3>(x, n);
        case 2: return sin_cos_with<4>(x, n);
        case 3: return sin_cos_with<5>(x, n);
        case 4: return sin_cos_with<6>(x, n);
        default: return sin_cos_with<7>(x, n);
    }
}

}  // namespace ash
