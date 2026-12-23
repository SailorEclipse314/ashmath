// Arithmetic modulo a prime, and polynomials in one variable with such coefficients.
#pragma once

#include <utility>
#include <vector>

#include "bigint.hpp"

namespace ash {

// Arithmetic modulo an odd p < 2**62, on numbers kept as x * 2**64 (P. Montgomery, 1985).
class Prime {
public:
    explicit Prime(limb p) : p_(p) {
        limb inverse = p;
        for (int i = 0; i < 5; i++) inverse *= 2 - p * inverse;
        negative_inverse_ = 0 - inverse;
        limb r = 1;
        for (int i = 0; i < 128; i++) {
            r = add(r, r);
            if (i == 63) one_ = r;
        }
        square_ = r;
    }
    limb value() const { return p_; }
    limb one() const { return one_; }
    limb add(limb a, limb b) const {
        limb s = a + b;
        return s >= p_ ? s - p_ : s;
    }
    limb subtract(limb a, limb b) const { return a >= b ? a - b : a + p_ - b; }
    limb multiply(limb a, limb b) const {
        Wide t = mul_wide(a, b);
        Wide u = mul_wide(t.lo * negative_inverse_, p_);
        limb r = t.hi + u.hi + (t.lo != 0);       // the low words add up to 0 or 2**64
        return r >= p_ ? r - p_ : r;
    }
    limb make(limb x) const { return multiply(x % p_, square_); }
    limb make(const BigInt& x) const {
        limb r = 0, base = make(BASE);
        for (std::size_t i = x.size(); i--;) r = add(multiply(r, base), make(x[i]));
        return x.is_negative() ? subtract(0, r) : r;
    }
    limb plain(limb x) const { return multiply(x, 1); }
    limb power(limb x, limb n) const {
        limb r = one_;
        for (; n; n >>= 1, x = multiply(x, x))
            if (n & 1) r = multiply(r, x);
        return r;
    }
    limb inverse(limb x) const { return power(x, p_ - 2); }

private:
    limb p_, negative_inverse_ = 0, one_ = 0, square_ = 0;
};

using List = std::vector<limb>;   // in one variable: coefficients, lowest power first

inline void trim(List& x) {
    while (!x.empty() && !x.back()) x.pop_back();
}

// Leaves the remainder in x and returns the quotient.
template <class Field>
List divide(List& x, const List& y, const Field& p) {
    if (x.size() < y.size()) return {};
    std::size_t n = y.size();
    List q(x.size() - n + 1);
    limb inverse = y.back() == p.one() ? p.one() : p.inverse(y.back());
    for (std::size_t shift = q.size(); shift--;) {
        limb c = q[shift] = p.multiply(x[shift + n - 1], inverse);
        if (c)
            for (std::size_t i = 0; i < n; i++)
                x[shift + i] = p.subtract(x[shift + i], p.multiply(c, y[i]));
    }
    trim(x);
    return q;
}

template <class Field>
List gcd(List x, List y, const Field& p) {   // its highest coefficient is 1
    while (!y.empty()) {
        divide(x, y, p);
        std::swap(x, y);
    }
    if (!x.empty() && x.back() != p.one()) {
        limb inverse = p.inverse(x.back());
        for (limb& c : x) c = p.multiply(c, inverse);
    }
    return x;
}

// The field with 2 elements, which Prime can't do.
class Two {
public:
    limb value() const { return 2; }
    limb one() const { return 1; }
    limb add(limb a, limb b) const { return a ^ b; }
    limb subtract(limb a, limb b) const { return a ^ b; }
    limb multiply(limb a, limb b) const { return a & b; }
    limb make(limb x) const { return x & 1; }
    limb plain(limb x) const { return x; }
    limb inverse(limb x) const { return x; }
};

// The irreducible factors of a polynomial modulo a prime p < 2**62, with how often each
// is in it. Coefficients are below p, and the highest one of a and of each factor is 1.
std::vector<std::pair<List, std::size_t>> factor_modulo(const List& a, limb p);
List gcd_modulo(const List& a, const List& b, limb p);

}  // namespace ash
