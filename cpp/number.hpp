// Real and complex numbers, rounded to a chosen number of decimal digits.
#pragma once

#include <memory>

#include "bigint.hpp"

namespace ash {

// Whole-number results longer than this get rounded. The same as MAX_EXACT in
// ashmath/core/arithmetic.py.
constexpr long long MAX_EXACT = 100000;

// A power of BASE: a machine word that turns into a BigInt if it gets too big.
class Exponent {
public:
    Exponent(long long x = 0) : small_(x) {
        if (x > LIMIT || x < -LIMIT) big_ = std::make_unique<BigInt>(x);
    }
    explicit Exponent(BigInt&& x);
    Exponent(const Exponent& o)
        : small_(o.small_), big_(o.big_ ? std::make_unique<BigInt>(*o.big_) : nullptr) {}
    Exponent(Exponent&&) noexcept = default;
    Exponent& operator=(const Exponent& o) { return *this = Exponent(o); }
    Exponent& operator=(Exponent&&) noexcept = default;

    friend Exponent operator+(const Exponent& a, const Exponent& b) {
        if (!a.big_ && !b.big_) return Exponent(a.small_ + b.small_);
        return Exponent(a.big() + b.big());
    }
    friend Exponent operator-(const Exponent& a, const Exponent& b) {
        if (!a.big_ && !b.big_) return Exponent(a.small_ - b.small_);
        return Exponent(a.big() - b.big());
    }
    friend bool operator==(const Exponent& a, const Exponent& b) {
        return !a.big_ && !b.big_ ? a.small_ == b.small_
                                  : BigInt::compare(a.big(), b.big()) == 0;
    }

    // The value, or +-LIMIT if it is further out than that.
    long long clamp() const { return !big_ ? small_ : big_->is_negative() ? -LIMIT : LIMIT; }
    bool is_odd() const { return big_ ? big_->is_odd() : small_ % 2 != 0; }
    Exponent half() const;                       // of an even one
    BigInt big() const { return big_ ? *big_ : BigInt(small_); }

    static constexpr long long LIMIT = 1ll << 57;   // times 19 still fits in a word

private:
    long long small_;
    std::unique_ptr<BigInt> big_;                // only when past LIMIT
};

// m * BASE**k. The lowest limb of m is never 0, so equal numbers look alike.
class Real {
public:
    Real() = default;
    Real(long long x) : m(x) {}
    Real(BigInt mantissa, Exponent exponent);

    // To and from m * 10**e, where m doesn't end in 0.
    static Real from_decimal(const BigInt& m, const BigInt& e);
    std::pair<BigInt, BigInt> decimal() const;

    bool is_zero() const { return m.is_zero(); }
    bool is_negative() const { return m.is_negative(); }
    bool is_whole() const { return k.clamp() >= 0; }
    int sign() const { return is_zero() ? 0 : is_negative() ? -1 : 1; }

    // Power of ten of the leading digit (-1 for 0), and of the last digit.
    // Only roughly right past Exponent::LIMIT.
    long long top() const { return k.clamp() * LIMB_DIGITS + (long long)m.digits() - 1; }
    long long bottom() const;

    BigInt whole() const { return m.raise_limbs((std::size_t)k.clamp()); }   // if is_whole()

    Real operator-() const& { return raw(-m, k); }
    Real operator-() && { return raw(-std::move(m), std::move(k)); }
    Real abs() const { return is_negative() ? -*this : *this; }

    static Real raw(BigInt&& m, Exponent k) {    // already in standard form
        Real r;
        r.m = std::move(m);
        r.k = std::move(k);
        return r;
    }

    BigInt m;
    Exponent k;
};

inline std::size_t limbs_for(long long digits) {   // rounded up; 0 for a negative count
    return digits > 0 ? (std::size_t)((digits + LIMB_DIGITS - 1) / LIMB_DIGITS) : 0;
}

constexpr long long EXACT = 0;   // in place of a precision: don't round

enum class Round { nearest, down, up };   // nearest: ties to even. down: towards -infinity

// Every result is the exact answer rounded once to p digits.
Real round(Real x, long long p, Round to = Round::nearest);
Real add(const Real& x, const Real& y, long long p, Round to = Round::nearest);
Real multiply(const Real& x, const Real& y, long long p, Round to = Round::nearest);
// Whole results stay exact.
Real divide(const Real& x, const Real& y, long long p, Round to = Round::nearest);
Real sqrt(const Real& x, long long p, Round to = Round::nearest);   // x >= 0
int compare(const Real& x, const Real& y);
long long top_gap(const Real& x, const Real& y);          // x.top() - y.top(), for any size
bool equal(const Real& x, const Real& y);
std::pair<Real, Real> divmod(const Real& x, const Real& y);

struct Complex {
    Real re, im;

    bool is_real() const { return im.is_zero(); }
    bool is_zero() const { return re.is_zero() && im.is_zero(); }
};

// Num's + and * keep whole-number results exact instead of rounding them.
inline bool adds_exactly(const Real& x, const Real& y) {
    return x.is_whole() && y.is_whole() && std::max(x.top(), y.top()) <= MAX_EXACT;
}
inline bool multiplies_exactly(const Complex& z, const Complex& w) {
    return z.re.is_whole() && z.im.is_whole() && w.re.is_whole() && w.im.is_whole() &&
           std::max(z.re.top(), z.im.top()) + std::max(w.re.top(), w.im.top()) <= MAX_EXACT;
}
inline Real plus(const Real& x, const Real& y, long long p) {
    return add(x, y, adds_exactly(x, y) ? EXACT : p);
}

Complex plus(const Complex& z, const Complex& w, long long p);
Complex minus(const Complex& z, const Complex& w, long long p);
Complex times(const Complex& z, const Complex& w, long long p);
Complex negative(const Complex& z);

Complex multiply(const Complex& z, const Complex& w, long long p);
Complex divide(const Complex& z, const Complex& w, long long p);
Real abs(const Complex& z, long long p);
Complex sqrt(const Complex& z, long long p);
Complex power(Complex z, BigInt n, long long p);           // n >= 0

}  // namespace ash
