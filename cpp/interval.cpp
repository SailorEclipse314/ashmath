#include "interval.hpp"

#include "functions.hpp"

namespace ash {
namespace {

constexpr Round DOWN = Round::down, UP = Round::up;

const Real& smaller(const Real& x, const Real& y) { return compare(x, y) <= 0 ? x : y; }
const Real& larger(const Real& x, const Real& y) { return compare(x, y) >= 0 ? x : y; }

// ---------------------------------------------------------------------------
// From a function's value at the ends to sure bounds
// ---------------------------------------------------------------------------

using Function = Complex (*)(const Complex&, long long);

constexpr long long EXTRA = 10;   // digits the functions get on top of p

// y is a value rounded to p + EXTRA digits, so its error is below a unit or two
// in the last of those. Moving it by 10**4 times as much is certainly enough.
Real nudged(const Real& y, long long p, Round to) {
    if (y.is_zero()) return y;
    long long e = (long long)y.m.digits() - 1 - p - 5;   // counted from y.k
    long long shift = (e % LIMB_DIGITS + LIMB_DIGITS) % LIMB_DIGITS;
    Real margin = Real::raw(BigInt(1).raise_digits((std::size_t)shift),
                            y.k + (e - shift) / LIMB_DIGITS);
    return add(y, to == UP ? margin : -margin, p, to);
}

Interval around(const Real& y, long long p) { return {nudged(y, p, DOWN), nudged(y, p, UP)}; }

// Bounds for f(x). For a decimal x, these functions are only exact at 0 and
// where they are 0; everywhere else the value has infinitely many digits.
Interval at(Function f, const Real& x, long long p) {
    Real y = f(Complex{x, Real()}, p + EXTRA).re;
    if (x.is_zero() && y.is_whole()) return {y, y};
    return around(y, p);
}

Interval rising(Function f, const Interval& x, long long p) {
    Interval first = at(f, x.lower, p);
    if (x.is_point()) return first;
    return {std::move(first.lower), at(f, x.upper, p).upper};
}

Interval falling(Function f, const Interval& x, long long p) {
    return rising(f, {x.upper, x.lower}, p);
}

Interval clamped(Interval x, const Real& least, const Real& most) {
    return {larger(x.lower, least), smaller(x.upper, most)};
}

// ---------------------------------------------------------------------------
// Peaks and dips of sin and cos
// ---------------------------------------------------------------------------

BigInt floor(const Real& x) {
    if (x.is_whole()) return x.whole();
    if (x.top() < 0) return x.is_negative() ? -1 : 0;
    return BigInt::divmod(x.m, BigInt(1).raise_limbs((std::size_t)-x.k.clamp())).first;
}

// Which quarter turn x is in: floor(x / (pi/2)). Only x = 0 is on a border, as pi
// is irrational, so enough digits always settle it.
BigInt quarter(const Real& x) {
    if (x.is_zero()) return 0;
    Real twice = multiply(x, 2, EXACT);
    for (long long g = 20 + std::max(0ll, x.top());; g *= 2) {
        Interval q = divide(Interval{twice, twice}, pi_interval(g), g);
        BigInt first = floor(q.lower);
        if (BigInt::compare(first, floor(q.upper)) == 0) return first;
    }
}

// More than a full turn wide? Then there is no need to look at the ends.
bool is_wide(const Interval& x) { return compare(add(x.upper, -x.lower, 10, DOWN), 7) > 0; }

// Does x hold one of the points n * pi/2 with n % step == first?
bool holds_border(const BigInt& from, const BigInt& to, long long first, long long step) {
    // The first such n after from, which itself is at or before the lower end.
    BigInt n = from + 1;
    n = n + BigInt::divmod(BigInt(first) - n, step).second;
    return BigInt::compare(n, to) <= 0;
}

Interval wave(Function f, const Interval& x, long long p, int peak) {   // f is 1 at peak * pi/2
    if (is_wide(x)) return {-1, 1};
    Interval first = at(f, x.lower, p);
    if (!x.is_point()) {
        Interval last = at(f, x.upper, p);
        BigInt from = quarter(x.lower), to = quarter(x.upper);
        first.lower = holds_border(from, to, (peak + 2) % 4, 4)
                          ? Real(-1) : smaller(first.lower, last.lower);
        first.upper = holds_border(from, to, peak, 4) ? Real(1) : larger(first.upper, last.upper);
    }
    return clamped(std::move(first), -1, 1);
}

Complex cotangent(const Complex& z, long long p) {
    return {divide(cos(z, p + 10).re, sin(z, p + 10).re, p), Real()};
}

// ---------------------------------------------------------------------------
// Powers
// ---------------------------------------------------------------------------

Real raised(Real x, BigInt n, long long p, Round to) {   // x >= 0, n >= 0
    long long g = p + 10 + (long long)n.digits();
    if (x.is_whole()) {
        long long length = x.is_zero() ? 0 : x.top() + 1;
        if (length == 0 ||
            (length <= MAX_EXACT && BigInt::compare(n, MAX_EXACT / length) <= 0))
            g = p = EXACT;
    }
    Real r = 1;
    while (!n.is_zero()) {
        if (n.is_odd()) r = multiply(r, x, g, to);
        n = n.over(2);
        if (!n.is_zero()) x = multiply(x, x, g, to);
    }
    return round(std::move(r), p, to);
}

Interval whole_power(const Interval& x, const BigInt& n, long long p) {   // n >= 0
    if (n.is_zero()) return {1, 1};
    if (!n.is_odd()) {
        Interval size = abs(x);
        return {raised(size.lower, n, p, DOWN), raised(size.upper, n, p, UP)};
    }
    auto end = [&](const Real& e, Round to) {
        return e.is_negative() ? -raised(-e, n, p, to == UP ? DOWN : UP) : raised(e, n, p, to);
    };
    return {end(x.lower, DOWN), end(x.upper, UP)};
}

// e**(y * log), with enough digits for the size of y * log.
Interval exp_of_product(const Interval& y, const Interval& x, long long p) {
    Interval rough = times(y, ln(x, 10), 10);
    long long g = p + 15;
    for (const Real* e : {&rough.lower, &rough.upper}) {
        if (e->is_zero()) continue;
        if (e->top() > MAX_EXACT)
            throw std::length_error("argument is too large for this function");
        g = std::max(g, p + 15 + e->top() + 1);
    }
    return exp(times(y, ln(x, g), g), p);
}

// c if c**n is exactly x, where c is the one number with p digits it could be.
bool is_exact_root(const Real& c, const BigInt& n, const Real& x) {
    auto digits = [](const Real& r) { return (long long)r.decimal().first.digits(); };
    long long have = digits(x), length = digits(c);
    bool is_power_of_ten = length == 1 && BigInt::compare(c.decimal().first, 1) == 0;
    if (!is_power_of_ten) {   // is c**n too long to be x?
        if (BigInt::compare(n, 4 * have) > 0) return false;
        if (length > 1 && BigInt::compare(BigInt(length - 1) * n, have) >= 0) return false;
    }
    Real power = 1, square = c;
    for (BigInt i = n; !i.is_zero(); i = i.over(2)) {
        if (i.is_odd()) power = multiply(power, square, EXACT);
        if (BigInt::compare(i, 1) > 0) square = multiply(square, square, EXACT);
    }
    return equal(power, x);
}

Interval root_at(const Real& x, const BigInt& n, long long p) {   // x >= 0
    if (x.is_zero()) return {};
    long long g = p + 15;
    const Interval point{x, x};
    Interval log = ln(point, g);
    for (const Real* e : {&log.lower, &log.upper})
        if (!e->is_zero()) g = std::max(g, p + 15 + e->top() + 1);
    Real whole(n, 0);
    Interval r = exp(divide(ln(point, g), {whole, whole}, g), p);
    Real middle = divide(add(r.lower, r.upper, EXACT), 2, p);
    if (is_exact_root(middle, n, x)) return {middle, middle};
    return r;
}

void need(bool fine, const char* text) {
    if (!fine) throw std::domain_error(text);
}

}  // namespace

// ---------------------------------------------------------------------------
// Comparing
// ---------------------------------------------------------------------------

bool certainly_less(const Interval& x, const Interval& y) {
    if (compare(x.upper, y.lower) < 0) return true;
    need(compare(x.lower, y.upper) >= 0, "can't tell which is less, because the intervals overlap");
    return false;
}

bool certainly_at_most(const Interval& x, const Interval& y) {
    if (compare(x.upper, y.lower) <= 0) return true;
    need(compare(x.lower, y.upper) > 0, "can't tell which is less, because the intervals overlap");
    return false;
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

Interval negative(const Interval& x) { return {-x.upper, -x.lower}; }

Interval abs(const Interval& x) {
    if (!x.lower.is_negative()) return x;
    if (!x.has_zero()) return negative(x);
    return {Real(), larger(-x.lower, x.upper)};
}

Interval plus(const Interval& x, const Interval& y, long long p) {
    auto sum = [p](const Real& a, const Real& b, Round to) {
        return add(a, b, adds_exactly(a, b) ? EXACT : p, to);
    };
    return {sum(x.lower, y.lower, DOWN), sum(x.upper, y.upper, UP)};
}

Interval minus(const Interval& x, const Interval& y, long long p) {
    return plus(x, negative(y), p);
}

Interval times(const Interval& x, const Interval& y, long long p) {
    auto product = [p](const Real& a, const Real& b, Round to) {
        bool exact = a.is_whole() && b.is_whole() && a.top() + b.top() <= MAX_EXACT;
        return multiply(a, b, exact ? EXACT : p, to);
    };
    if (x.upper.sign() <= 0 && x.lower.is_negative())
        return negative(times(negative(x), y, p));
    if (y.upper.sign() <= 0 && y.lower.is_negative())
        return negative(times(x, negative(y), p));
    bool x_mixed = x.lower.is_negative(), y_mixed = y.lower.is_negative();
    if (x_mixed && y_mixed)
        return {smaller(product(x.lower, y.upper, DOWN), product(x.upper, y.lower, DOWN)),
                larger(product(x.lower, y.lower, UP), product(x.upper, y.upper, UP))};
    return {product(y_mixed ? x.upper : x.lower, x_mixed ? y.upper : y.lower, DOWN),
            product(x.upper, y.upper, UP)};
}

Interval divide(const Interval& x, const Interval& y, long long p) {
    if (y.has_zero()) {
        if (y.is_point()) throw DivideByZero();
        throw DivideByZero("division by an interval that contains 0");
    }
    if (y.upper.is_negative()) return divide(negative(x), negative(y), p);
    return {divide(x.lower, x.lower.is_negative() ? y.lower : y.upper, p, DOWN),
            divide(x.upper, x.upper.is_negative() ? y.upper : y.lower, p, UP)};
}

Interval power(const Interval& x, const Interval& y, long long p) {
    if (y.is_point()) {
        const Real& n = y.lower;
        if (n.is_whole() && n.top() < 1000) {
            if (!n.is_negative()) return whole_power(x, n.whole(), p);
            if (x.has_zero()) throw DivideByZero("zero can't be raised to a negative power");
            return divide({1, 1}, whole_power(x, n.whole().abs(), p + 10), p);
        }
        if (equal(n, Real::from_decimal(5, -1))) return sqrt(x, p);
    }
    need(!x.lower.is_negative(),
         "an interval with negative numbers can only be raised to a whole number");
    if (!x.lower.is_zero()) return exp_of_product(y, x, p);
    if (y.lower.sign() <= 0) throw DivideByZero("zero can't be raised to that power");
    if (x.upper.is_zero()) return {};
    return {Real(), exp_of_product(y, {x.upper, x.upper}, p).upper};
}

// ---------------------------------------------------------------------------
// Functions
// ---------------------------------------------------------------------------

Interval pi_interval(long long p) { return around(pi(p + EXTRA), p); }

Interval sqrt(const Interval& x, long long p) {
    need(!x.lower.is_negative(), "sqrt needs an interval without negative numbers");
    return {sqrt(x.lower, p, DOWN), sqrt(x.upper, p, UP)};
}

Interval root(const Interval& x, const BigInt& n, long long p) {
    need(!x.lower.is_negative(), "root needs an interval without negative numbers");
    Interval first = root_at(x.lower, n, p);
    if (x.is_point()) return first;
    return {std::move(first.lower), root_at(x.upper, n, p).upper};
}

Interval exp(const Interval& x, long long p) { return rising(exp, x, p); }

Interval ln(const Interval& x, long long p) {
    need(x.lower.sign() > 0, "log needs an interval of positive numbers");
    return rising(ln, x, p);
}

Interval log(const Interval& x, const Interval& base, long long p) {
    return divide(ln(x, p + 10), ln(base, p + 10), p);
}

Interval sin(const Interval& x, long long p) { return wave(sin, x, p, 1); }
Interval cos(const Interval& x, long long p) { return wave(cos, x, p, 0); }

Interval tan(const Interval& x, long long p) {
    const char* text = "tan is infinite somewhere in this interval";
    if (is_wide(x)) throw DivideByZero(text);
    Interval r = rising(tan, x, p);
    if (!x.is_point() && holds_border(quarter(x.lower), quarter(x.upper), 1, 2))
        throw DivideByZero(text);
    return r;
}

Interval cot(const Interval& x, long long p) {
    const char* text = "cot is infinite somewhere in this interval";
    if (is_wide(x) || x.has_zero()) throw DivideByZero(text);
    Interval r = falling(cotangent, x, p);
    if (!x.is_point() && holds_border(quarter(x.lower), quarter(x.upper), 0, 2))
        throw DivideByZero(text);
    return r;
}

Interval asin(const Interval& x, long long p) {
    need(compare(x.lower, -1) >= 0 && compare(x.upper, 1) <= 0,
         "asin needs an interval between -1 and 1");
    return rising(asin, x, p);
}

Interval acos(const Interval& x, long long p) {
    need(compare(x.lower, -1) >= 0 && compare(x.upper, 1) <= 0,
         "acos needs an interval between -1 and 1");
    return falling(acos, x, p);
}

Interval atan(const Interval& x, long long p) { return rising(atan, x, p); }
Interval sinh(const Interval& x, long long p) { return rising(sinh, x, p); }

Interval cosh(const Interval& x, long long p) {
    Interval r = rising(cosh, abs(x), p);
    return {larger(r.lower, 1), std::move(r.upper)};
}

Interval tanh(const Interval& x, long long p) { return clamped(rising(tanh, x, p), -1, 1); }
Interval asinh(const Interval& x, long long p) { return rising(asinh, x, p); }

Interval acosh(const Interval& x, long long p) {
    need(compare(x.lower, 1) >= 0, "acosh needs an interval of numbers that are 1 or more");
    return rising(acosh, x, p);
}

Interval atanh(const Interval& x, long long p) {
    need(compare(x.lower, -1) > 0 && compare(x.upper, 1) < 0,
         "atanh needs an interval between -1 and 1, without those two");
    return rising(atanh, x, p);
}

}  // namespace ash
