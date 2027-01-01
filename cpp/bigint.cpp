#include "bigint.hpp"

#include <cmath>
#include <vector>

namespace ash {
namespace {

// Limbs in the divisor and quotient where Newton's method starts to win.
constexpr std::size_t NEWTON_FROM = 120;

int limb_digits(limb x) {
    int n = 0;
    for (; x; x /= 10) n++;
    return n;
}

limb power_of_ten(int n) {   // n <= 19
    limb r = 1;
    while (n--) r *= 10;
    return r;
}

}  // namespace

void BigInt::trim() {
    std::size_t n = mag_.size();
    while (n && mag_[n - 1] == 0) n--;
    mag_.shrink(n);
    if (!n) negative_ = false;
}

BigInt::BigInt(long long x) {
    if (x) {
        negative_ = x < 0;
        mag_.resize_for_overwrite(1);
        mag_[0] = negative_ ? 0 - (limb)x : (limb)x;
    }
}

BigInt BigInt::from_limb(limb x) {
    BigInt r;
    r.mag_.resize_for_overwrite(2);
    r.mag_[0] = x % BASE;
    r.mag_[1] = x / BASE;
    r.trim();
    return r;
}

BigInt BigInt::combine(const BigInt& x, limb a, const BigInt& y, limb b) {   // a + b < 2**63
    std::size_t n = std::max(x.size(), y.size());
    BigInt r;
    r.mag_.resize_for_overwrite(n + 1);
    limb carry = 0;
    for (std::size_t i = 0; i < n; i++) {
        Total t;
        t.add(mul_wide(i < x.size() ? x[i] : 0, a));
        t.add(mul_wide(i < y.size() ? y[i] : 0, b));
        t.add({0, carry});
        carry = div_base({t.b, t.a}, r.mag_[i]);
    }
    r.mag_[n] = carry;
    r.trim();
    return r;
}

BigInt BigInt::from_limbs(const limb* x, std::size_t n) {
    BigInt r;
    r.mag_.resize_for_overwrite(n);
    std::copy(x, x + n, r.mag_.data());
    r.trim();
    return r;
}

// ---------------------------------------------------------------------------
// Reading and writing
// ---------------------------------------------------------------------------

BigInt BigInt::parse(const char* text, std::size_t length) {
    auto fail = [] { throw std::invalid_argument("not a whole number"); };
    std::size_t start = 0;
    bool negative = false;
    if (length && (text[0] == '+' || text[0] == '-')) negative = text[start++] == '-';
    if (start == length || text[start] == '_' || text[length - 1] == '_') fail();
    std::size_t count = 0;
    for (std::size_t i = start; i < length; i++) {
        if (text[i] == '_' && text[i - 1] != '_') continue;
        if (text[i] < '0' || text[i] > '9') fail();
        count++;
    }
    BigInt r;
    r.mag_.resize_for_overwrite((count + LIMB_DIGITS - 1) / LIMB_DIGITS);
    limb value = 0;
    for (std::size_t i = start; i < length; i++) {
        if (text[i] == '_') continue;
        value = value * 10 + (limb)(text[i] - '0');
        if (--count % LIMB_DIGITS == 0) {
            r.mag_[count / LIMB_DIGITS] = value;
            value = 0;
        }
    }
    r.negative_ = negative;
    r.trim();
    return r;
}

std::string BigInt::str() const {
    if (is_zero()) return "0";
    std::string s(negative_ + digits(), '-');
    char* end = &s[0] + s.size();
    for (std::size_t i = 0; i < size(); i++) {
        limb x = mag_[i];
        bool last = i + 1 == size();
        for (int k = 0; last ? x != 0 : k < LIMB_DIGITS; k++, x /= 10) *--end = char('0' + x % 10);
    }
    return s;
}

std::size_t BigInt::digits() const {
    return is_zero() ? 0 : (size() - 1) * LIMB_DIGITS + limb_digits(mag_[size() - 1]);
}

BigInt BigInt::from_words(const std::uint64_t* words, std::size_t n) {
    constexpr std::size_t DIRECT = 64;
    if (n <= DIRECT) {
        BigInt r;
        r.mag_.resize_for_overwrite(n + n / 60 + 2);
        std::size_t used = 0;
        for (std::size_t i = n; i--;) {   // r = r * 2**64 + words[i]
            limb carry = words[i];
            for (std::size_t j = 0; j < used; j++) carry = div_base({r.mag_[j], carry}, r.mag_[j]);
            for (; carry; carry /= BASE) r.mag_[used++] = carry % BASE;
        }
        r.mag_.shrink(used);
        return r;
    }
    // powers[k] = 2**(64 * DIRECT * 2**k)
    std::vector<BigInt> powers;
    std::vector<std::uint64_t> one(DIRECT + 1, 0);
    one[DIRECT] = 1;
    BigInt half = from_words(one.data() + DIRECT / 2, DIRECT / 2 + 1);
    powers.push_back(half * half);
    std::vector<BigInt> parts;
    for (std::size_t i = 0; i < n; i += DIRECT)
        parts.push_back(from_words(words + i, std::min(DIRECT, n - i)));
    for (;;) {
        std::size_t m = 0;
        for (std::size_t i = 0; i < parts.size(); i += 2)
            parts[m++] = i + 1 < parts.size() ? parts[i + 1] * powers.back() + parts[i]
                                              : std::move(parts[i]);
        parts.resize(m);
        if (m == 1) return std::move(parts[0]);
        powers.push_back(powers.back() * powers.back());
    }
}

std::uint64_t BigInt::hash_magnitude() const {
    constexpr std::uint64_t M = (1ull << 61) - 1;
    std::uint64_t h = 0;
    for (std::size_t i = size(); i--;) {
        Wide t = add_wide(mul_wide(h, BASE % M), mag_[i] % M);
        h = ((t.lo & M) + (t.lo >> 61 | t.hi << 3)) % M;
    }
    return h;
}

// ---------------------------------------------------------------------------
// Adding, comparing and multiplying
// ---------------------------------------------------------------------------

BigInt BigInt::operator-() const& { return -BigInt(*this); }

BigInt BigInt::operator-() && {
    negative_ = !negative_ && !is_zero();
    return std::move(*this);
}

int BigInt::compare_magnitudes(const BigInt& a, const BigInt& b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    return compare_limbs(a.mag_.data(), b.mag_.data(), a.size());
}

int BigInt::compare(const BigInt& a, const BigInt& b) {
    if (a.negative_ != b.negative_) return a.negative_ ? -1 : 1;
    int c = compare_magnitudes(a, b);
    return a.negative_ ? -c : c;
}

BigInt BigInt::add(const BigInt& a, const BigInt& b, bool b_negative) {
    const BigInt *x = &a, *y = &b;
    bool x_negative = a.negative_, same = a.negative_ == b_negative;
    if (same ? a.size() < b.size() : compare_magnitudes(a, b) < 0) {
        std::swap(x, y);
        x_negative = b_negative;
    }
    std::size_t n = x->size();
    BigInt r;
    r.mag_.resize_for_overwrite(n + same);
    if (same)
        r.mag_[n] = add_limbs(r.mag_.data(), x->mag_.data(), n, y->mag_.data(), y->size());
    else
        sub_limbs(r.mag_.data(), x->mag_.data(), n, y->mag_.data(), y->size());
    r.negative_ = x_negative;
    r.trim();
    return r;
}

BigInt BigInt::multiply(const BigInt& a, const BigInt& b, Method method) {
    BigInt r;
    if (a.is_zero() || b.is_zero()) return r;
    r.mag_.resize_for_overwrite(a.size() + b.size());
    ash::multiply(r.mag_.data(), a.mag_.data(), a.size(), b.mag_.data(), b.size(), method);
    r.negative_ = a.negative_ != b.negative_;
    r.trim();
    return r;
}

BigInt BigInt::multiply_drop(const BigInt& a, const BigInt& b, std::size_t n) {
    constexpr std::size_t SHORT = 32;
    std::size_t size = a.size() + b.size();
    if (size <= n) return BigInt();
    if (size > SHORT || a.is_zero() || b.is_zero()) return (a * b).drop_limbs(n);
    limb product[SHORT];
    ash::multiply(product, a.mag_.data(), a.size(), b.mag_.data(), b.size());
    BigInt r;
    r.mag_.resize_for_overwrite(size - n);
    std::copy(product + n, product + size, r.mag_.data());
    r.negative_ = a.negative_ != b.negative_;
    r.trim();
    return r;
}

BigInt BigInt::slice(std::size_t from, std::size_t to) const {
    to = std::min(to, size());
    BigInt r;
    if (from >= to) return r;
    r.mag_.resize_for_overwrite(to - from);
    std::copy(mag_.data() + from, mag_.data() + to, r.mag_.data());
    r.negative_ = negative_;
    r.trim();
    return r;
}

BigInt BigInt::raise_limbs(std::size_t n) const {
    BigInt r;
    if (is_zero()) return r;
    r.mag_.resize_for_overwrite(size() + n);
    std::fill(r.mag_.data(), r.mag_.data() + n, limb(0));
    std::copy(mag_.data(), mag_.data() + size(), r.mag_.data() + n);
    r.negative_ = negative_;
    return r;
}

BigInt BigInt::raise_digits(std::size_t n) const {
    int part = (int)(n % LIMB_DIGITS);
    BigInt r = part ? *this * from_limb(power_of_ten(part)) : *this;
    return n >= LIMB_DIGITS ? r.raise_limbs(n / LIMB_DIGITS) : r;
}

std::size_t BigInt::strip() {
    std::size_t n = size(), zeros = 0;
    while (zeros < n && mag_[zeros] == 0) zeros++;
    if (zeros) {
        std::copy(mag_.data() + zeros, mag_.data() + n, mag_.data());
        mag_.shrink(n - zeros);
    }
    return zeros;
}

std::size_t BigInt::round_digits(std::size_t p, bool more, Cut how) {
    std::size_t have = digits();
    if (have <= p) return strip();
    std::size_t cut = have - p, whole = cut / LIMB_DIGITS, n = size();
    limb unit = power_of_ten((int)(cut % LIMB_DIGITS));   // of the lowest limb that stays

    // Compare what is cut off with one half, or with zero.
    limb low = mag_[whole] % unit, half = unit / 2;
    std::size_t below = whole;
    if (unit == 1) {
        low = mag_[--below];
        half = BASE / 2;
    }
    if (how == Cut::outwards) half = 0;
    bool up = how != Cut::inwards && low > half;
    if (low == half && how != Cut::inwards) {
        up = more || (how == Cut::nearest && mag_[whole] / unit % 2);
        for (std::size_t i = below; i-- && !up;) up = mag_[i] != 0;
    }

    limb* m = mag_.data();
    std::copy(m + whole, m + n, m);
    n -= whole;
    m[0] -= m[0] % unit;
    if (up && add_limbs(m, m, n, &unit, 1)) {   // 99...9 became 100...0
        m[0] = 1;
        mag_.shrink(1);
        return whole + n;
    }
    mag_.shrink(n);
    return whole + strip();
}

BigInt BigInt::power(unsigned long long n) const {
    BigInt r(1);
    if (n == 0) return r;
    int bit = 63 - leading_zeros(n);
    for (r = *this; bit--;) {
        r = r * r;
        if (n >> bit & 1) r = r * *this;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Division
// ---------------------------------------------------------------------------

std::pair<BigInt, BigInt> BigInt::divmod(const BigInt& a, const BigInt& b) {
    if (b.is_zero()) throw DivideByZero();
    std::pair<BigInt, BigInt> qr;
    if (compare_magnitudes(a, b) < 0)
        qr.second = a.abs();
    else if (a.negative_ || b.negative_)
        qr = divide(a.abs(), b.abs());
    else
        qr = divide(a, b);
    auto& [q, r] = qr;
    if (a.negative_ != b.negative_) {
        q = -std::move(q);
        if (!r.is_zero()) {
            q = q - 1;
            r = b.abs() - r;
        }
    }
    if (b.negative_) r = -std::move(r);
    return qr;
}

// From here on both numbers are positive and a >= b, or a comes from inside.
std::pair<BigInt, BigInt> BigInt::divide(const BigInt& a, const BigInt& b) {
    if (compare_magnitudes(a, b) < 0) return {BigInt(), a};
    if (b.size() == 1) return divide_small(a, b.mag_[0]);

    // Scale so that the top limb of b is at least BASE / 2. The remainder
    // is scaled too.
    limb top = b.mag_[b.size() - 1];
    if (top < BASE / 2) {
        BigInt scale = from_limb(BASE / (top + 1));
        auto qr = divide(a * scale, b * scale);
        qr.second = divide_small(qr.second, scale.mag_[0]).first;
        return qr;
    }
    std::size_t extra = a.size() - b.size();
    if (b.size() < NEWTON_FROM || extra < NEWTON_FROM) return divide_schoolbook(a, b);
    return divide_newton(a, b);
}

std::pair<BigInt, BigInt> BigInt::divide_small(const BigInt& a, limb b) {
    Divisor divisor(b);
    BigInt q;
    q.mag_.resize_for_overwrite(a.size());
    limb r = 0;
    for (std::size_t i = a.size(); i--;)
        q.mag_[i] = divisor.divide(add_wide(mul_wide(r, BASE), a.mag_[i]), r);
    q.trim();
    return {std::move(q), from_limb(r)};
}

BigInt BigInt::over(limb b) const {
    BigInt q = divide_small(*this, b).first;
    return negative_ ? -std::move(q) : q;
}

// Knuth, The Art of Computer Programming, volume 2, algorithm D.
std::pair<BigInt, BigInt> BigInt::divide_schoolbook(const BigInt& a, const BigInt& b) {
    std::size_t n = b.size(), m = a.size() - n;
    BigInt q, r;
    q.mag_.resize_for_overwrite(m + 1);
    r.mag_.resize_for_overwrite(a.size() + 1);
    std::copy(a.mag_.data(), a.mag_.data() + a.size(), r.mag_.data());
    r.mag_[a.size()] = 0;
    const limb* v = b.mag_.data();
    limb v1 = v[n - 1], v2 = v[n - 2];
    Divisor divisor(v1);
    for (std::size_t j = m + 1; j--;) {
        limb* u = r.mag_.data() + j;
        // Guess this digit from the top three limbs. The guess is at most 1 too big.
        limb guess, rest;
        bool check = true;
        if (u[n] >= v1) {
            guess = BASE - 1;
            check = u[n - 1] < BASE - v1;
            rest = u[n - 1] + v1;
        } else {
            guess = divisor.divide(add_wide(mul_wide(u[n], BASE), u[n - 1]), rest);
        }
        while (check) {
            Wide have = add_wide(mul_wide(rest, BASE), u[n - 2]), want = mul_wide(guess, v2);
            if (want.hi < have.hi || (want.hi == have.hi && want.lo <= have.lo)) break;
            guess--;
            check = rest < BASE - v1;
            rest += v1;
        }
        limb carry = 0;
        for (std::size_t i = 0; i < n; i++) {
            limb low;
            carry = div_base(add_wide(mul_wide(guess, v[i]), carry), low);
            if (u[i] < low) {
                u[i] += BASE - low;
                carry++;
            } else {
                u[i] -= low;
            }
        }
        if (u[n] < carry) {
            guess--;
            add_limbs(u, u, n, v, n);
        }
        u[n] = 0;
        q.mag_[j] = guess;
    }
    q.trim();
    r.trim();
    return {std::move(q), std::move(r)};
}

// About BASE**(2n) / b for n = b.size(), off by a few units at most.
BigInt BigInt::reciprocal(const BigInt& b) {
    std::size_t n = b.size();
    if (n < NEWTON_FROM) return divide_schoolbook(BigInt(1).raise_limbs(2 * n), b).first;
    std::size_t h = n / 2 + 1;
    BigInt x = reciprocal(b.drop_limbs(n - h));                  // half the digits
    BigInt error = BigInt(1).raise_limbs(n + h) - b * x;         // 1 - b*x, scaled
    return x.raise_limbs(n - h) + (x * error.drop_limbs(n - h)).drop_limbs(3 * h - n);
}

std::pair<BigInt, BigInt> BigInt::divide_newton(const BigInt& a, const BigInt& b) {
    std::size_t n = b.size(), extra = a.size() - n;
    std::pair<BigInt, BigInt> qr;
    auto& [q, r] = qr;
    auto fix = [&](const BigInt& divisor) {   // the guess is off by a few units
        while (r.negative_) {
            q = q - 1;
            r = r + divisor;
        }
        while (compare_magnitudes(r, divisor) >= 0) {
            q = q + 1;
            r = r - divisor;
        }
    };
    if (extra < n) {   // the low limbs of b hardly matter, so leave them for later
        std::size_t low = n - extra;
        qr = divide(a.drop_limbs(low), b.drop_limbs(low));
        r = r.raise_limbs(low) + a.low_limbs(low) - q * b.low_limbs(low);
        fix(b);
        return qr;
    }
    // Long division with n-limb "digits".
    std::size_t steps = (a.size() - 1) / n + 1;
    BigInt inverse = reciprocal(b), quotient, rest;
    quotient.mag_.resize_for_overwrite(steps * n);
    for (std::size_t i = steps; i--;) {
        BigInt u = rest.raise_limbs(n) + a.slice(i * n, i * n + n);
        q = (u.drop_limbs(n - 1) * inverse).drop_limbs(n + 1);
        r = u - q * b;
        fix(b);
        limb* place = quotient.mag_.data() + i * n;
        std::fill(std::copy(q.mag_.data(), q.mag_.data() + q.size(), place), place + n, limb(0));
        rest = std::move(r);
    }
    quotient.trim();
    q = std::move(quotient);
    r = std::move(rest);
    return qr;
}

// ---------------------------------------------------------------------------
// Square root
// ---------------------------------------------------------------------------

namespace {

struct Root {
    BigInt root, rest;   // x = root**2 + rest, with rest at most 2 root
};

// x has at most 2n limbs, and the highest of those is at least BASE/4. This is P. Zimmermann's
// "Karatsuba square root" (1999): the root of the upper half, and then one division.
Root root_of(const BigInt& x, std::size_t n) {
    Root out;
    if (n == 1) {
        double value = (double)x[1] * 1e19 + (double)x[0];
        out.root = BigInt::from_limb((limb)std::min(std::sqrt(value), 9.999999999999998e18));
        out.rest = x - out.root * out.root;
        BigInt step = BigInt::divmod(out.rest, out.root + out.root).first;
        out.root = out.root + step;
        out.rest = x - out.root * out.root;
    } else {
        std::size_t low = n / 2;
        Root high = root_of(x.drop_limbs(2 * low), n - low);
        auto [q, u] = BigInt::divmod(high.rest.raise_limbs(low) + x.slice(low, 2 * low),
                                     high.root + high.root);
        out.root = high.root.raise_limbs(low) + q;
        out.rest = u.raise_limbs(low) + x.low_limbs(low) - q * q;
    }
    while (out.rest.is_negative()) {
        out.rest = out.rest + out.root + out.root - 1;
        out.root = out.root - 1;
    }
    while (BigInt::compare(out.rest, out.root + out.root) > 0) {
        out.rest = out.rest - out.root - out.root - 1;
        out.root = out.root + 1;
    }
    return out;
}

}  // namespace

BigInt BigInt::isqrt(bool* exact) const {
    if (negative_) throw std::domain_error("isqrt of a negative number");
    if (exact) *exact = true;
    if (is_zero()) return BigInt();
    // times a square c**2, to get an even number of limbs with a high one in front
    double top = (double)mag_[size() - 1] + 1, room = size() % 2 ? 1e38 : 1e19;
    limb c = std::max<limb>(1, (limb)(std::sqrt(room / top) * (1 - 1e-15)));
    BigInt x = *this;
    if (c > 1) x = combine(combine(x, c, BigInt(), 0), c, BigInt(), 0);
    Root found = root_of(x, (x.size() + 1) / 2);
    if (exact) *exact = found.rest.is_zero();
    return c > 1 ? found.root.over(c) : std::move(found.root);
}

}  // namespace ash
