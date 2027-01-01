// Fixed-point numbers with a sign, in words of 64 bits: about four times as fast as the decimal ones
// for the inner loops of series. The number is w / 2**(64 n), and n is in the Bits that work with it.
#pragma once

#include <stdexcept>

#include "bigint.hpp"

namespace ash {

struct TooLong : std::length_error {
    TooLong() : std::length_error("too many digits for the fast way") {}
};

struct Binary {
    static constexpr int MOST = 120;

    int size = 0;            // words in use, and the highest isn't 0
    bool minus = false;
    limb w[MOST];

    Binary() = default;
    Binary(const Binary& o) { *this = o; }
    Binary& operator=(const Binary& o) {
        size = o.size;
        minus = o.minus;
        for (int i = 0; i < size; i++) w[i] = o.w[i];
        return *this;
    }
    bool is_zero() const { return size == 0; }
    void trim() {
        while (size && !w[size - 1]) size--;
        if (!size) minus = false;
    }
    void grow() {
        if (size == MOST) throw TooLong();
        w[size++] = 0;
    }
};

struct Bits {
    int n;                   // words behind the point

    explicit Bits(long long digits) : n((int)std::min(digits / 19 + 2, (long long)Binary::MOST)) {
        if (n > Binary::MOST / 2) throw TooLong();
    }

    Binary whole(limb x) const {
        Binary r;
        for (int i = 0; i < n; i++) r.w[i] = 0;
        r.w[n] = x;
        r.size = n + 1;
        r.trim();
        return r;
    }

    static void multiply(Binary& x, limb c) {
        limb carry = 0;
        for (int i = 0; i < x.size; i++) {
            Wide t = add_wide(mul_wide(x.w[i], c), carry);
            x.w[i] = t.lo;
            carry = t.hi;
        }
        if (carry) {
            x.grow();
            x.w[x.size - 1] = carry;
        }
        x.trim();
    }

    static void divide(Binary& x, limb d) {              // towards zero
        if (d == 1) return;
        Divisor by(d);
        limb rest = 0;
        for (int i = x.size; i--;) x.w[i] = by.divide({rest, x.w[i]}, rest);
        x.trim();
    }

    // Without the lowest n words, and a few units too small in the last one.
    void multiply(Binary& r, const Binary& a, const Binary& b) const {   // r is neither a nor b
        int top = a.size + b.size - n;
        r.minus = a.minus != b.minus;
        if (!a.size || !b.size || top <= 0) {
            r.size = 0;
            r.minus = false;
            return;
        }
        if (top > Binary::MOST) throw TooLong();
        Total t;
        for (int k = std::max(n - 1, 0); k < n + top; k++) {
            for (int i = std::max(0, k - b.size + 1); i < a.size && i <= k; i++) t.add(mul_wide(a.w[i], b.w[k - i]));
            if (k >= n) r.w[k - n] = t.a;
            t.a = t.b;
            t.b = t.c;
            t.c = 0;
        }
        r.size = top;
        r.trim();
    }
    Binary times(const Binary& a, const Binary& b) const {
        Binary r;
        multiply(r, a, b);
        return r;
    }

    static void add(Binary& x, const Binary& y, bool opposite = false) {   // x += y, or x -= y
        bool y_minus = y.minus != opposite;
        if (!y.size) return;
        if (!x.size) {
            x = y;
            x.minus = y_minus;
            return;
        }
        if (x.minus == y_minus) {
            while (x.size < y.size) x.grow();
            limb carry = 0;
            for (int i = 0; i < x.size && (i < y.size || carry); i++) {
                limb a = x.w[i] + carry;
                carry = a < carry;
                limb b = a + (i < y.size ? y.w[i] : 0);
                carry += b < a;
                x.w[i] = b;
            }
            if (carry) {
                x.grow();
                x.w[x.size - 1] = 1;
            }
            return;
        }
        int order = compare(x, y);
        const Binary &big = order < 0 ? y : x, &small = order < 0 ? x : y;
        limb borrow = 0;
        int size = big.size;
        for (int i = 0; i < size; i++) {
            limb s = i < small.size ? small.w[i] : 0, a = big.w[i], d = a - s, r = d - borrow;
            borrow = (a < s) | (d < borrow);
            x.w[i] = r;
        }
        x.size = size;
        if (order < 0) x.minus = y_minus;
        x.trim();
    }

    static int compare(const Binary& a, const Binary& b) {   // of the sizes, without the signs
        if (a.size != b.size) return a.size < b.size ? -1 : 1;
        for (int i = a.size; i--;)
            if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
        return 0;
    }

    // From and to v / BASE**limbs
    Binary from(const BigInt& v, std::size_t limbs) const {
        Binary r;
        std::size_t low = std::min(limbs, v.size());
        for (std::size_t i = 0; i < limbs; i++) {
            if (i < low) {
                Binary here = whole(v[i]);
                add(r, here);
            }
            divide(r, BASE);
        }
        Binary above;
        for (std::size_t i = v.size(); i-- > low;) {
            multiply(above, BASE);
            Binary here = whole(v[i]);
            add(above, here);
        }
        add(r, above);
        r.minus = v.is_negative() && r.size;
        return r;
    }
    BigInt back(const Binary& x, std::size_t limbs) const {
        BigInt whole = x.size > n ? BigInt::from_words(reinterpret_cast<const std::uint64_t*>(x.w + n),
                                                      (std::size_t)(x.size - n))
                                  : BigInt();
        limb rest[Binary::MOST];
        for (int i = 0; i < n; i++) rest[i] = i < x.size ? x.w[i] : 0;
        Limbs out(limbs);
        for (std::size_t k = limbs; k--;) {
            limb carry = 0;
            for (int i = 0; i < n; i++) {
                Wide t = add_wide(mul_wide(rest[i], BASE), carry);
                rest[i] = t.lo;
                carry = t.hi;
            }
            out[k] = carry;
        }
        BigInt r = whole.raise_limbs(limbs) + BigInt::from_limbs(out.data(), limbs);
        return x.minus ? -std::move(r) : r;
    }
};

}  // namespace ash
