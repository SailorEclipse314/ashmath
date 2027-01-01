// Single-word building blocks. A "limb" is one chunk of 19 decimal digits.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace ash {

using limb = std::uint64_t;

constexpr int LIMB_DIGITS = 19;
constexpr limb BASE = 10000000000000000000ull;     // 10**19
constexpr limb BASE_INVERSE = 0xd83c94fb6d2ac34aull;  // (2**128 - 1) // BASE - 2**64

struct Wide {   // hi * 2**64 + lo
    limb hi, lo;
};

inline Wide mul_wide(limb a, limb b) {
#if defined(__SIZEOF_INT128__)
    unsigned __int128 t = (unsigned __int128)a * b;
    return {(limb)(t >> 64), (limb)t};
#elif defined(_M_X64)
    Wide t;
    t.lo = _umul128(a, b, &t.hi);
    return t;
#elif defined(_M_ARM64)
    return {__umulh(a, b), a * b};
#else
#error "ashmath needs a 64-bit compiler"
#endif
}

inline limb mul_high(limb a, limb b) { return mul_wide(a, b).hi; }

inline Wide add_wide(Wide a, limb b) {
    limb lo = a.lo + b;
    return {a.hi + (lo < b), lo};
}

inline int leading_zeros(limb x) {   // x must not be 0
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    for (int step = 32; step; step /= 2)
        if (!(x >> (64 - step))) {
            n += step;
            x <<= step;
        }
    return n;
#endif
}

// Divide u by d using a precomputed inverse (Moller and Granlund, 2011).
// Needs d >= 2**63 and u.hi < d. Returns the quotient and sets r.
inline limb div_wide(Wide u, limb d, limb inverse, limb& r) {
    Wide q = mul_wide(inverse, u.hi);
    q = add_wide(q, u.lo);
    q.hi += u.hi + 1;
    r = u.lo - q.hi * d;
    if (r > q.lo) {
        q.hi--;
        r += d;
    }
    if (r >= d) {
        q.hi++;
        r -= d;
    }
    return q.hi;
}

inline limb div_base(Wide u, limb& r) { return div_wide(u, BASE, BASE_INVERSE, r); }

// (2**128 - 1) // d - 2**64 for d >= 2**63.
inline limb make_inverse(limb d) {
#if defined(__SIZEOF_INT128__)
    return (limb)(((unsigned __int128)~d << 64 | ~limb(0)) / d);
#elif defined(_M_X64)
    limb r;
    return _udiv128(~d, ~limb(0), d, &r);
#else
    limb rem = ~d, q = 0;      // one bit at a time
    for (int i = 0; i < 64; i++) {
        bool carry = rem >> 63;
        rem = (rem << 1) | 1;
        q <<= 1;
        if (carry || rem >= d) {
            rem -= d;
            q |= 1;
        }
    }
    return q;
#endif
}

// Division by any nonzero word.
struct Divisor {
    limb d, inverse;
    int shift;

    explicit Divisor(limb x) : shift(leading_zeros(x)) {
        d = x << shift;
        inverse = make_inverse(d);
    }

    // Needs u < x * 2**64.
    limb divide(Wide u, limb& r) const {
        if (shift) {
            u.hi = (u.hi << shift) | (u.lo >> (64 - shift));
            u.lo <<= shift;
        }
        limb q = div_wide(u, d, inverse, r);
        r >>= shift;
        return q;
    }
};

// A 192-bit running total for adding up products.
struct Total {
    limb a = 0, b = 0, c = 0;   // lowest word first

    void add(Wide t) {
#if defined(__SIZEOF_INT128__)
        unsigned __int128 s = ((unsigned __int128)b << 64 | a);
        unsigned __int128 p = ((unsigned __int128)t.hi << 64 | t.lo);
        s += p;
        c += s < p;
        a = (limb)s;
        b = (limb)(s >> 64);
#elif defined(_M_X64)
        unsigned char k = _addcarry_u64(0, a, t.lo, &a);
        k = _addcarry_u64(k, b, t.hi, &b);
        c += k;
#else
        a += t.lo;
        limb k = a < t.lo;
        b += k;
        c += b < k;
        b += t.hi;
        c += b < t.hi;
#endif
    }

    void twice() {
        c = (c << 1) | (b >> 63);
        b = (b << 1) | (a >> 63);
        a <<= 1;
    }

    // Take out the lowest base-10**19 digit and keep the rest. Needs c < BASE.
    limb pop() {
        limb r;
        limb q1 = div_base({c, b}, r);
        limb q0 = div_base({r, a}, r);
        a = q0;
        b = q1;
        c = 0;
        return r;
    }
};

}  // namespace ash
