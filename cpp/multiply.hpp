// Multiplication of unsigned limb arrays, lowest limb first.
#pragma once

#include "limb.hpp"

namespace ash {

enum class Method { automatic, schoolbook, karatsuba, ntt };

// r = a * b. r has room for an + bn limbs and does not overlap a or b.
void multiply(limb* r, const limb* a, std::size_t an, const limb* b, std::size_t bn,
              Method method = Method::automatic);

// The same with number theoretic transforms, for huge inputs.
void multiply_ntt(limb* r, const limb* a, std::size_t an, const limb* b, std::size_t bn);

// r = a + b for an >= bn. Returns the carry. r may be a or b.
inline limb add_limbs(limb* r, const limb* a, std::size_t an, const limb* b, std::size_t bn) {
    limb carry = 0;
    std::size_t i = 0;
    for (; i < bn; i++) {
        limb room = BASE - (b[i] + carry), x = a[i];
        carry = x >= room;
        r[i] = carry ? x - room : x + (BASE - room);
    }
    for (; i < an && carry; i++) {
        carry = a[i] == BASE - 1;
        r[i] = carry ? 0 : a[i] + 1;
    }
    if (r != a)
        for (; i < an; i++) r[i] = a[i];
    return carry;
}

// r = a - b for an >= bn. Returns the borrow. r may be a or b.
inline limb sub_limbs(limb* r, const limb* a, std::size_t an, const limb* b, std::size_t bn) {
    limb borrow = 0;
    std::size_t i = 0;
    for (; i < bn; i++) {
        limb y = b[i] + borrow, x = a[i];
        borrow = x < y;
        r[i] = borrow ? x + (BASE - y) : x - y;
    }
    for (; i < an && borrow; i++) {
        borrow = a[i] == 0;
        r[i] = borrow ? BASE - 1 : a[i] - 1;
    }
    if (r != a)
        for (; i < an; i++) r[i] = a[i];
    return borrow;
}

inline int compare_limbs(const limb* a, const limb* b, std::size_t n) {
    while (n--)
        if (a[n] != b[n]) return a[n] < b[n] ? -1 : 1;
    return 0;
}

}  // namespace ash
