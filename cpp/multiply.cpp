#include "multiply.hpp"

#include <algorithm>
#include <vector>

namespace ash {
namespace {

// Limb counts where the next method starts to win. Measured, not derived.
constexpr std::size_t KARATSUBA_FROM = 48;
constexpr std::size_t NTT_FROM = 320;

// Column by column, so each column needs only one division by 10**19.
void schoolbook(limb* r, const limb* a, std::size_t an, const limb* b, std::size_t bn) {
    Total t;
    for (std::size_t k = 0; k + 1 < an + bn; k++) {
        std::size_t from = k < bn ? 0 : k - bn + 1;
        std::size_t to = std::min(k + 1, an);
        for (std::size_t i = from; i < to; i++) t.add(mul_wide(a[i], b[k - i]));
        r[k] = t.pop();
    }
    r[an + bn - 1] = t.a;
}

// a * a needs each cross product only once. The carry is kept apart from the
// column so that the column can be doubled.
void schoolbook_square(limb* r, const limb* a, std::size_t n) {
    Wide carry{0, 0};
    for (std::size_t k = 0; k + 1 < 2 * n; k++) {
        Total t;
        for (std::size_t i = k < n ? 0 : k - n + 1; 2 * i < k; i++)
            t.add(mul_wide(a[i], a[k - i]));
        t.twice();
        if (k % 2 == 0) t.add(mul_wide(a[k / 2], a[k / 2]));
        t.add(carry);
        r[k] = t.pop();
        carry = {t.b, t.a};
    }
    r[2 * n - 1] = carry.lo;
}

// r = |a - b| for an >= bn, both padded to an limbs. Returns true if a < b.
bool distance(limb* r, const limb* a, std::size_t an, const limb* b, std::size_t bn) {
    bool high = false;
    for (std::size_t i = bn; i < an; i++) high |= a[i] != 0;
    if (high || compare_limbs(a, b, bn) >= 0) {
        sub_limbs(r, a, an, b, bn);
        return false;
    }
    sub_limbs(r, b, bn, a, bn);
    std::fill(r + bn, r + an, limb(0));
    return true;
}

// Equal lengths. work needs 4n + 128 limbs.
void karatsuba(limb* r, const limb* a, const limb* b, std::size_t n, limb* work,
               std::size_t cutoff) {
    if (n < cutoff) {
        if (a == b)
            schoolbook_square(r, a, n);
        else
            schoolbook(r, a, n, b, n);
        return;
    }
    std::size_t h = (n + 1) / 2, top = n - h;
    bool negative = distance(r, a, h, a + h, top);
    if (a == b) {
        negative = false;
        karatsuba(work, r, r, h, work + 2 * h, cutoff);
    } else {
        negative ^= distance(r + h, b, h, b + h, top);
        karatsuba(work, r, r + h, h, work + 2 * h, cutoff);
    }
    limb* middle = work + 2 * h;
    karatsuba(r, a, b, h, middle, cutoff);
    karatsuba(r + 2 * h, a + h, b + h, top, middle, cutoff);
    middle[2 * h] = add_limbs(middle, r, 2 * h, r + 2 * h, 2 * top);
    if (negative)
        middle[2 * h] += add_limbs(middle, middle, 2 * h, work, 2 * h);
    else
        middle[2 * h] -= sub_limbs(middle, middle, 2 * h, work, 2 * h);
    std::size_t space = 2 * n - h, size = std::min(2 * h + 1, space);   // what is cut off is 0
    add_limbs(r + h, r + h, space, middle, size);
}

}  // namespace

void multiply(limb* r, const limb* a, std::size_t an, const limb* b, std::size_t bn,
              Method method) {
    if (an < bn) {
        std::swap(a, b);
        std::swap(an, bn);
    }
    if (bn == 0) {
        std::fill(r, r + an, limb(0));
        return;
    }
    if (method == Method::automatic)
        method = bn < KARATSUBA_FROM ? Method::schoolbook
                 : bn < NTT_FROM     ? Method::karatsuba
                                     : Method::ntt;
    if (method == Method::schoolbook) {
        if (a == b && an == bn)
            schoolbook_square(r, a, an);
        else
            schoolbook(r, a, an, b, bn);
        return;
    }
    if (method == Method::ntt && an <= 4 * bn) return multiply_ntt(r, a, an, b, bn);

    std::size_t cutoff = method == Method::karatsuba && bn < KARATSUBA_FROM ? 4 : KARATSUBA_FROM;
    std::vector<limb> work(method == Method::karatsuba ? 4 * bn + 128 : 0);
    if (an == bn) return karatsuba(r, a, b, an, work.data(), cutoff);

    // Very different lengths: cut the long one into pieces as long as the short one.
    std::vector<limb> piece(2 * bn);
    std::fill(r, r + an + bn, limb(0));
    for (std::size_t i = 0; i < an; i += bn) {
        std::size_t n = std::min(bn, an - i);
        if (n < bn)
            multiply(piece.data(), b, bn, a + i, n);
        else if (method == Method::ntt)
            multiply_ntt(piece.data(), a + i, n, b, bn);
        else
            karatsuba(piece.data(), a + i, b, n, work.data(), cutoff);
        add_limbs(r + i, r + i, an + bn - i, piece.data(), n + bn);
    }
}

}  // namespace ash
