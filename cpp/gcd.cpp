// The gcd of large whole numbers kept in binary words, lowest first, by D. H. Lehmer's
// method: most steps of Euclid's method can be found from the leading words alone.

#include <utility>
#include <vector>

#include "gcd.hpp"
#include "limb.hpp"

namespace ash {
namespace {

using Words = std::vector<std::uint64_t>;

void trim(Words& a) {
    while (!a.empty() && !a.back()) a.pop_back();
}

int compare(const Words& a, const Words& b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t i = a.size(); i--;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

std::size_t bits(const Words& a) {
    return a.empty() ? 0 : 64 * a.size() - (std::size_t)leading_zeros(a.back());
}

std::uint64_t bits_from(const Words& a, std::size_t shift) {   // floor(a / 2**shift), one word of it
    std::size_t i = shift / 64, s = shift % 64;
    std::uint64_t x = i < a.size() ? a[i] >> s : 0;
    if (s && i + 1 < a.size()) x |= a[i + 1] << (64 - s);
    return x;
}

// x * a - y * b, which must not be negative
Words combine(const Words& a, std::uint64_t x, const Words& b, std::uint64_t y) {
    std::size_t n = (a.size() > b.size() ? a.size() : b.size()) + 1;
    Words r(n);
    std::uint64_t up = 0, down = 0, borrow = 0;
    for (std::size_t i = 0; i < n; i++) {
        Wide p = add_wide(mul_wide(i < a.size() ? a[i] : 0, x), up);
        Wide q = add_wide(mul_wide(i < b.size() ? b[i] : 0, y), down);
        up = p.hi;
        down = q.hi;
        std::uint64_t t = p.lo - q.lo, s = t - borrow;
        borrow = (p.lo < q.lo) + (t < borrow);
        r[i] = s;
    }
    trim(r);
    return r;
}

// a modulo b, for numbers of about the same size
void remainder(Words& a, const Words& b) {
    while (compare(a, b) >= 0) {
        std::size_t shift = bits(a) - bits(b);
        for (;; shift--) {                       // at most twice
            Words moved(shift / 64 + b.size() + 1);
            int s = (int)(shift % 64);
            for (std::size_t i = 0; i < b.size(); i++) {
                moved[i + shift / 64] |= b[i] << s;
                if (s) moved[i + shift / 64 + 1] |= b[i] >> (64 - s);
            }
            trim(moved);
            if (compare(a, moved) >= 0) {
                a = combine(a, 1, moved, 1);
                break;
            }
        }
    }
}

}  // namespace

std::vector<std::uint64_t> gcd_words(std::vector<std::uint64_t> a, std::vector<std::uint64_t> b) {
    trim(a);
    trim(b);
    if (compare(a, b) < 0) std::swap(a, b);
    while (a.size() > 1 && !b.empty()) {
        std::size_t shift = bits(a) - 62;
        std::int64_t x = (std::int64_t)bits_from(a, shift), y = (std::int64_t)bits_from(b, shift);
        // the numbers so far are p*a + q*b and r*a + s*b
        std::int64_t p = 1, q = 0, r = 0, s = 1;
        while (y + r != 0 && y + s != 0) {
            std::int64_t n = (x + p) / (y + r);
            if (n != (x + q) / (y + s)) break;
            std::int64_t t = p - n * r;
            p = std::exchange(r, t);
            t = q - n * s;
            q = std::exchange(s, t);
            t = x - n * y;
            x = std::exchange(y, t);
        }
        if (q == 0) {
            remainder(a, b);
            std::swap(a, b);
            continue;
        }
        auto mix = [&](std::int64_t u, std::int64_t v) {     // one is negative, or 0
            return v <= 0 ? combine(a, (std::uint64_t)u, b, (std::uint64_t)-v)
                          : combine(b, (std::uint64_t)v, a, (std::uint64_t)-u);
        };
        Words next = mix(p, q);
        b = mix(r, s);
        a = std::move(next);
    }
    if (b.empty()) return a;
    std::uint64_t x = a[0], y = b[0];
    while (y) x = std::exchange(y, x % y);
    return {x};
}

}  // namespace ash
