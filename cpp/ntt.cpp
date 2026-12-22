// Fast multiplication of huge numbers.
//
// The product's columns are computed modulo three 62-bit primes with number
// theoretic transforms (exact FFTs), then put back together with the Chinese
// remainder theorem. The butterflies follow D. Harvey, "Faster arithmetic for
// number-theoretic transforms" (2014): values stay below 4p between steps.

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "multiply.hpp"

namespace ash {
namespace {

// Each prime is 1 modulo 3 * 2**40, and G generates its multiplicative group.
constexpr limb P1 = 0x3fffc00000000001ull, G1 = 11;
constexpr limb P2 = 0x3fff840000000001ull, G2 = 19;
constexpr limb P3 = 0x3fff810000000001ull, G3 = 5;

constexpr limb negative_inverse(limb p) {   // -1/p modulo 2**64
    limb x = 1;
    for (int i = 0; i < 6; i++) x *= 2 - p * x;
    return ~x + 1;
}

struct Factor {   // a constant w with floor(w * 2**64 / p)
    limb w, quotient;
};

template <limb P, limb G>
struct Field {
    static limb divide(Wide u, limb& r) {   // needs u.hi < P
        static const Divisor divisor(P);
        return divisor.divide(u, r);
    }

    static limb mul(limb a, limb b) {       // for a, b < 2P
        limb r;
        Wide t = mul_wide(a, b);
        t.hi %= P;
        divide(t, r);
        return r;
    }

    static limb power(limb a, limb n) {
        limb r = 1;
        for (; n; n >>= 1, a = mul(a, a))
            if (n & 1) r = mul(r, a);
        return r;
    }

    static limb inverse(limb a) { return power(a, P - 2); }

    static Factor factor(limb w) {
        limb r;
        return {w, divide({w, 0}, r)};
    }

    static limb montgomery_one() {          // 2**64 modulo P
        limb r;
        divide({1, 0}, r);
        return r;
    }

    // x * w for any x, in [0, 2P).
    static limb mul(limb x, Factor f) { return x * f.w - mul_high(x, f.quotient) * P; }

    // a * b / 2**64 for a * b < 2**64 * P, in [0, 2P).
    static limb montgomery(limb a, limb b) {
        constexpr limb k = negative_inverse(P);
        Wide t = mul_wide(a, b);
        return t.hi + mul_high(t.lo * k, P) + (t.lo != 0);
    }

    static limb below_2p(limb x) { return x >= 2 * P ? x - 2 * P : x; }
    static limb below_p(limb x) { return x >= P ? x - P : x; }

    // Roots of unity in bit-reversed order. One table works for every length.
    struct Roots {
        std::vector<Factor> forward, backward;

        void grow(std::size_t n) {
            if (forward.empty()) {
                forward.push_back(factor(1));
                backward.push_back(factor(1));
            }
            while (forward.size() < n) {
                std::size_t m = forward.size();
                limb w = power(G, (P - 1) / (4 * m));
                Factor f = factor(w), b = factor(inverse(w));
                forward.reserve(2 * m);
                backward.reserve(2 * m);
                for (std::size_t i = 0; i < m; i++) {
                    forward.push_back(factor(below_p(mul(forward[i].w, f))));
                    backward.push_back(factor(below_p(mul(backward[i].w, b))));
                }
            }
        }
    };

    static Roots& roots() {
        static thread_local Roots table;
        return table;
    }

    static constexpr std::size_t IN_CACHE = 2048;

    // Entries below 4P in and out. Works on block i of its layer.
    static void forward(limb* x, std::size_t n, std::size_t i, const Factor* w) {
        std::size_t blocks = 1;
        for (std::size_t half = n / 2; half; half /= 2, blocks *= 2, i *= 2) {
            for (std::size_t b = 0; b < blocks; b++) {
                Factor f = w[i + b];
                limb* lo = x + 2 * half * b;
                limb* hi = lo + half;
                for (std::size_t j = 0; j < half; j++) {
                    limb u = below_2p(lo[j]), v = mul(hi[j], f);
                    lo[j] = u + v;
                    hi[j] = u - v + 2 * P;
                }
            }
            if (n > IN_CACHE) {   // finish each half on its own
                forward(x, half, 2 * i, w);
                forward(x + half, half, 2 * i + 1, w);
                return;
            }
        }
    }

    // Entries below 2P in and out. The result is n times too big.
    static void backward(limb* x, std::size_t n, std::size_t i, const Factor* w) {
        std::size_t start = 1;
        if (n > IN_CACHE) {
            start = n / 2;
            backward(x, start, 2 * i, w);
            backward(x + start, start, 2 * i + 1, w);
        }
        for (std::size_t half = start; half < n; half *= 2) {
            std::size_t blocks = n / (2 * half);
            for (std::size_t b = 0; b < blocks; b++) {
                Factor f = w[i * blocks + b];
                limb* lo = x + 2 * half * b;
                limb* hi = lo + half;
                for (std::size_t j = 0; j < half; j++) {
                    limb u = lo[j], v = hi[j];
                    lo[j] = below_2p(u + v);
                    hi[j] = mul(u - v + 2 * P, f);
                }
            }
        }
    }

    // Lengths are 2**k or 3 * 2**k. For the second kind, split into three first.
    static void transform(limb* x, std::size_t n, const Roots& t) {
        if (n % 3) return forward(x, n, 0, t.forward.data());
        std::size_t m = n / 3;
        Factor cube = factor(power(G, (P - 1) / 3));
        limb root = power(G, (P - 1) / n);
        Factor step1 = factor(root), step2 = factor(mul(root, root));
        limb one = montgomery_one(), w1 = one, w2 = one;   // Montgomery form
        limb *a = x, *b = x + m, *c = x + 2 * m;
        for (std::size_t j = 0; j < m; j++) {
            limb u = a[j], v = b[j], w = c[j];
            limb s = mul(v - w + 2 * P, cube);
            limb bent1 = below_2p(below_2p(u - w + 2 * P) + s);
            limb bent2 = below_2p(below_2p(u - v + 2 * P) - s + 2 * P);
            a[j] = below_2p(below_2p(u + v) + w);
            b[j] = montgomery(bent1, w1);
            c[j] = montgomery(bent2, w2);
            w1 = mul(w1, step1);
            w2 = mul(w2, step2);
        }
        for (int k = 0; k < 3; k++) forward(x + k * m, m, 0, t.forward.data());
    }

    static void untransform(limb* x, std::size_t n, const Roots& t) {
        if (n % 3) return backward(x, n, 0, t.backward.data());
        std::size_t m = n / 3;
        for (int k = 0; k < 3; k++) backward(x + k * m, m, 0, t.backward.data());
        Factor cube = factor(power(G, (P - 1) / 3));
        limb root = inverse(power(G, (P - 1) / n));
        Factor step1 = factor(root), step2 = factor(mul(root, root));
        limb one = montgomery_one(), w1 = one, w2 = one;
        limb *a = x, *b = x + m, *c = x + 2 * m;
        for (std::size_t j = 0; j < m; j++) {
            limb u = a[j], v = montgomery(b[j], w1), w = montgomery(c[j], w2);
            limb s = mul(v - w + 2 * P, cube);
            a[j] = below_2p(below_2p(u + v) + w);
            b[j] = below_2p(below_2p(u - v + 2 * P) - s + 2 * P);
            c[j] = below_2p(below_2p(u - w + 2 * P) + s);
            w1 = mul(w1, step1);
            w2 = mul(w2, step2);
        }
    }

    static void load(limb* x, std::size_t n, const limb* a, std::size_t an) {
        for (std::size_t i = 0; i < an; i++) x[i] = below_2p(a[i]);   // 10**19 < 4P
        std::fill(x + an, x + n, limb(0));
    }

    // out = the columns of a * b modulo P. work has n limbs.
    static void convolve(limb* out, limb* work, std::size_t n, const limb* a, std::size_t an,
                         const limb* b, std::size_t bn) {
        Roots& t = roots();
        t.grow(n % 3 ? n / 2 : n / 6);
        load(out, n, a, an);
        transform(out, n, t);
        const limb* other = out;
        if (a != b || an != bn) {
            load(work, n, b, bn);
            transform(work, n, t);
            other = work;
        }
        for (std::size_t i = 0; i < n; i++)
            out[i] = montgomery(below_2p(out[i]), below_2p(other[i]));
        untransform(out, n, t);
        Factor scale = factor(mul(montgomery_one(), inverse(n % P)));   // 2**64 / n
        for (std::size_t i = 0; i < an + bn - 1; i++) out[i] = below_p(mul(out[i], scale));
    }
};

using F1 = Field<P1, G1>;
using F2 = Field<P2, G2>;
using F3 = Field<P3, G3>;

std::size_t transform_length(std::size_t need) {
    std::size_t n = 4;
    while (n < need) n *= 2;
    return n >= 16 && n / 4 * 3 >= need ? n / 4 * 3 : n;
}

}  // namespace

void multiply_ntt(limb* r, const limb* a, std::size_t an, const limb* b, std::size_t bn) {
    std::size_t columns = an + bn - 1, n = transform_length(columns);
    if (n > (std::size_t(1) << 40)) throw std::length_error("number too large to multiply");
    std::vector<limb> space(4 * n);
    limb *x1 = space.data(), *x2 = x1 + n, *x3 = x2 + n, *work = x3 + n;
    F1::convolve(x1, work, n, a, an, b, bn);
    F2::convolve(x2, work, n, a, an, b, bn);
    F3::convolve(x3, work, n, a, an, b, bn);

    const Factor inverse12 = F2::factor(F2::inverse(P1 % P2));
    const Factor inverse13 = F3::factor(F3::inverse(P1 % P3));
    const Factor inverse23 = F3::factor(F3::inverse(P2 % P3));
    Total t;
    for (std::size_t i = 0; i < columns; i++) {
        // The column is v1 + P1 * (v2 + P2 * v3). P1 < 2 * P2 and P2 < 2 * P3.
        limb v1 = x1[i];
        limb v2 = F2::below_p(F2::mul(x2[i] + 2 * P2 - v1, inverse12));
        limb s = F3::below_p(F3::mul(x3[i] + 2 * P3 - v1, inverse13));
        limb v3 = F3::below_p(F3::mul(s + 2 * P3 - v2, inverse23));
        Wide inner = add_wide(mul_wide(P2, v3), v2);
        Wide low = mul_wide(P1, inner.lo), high = mul_wide(P1, inner.hi);
        t.add(low);
        t.b += high.lo;
        t.c += high.hi + (t.b < high.lo);
        t.add({0, v1});
        r[i] = t.pop();
    }
    r[columns] = t.a;
}

}  // namespace ash
