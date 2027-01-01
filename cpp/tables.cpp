// exp, sin and cos for up to about 5700 digits, where nearly all work happens.
//
// They use binary fixed point in plain arrays, and tables for the first digits of the argument. What is left is so
// small that a series of a few terms does the rest. They are added up in groups, so that most of the work is
// multiplying by single words (D. M. Smith 1989, with common denominators as in F. Johansson 2014).

#include <mutex>
#include <vector>

#include "fixed.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

using word = std::uint64_t;

constexpr int MOST = (int)WITH_TABLES + 4;              // words
constexpr int BITS = 5, LEVELS = 7;                // each level of the tables takes 5 bits off the argument
constexpr int LARGEST_GROUP = 30;
constexpr int FIRST = 3 << BITS, OTHERS = 1 << BITS;

// A number is W words, lowest first. The top one is the whole part.
struct Buffer {
    word v[MOST];
};

void multiply(word* r, const word* a, const word* b, int W) {   // rounds down, off by a few units in the last word
    // Only the columns that matter. Column k has the products a[i]*b[k - i].
    const int from = W >= 4 ? W - 3 : 0;
    word low = 0, middle = 0, high = 0, out[MOST];
    for (int k = from; k < 2 * W - 1; k++) {
        int i = k < W ? 0 : k - W + 1, end = k < W ? k : W - 1;
        for (; i <= end; i++) {
            Wide t = mul_wide(a[i], b[k - i]);
            low += t.lo;
            t.hi += low < t.lo;                    // can't overflow: hi is at most 2**64 - 2
            middle += t.hi;
            high += middle < t.hi;
        }
        if (k >= W - 1) out[k - W + 1] = low;
        low = middle;
        middle = high;
        high = 0;
    }
    std::memcpy(r, out, (std::size_t)W * 8);
}

void add_times(word* s, const word* x, word c, int W) {   // s += x * c
    word carry = 0;
    for (int i = 0; i < W; i++) {
        Wide t = add_wide(add_wide(mul_wide(x[i], c), s[i]), carry);
        s[i] = t.lo;
        carry = t.hi;
    }
}
void subtract_times(word* s, const word* x, word c, int W) {
    word carry = 0;
    for (int i = 0; i < W; i++) {
        Wide t = add_wide(mul_wide(x[i], c), carry);
        carry = t.hi + (s[i] < t.lo);
        s[i] -= t.lo;
    }
}
void add(word* r, const word* a, const word* b, int W) {
    word carry = 0;
    for (int i = 0; i < W; i++) {
        word t = a[i] + carry, u = t + b[i];
        carry = (t < carry) + (u < t);
        r[i] = u;
    }
}
void subtract(word* r, const word* a, const word* b, int W) {
    word borrow = 0;
    for (int i = 0; i < W; i++) {
        word t = a[i] - b[i], u = t - borrow;
        borrow = (a[i] < b[i]) + (t < borrow);
        r[i] = u;
    }
}
void negate(word* r, int W) {
    word carry = 1;
    for (int i = 0; i < W; i++) {
        r[i] = ~r[i] + carry;
        carry = carry && !r[i];
    }
}

void divide(word* r, word d, int W) {              // r may be below 0
    bool minus = r[W - 1] >> 63;
    if (minus) negate(r, W);
    int shift = leading_zeros(d);
    d <<= shift;
    word inverse = make_inverse(d), rest = 0;
    if (shift) rest = r[W - 1] >> (64 - shift);
    for (int i = W; i--;) {
        word u = shift ? r[i] << shift | (i ? r[i - 1] >> (64 - shift) : 0) : r[i];
        r[i] = div_wide({rest, u}, d, inverse, rest);
    }
    if (minus) negate(r, W);
}

void from_decimal(word* r, const BigInt& x, std::size_t n, int W) {   // x / BASE**n
    std::memset(r, 0, (std::size_t)W * 8);
    // from the lowest digits up: r = (r + x[i]) / BASE. The first ones only need a few words at the bottom,
    // but are divided by BASE many times, so they come out right in the end.
    for (std::size_t i = 0; i < n; i++) {
        word rest = i < x.size() ? x[i] : 0;
        for (int w = W - 1; w--;) r[w] = div_base({rest, r[w]}, rest);
    }
    r[W - 1] = n < x.size() ? x[n] : 0;
}

BigInt to_decimal(word* a, std::size_t n, int W) {
    std::vector<limb> out(n + 1);
    out[n] = a[W - 1];
    int low = 0;                                   // words below this one no longer matter
    for (std::size_t i = n; i--;) {
        word carry = 0;
        for (int w = low; w < W - 1; w++) {
            Wide t = add_wide(mul_wide(a[w], BASE), carry);
            a[w] = t.lo;
            carry = t.hi;
        }
        out[i] = carry;
        int left = (int)((double)i * 0.9865) + 3;  // a limb has 63.1 bits
        if (W - 1 - left > low) low = W - 1 - left;
    }
    return BigInt::from_limbs(out.data(), n + 1);
}

// ---- tables ----

struct Tables {
    int words = 0;
    std::vector<word> exp, sin, cos;               // entry i of a level is at (level * FIRST + i) * words
};

const word* entry(const std::vector<word>& t, int words, int level, int i, int W) {
    return t.data() + (std::size_t)((level * FIRST + i) * words + words - W);
}

// One set for each of a few sizes, made when first needed.
const Tables& tables(int W, bool angles) {
    static Tables made[2][12];
    static std::once_flag once[2][12];
    int size = 12, k = 0;
    while (size < W) size += size / 2, k++;
    if (size > MOST) size = MOST;
    Tables& t = made[angles][k];
    std::call_once(once[angles][k], [&] {
        std::size_t n = (std::size_t)size;         // limbs, a bit more than fit
        t.words = size;
        std::size_t room = (std::size_t)(LEVELS * FIRST * size);
        Buffer step[2];
        if (angles) t.sin.resize(room), t.cos.resize(room);
        else t.exp.resize(room);
        for (int level = 0; level < LEVELS; level++) {
            BigInt x = BigInt(1).raise_limbs(n);
            x = x.over(limb(1) << BITS * (level + 1));
            auto at = [&](std::vector<word>& v, int i) { return v.data() + (std::size_t)((level * FIRST + i) * size); };
            if (angles) {
                SinCos first = series_sin_cos(x, n);
                from_decimal(step[0].v, first.sin, n, size);
                from_decimal(step[1].v, first.cos, n, size);
                at(t.cos, 0)[size - 1] = 1;
            } else {
                from_decimal(step[0].v, series_exp(x, n), n, size);
                at(t.exp, 0)[size - 1] = 1;
            }
            for (int i = 1; i < (level || angles ? OTHERS : FIRST); i++) {
                Buffer a, b;
                if (!angles) {
                    multiply(at(t.exp, i), at(t.exp, i - 1), step[0].v, size);
                    continue;
                }
                multiply(a.v, at(t.sin, i - 1), step[1].v, size);
                multiply(b.v, at(t.cos, i - 1), step[0].v, size);
                add(at(t.sin, i), a.v, b.v, size);
                multiply(a.v, at(t.cos, i - 1), step[1].v, size);
                multiply(b.v, at(t.sin, i - 1), step[0].v, size);
                subtract(at(t.cos, i), a.v, b.v, size);
            }
        }
    });
    return t;
}

// Take the table indexes off the top of x.
void split(word* x, int W, int levels, int* index) {
    word top = x[W - 2];
    index[0] = (int)(x[W - 1] << BITS | top >> (64 - BITS));
    for (int k = 1; k < levels; k++) index[k] = (int)(top >> (64 - BITS * (k + 1)) & (OTHERS - 1));
    x[W - 1] = 0;
    x[W - 2] = top & (~word(0) >> BITS * levels);
}

int terms_for(int W, int levels, int step) {       // of the series in x**step, for x < 2**-(BITS*levels)
    double bits = 64.0 * (W - 1) + 4, have = 0;
    int k = 0;
    while (have < bits) {
        for (int j = 0; j < step; j++) k++, have += flt::log2((double)k) + BITS * levels;
    }
    return k / step + 1;
}

// The sum of x**k / (step*k + first)! for k < terms, where powers[i] is x**i and there are `group` of them after
// the first. With alternate, every second term is subtracted.
void series(word* s, const Buffer* powers, int group, int terms, int step, int first, bool alternate, int W) {
    std::memset(s, 0, (std::size_t)W * 8);
    // 1/k! is written as c / (last of its run)!, so that c is a whole number in one word
    word c = 1;
    for (int k = terms - 1; k >= 0; k--) {
        int i = k % group;
        if (i == 0) {
            s[W - 1] += c;
        } else if (alternate && k % 2) {
            subtract_times(s, powers[i].v, c, W);
        } else {
            add_times(s, powers[i].v, c, W);
        }
        int n = step * k + first;                  // this was over n!, the next one is over (n - step)!
        word more = 1;
        for (int j = 0; j < step && n - j > 0; j++) more *= (word)(n - j);
        if (k == 0) {
            divide(s, c, W);                       // first! is 1
        } else if (mul_high(c, more) || (c * more) >> 62) {
            divide(s, c, W);                       // now the sum is over n! again
            divide(s, more, W);
            c = 1;
        } else {
            c *= more;
        }
        if (i == 0 && k) multiply(s, s, powers[group].v, W);
    }
}

int group_for(int terms) {
    int g = 2;
    while (g * g < terms) g += 2;
    return g;
}

void make_powers(Buffer* powers, int group, int W) {   // powers[1] is there
    for (int i = 2; i <= group; i++) multiply(powers[i].v, powers[i / 2].v, powers[i - i / 2].v, W);
}

// How many terms and groups a size needs, worked out once.
struct Plan {
    int levels, terms, group;
};
struct Plans {
    Plan of[MOST + 1];

    Plans(int step) {
        for (int W = 3; W <= MOST; W++) {
            int levels = step == 1 ? (W > 11 ? 7 : 5) : W > 8 ? 5 : 3, terms = terms_for(W, levels, step);
            of[W] = {levels, terms, group_for(terms)};
        }
    }
};

int words_for(std::size_t n) { return (int)((double)n * 0.9862) + 3; }

}  // namespace

BigInt table_exp(const BigInt& x, std::size_t n) {
    static const Plans plans(1);
    const int W = words_for(n);
    const Plan plan = plans.of[W];
    const Tables& t = tables(W, false);
    Buffer powers[LARGEST_GROUP + 1], total;
    from_decimal(powers[1].v, x, n, W);
    int index[LEVELS];
    split(powers[1].v, W, plan.levels, index);
    make_powers(powers, plan.group, W);
    series(total.v, powers, plan.group, plan.terms, 1, 0, false, W);
    for (int level = plan.levels; level--;)
        if (index[level]) multiply(total.v, total.v, entry(t.exp, t.words, level, index[level], W), W);
    return to_decimal(total.v, n, W);
}

SinCos table_sin_cos(const BigInt& x, std::size_t n) {
    static const Plans plans(2);
    const int W = words_for(n);
    const Plan plan = plans.of[W];
    const Tables& t = tables(W, true);
    Buffer powers[LARGEST_GROUP + 1], r, sin, cos;
    from_decimal(r.v, x, n, W);
    int index[LEVELS];
    split(r.v, W, plan.levels, index);
    multiply(powers[1].v, r.v, r.v, W);
    make_powers(powers, plan.group, W);
    series(sin.v, powers, plan.group, plan.terms, 2, 1, true, W);
    series(cos.v, powers, plan.group, plan.terms, 2, 0, true, W);
    multiply(sin.v, sin.v, r.v, W);
    for (int level = plan.levels; level--;) {
        if (!index[level]) continue;
        const word *s = entry(t.sin, t.words, level, index[level], W), *c = entry(t.cos, t.words, level, index[level], W);
        Buffer a, b, d, e;
        multiply(a.v, sin.v, c, W);
        multiply(b.v, cos.v, s, W);
        multiply(d.v, cos.v, c, W);
        multiply(e.v, sin.v, s, W);
        add(sin.v, a.v, b.v, W);
        subtract(cos.v, d.v, e.v, W);
    }
    return SinCos{to_decimal(sin.v, n, W), to_decimal(cos.v, n, W)};
}

}  // namespace ash
