#include "primes.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <thread>

#include "parallel.hpp"

namespace ash {
namespace {

using word = std::uint64_t;

word square_root(word n) {
    word r = (word)std::sqrt((double)n);
    while (r * r > n) r--;
    while ((r + 1) * (r + 1) <= n) r++;
    return r;
}

// ---------------------------------------------------------------------------
// Whole numbers of W words, lowest first, and arithmetic modulo an odd one
// (P. Montgomery, 1985).
// ---------------------------------------------------------------------------

template <int W>
struct Words {
    word v[W] = {};

    friend bool operator==(const Words& a, const Words& b) { return std::equal(a.v, a.v + W, b.v); }
    friend bool operator<(const Words& a, const Words& b) {
        for (int i = W; i--;)
            if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
        return false;
    }
    bool is_zero() const { return *this == Words(); }

    word subtract(const Words& o) {   // returns the borrow
        word borrow = 0;
        for (int i = 0; i < W; i++) {
            word x = v[i] - o.v[i], y = x - borrow;
            borrow = (v[i] < o.v[i]) | (x < borrow);
            v[i] = y;
        }
        return borrow;
    }
    word add(const Words& o) {        // returns the carry
        word carry = 0;
        for (int i = 0; i < W; i++) {
            Wide t = add_wide(add_wide({0, v[i]}, o.v[i]), carry);
            v[i] = t.lo;
            carry = t.hi;
        }
        return carry;
    }
    void halve() {
        for (int i = 0; i < W; i++) v[i] = v[i] >> 1 | (i + 1 < W ? v[i + 1] << 63 : 0);
    }
};

template <int W>
Words<W> to_words(const BigInt& x) {
    Words<W> r;
    for (std::size_t i = x.size(); i--;) {   // r = r * BASE + x[i]
        word carry = x[i];
        for (int j = 0; j < W; j++) {
            Wide t = add_wide(mul_wide(r.v[j], BASE), carry);
            r.v[j] = t.lo;
            carry = t.hi;
        }
    }
    return r;
}

template <int W>
BigInt to_bigint(const Words<W>& x) {
    BigInt r;
    for (int i = W; i--;)                    // two steps of 2**32
        r = (r * BigInt(1ll << 32) + BigInt((long long)(x.v[i] >> 32))) * BigInt(1ll << 32) +
            BigInt((long long)(x.v[i] & 0xffffffff));
    return r;
}

template <int W>
Words<W> gcd(Words<W> a, Words<W> odd) {
    while (!a.is_zero()) {
        while (!(a.v[0] & 1)) a.halve();
        if (a < odd) std::swap(a, odd);
        a.subtract(odd);
    }
    return odd;
}

template <int W>
class Modulus {
public:
    using Number = Words<W>;   // x stands for x / 2**(64 * W)

    explicit Modulus(const Number& n) : n_(n) {
        word x = n.v[0];                     // each step doubles the number of right bits
        for (int i = 0; i < 5; i++) x *= 2 - n.v[0] * x;
        inverse_ = 0 - x;
        Number r;                            // 1, doubled until it's 2**(64 * W)
        r.v[0] = 1;
        for (int i = 0; i < 64 * W; i++) r = add(r, r);
        one_ = r;
        for (int i = 0; i < 64 * W; i++) r = add(r, r);
        square_ = r;
    }

    const Number& one() const { return one_; }
    Number make(word x) const {
        Number r;
        r.v[0] = x;
        return multiply(r, square_);
    }
    Number negative(const Number& x) const {
        Number r = n_;
        r.subtract(x);
        return r;
    }

    Number add(Number a, const Number& b) const {   // a, b < n
        if (a.add(b) || !(a < n_)) a.subtract(n_);
        return a;
    }
    Number difference(Number a, const Number& b) const {
        if (a.subtract(b)) a.add(n_);
        return a;
    }

    Number multiply(const Number& a, const Number& b) const {
        word t[W + 2] = {};
        for (int i = 0; i < W; i++) {
            word carry = 0;
            for (int j = 0; j < W; j++) {
                Wide s = add_wide(add_wide(mul_wide(a.v[i], b.v[j]), t[j]), carry);
                t[j] = s.lo;
                carry = s.hi;
            }
            Wide top = add_wide({0, t[W]}, carry);
            t[W] = top.lo;
            t[W + 1] = top.hi;

            word m = t[0] * inverse_;
            carry = add_wide(mul_wide(m, n_.v[0]), t[0]).hi;
            for (int j = 1; j < W; j++) {
                Wide s = add_wide(add_wide(mul_wide(m, n_.v[j]), t[j]), carry);
                t[j - 1] = s.lo;
                carry = s.hi;
            }
            top = add_wide({0, t[W]}, carry);
            t[W - 1] = top.lo;
            t[W] = t[W + 1] + top.hi;
        }
        Number r;
        std::copy(t, t + W, r.v);
        if (t[W] || !(r < n_)) r.subtract(n_);
        return r;
    }

private:
    Number n_, one_, square_;
    word inverse_;               // -1/n modulo 2**64
};

// The Miller-Rabin test. The bases are enough for n < 3.3 * 10**24, and the
// first 12 for n < 3.1 * 10**23 (Sorenson and Webster, 2015).
template <int W>
bool is_prime(const Words<W>& n) {
    Modulus<W> mod(n);
    Words<W> one = mod.one(), minus_one = mod.negative(one), odd = n;
    odd.v[0]--;
    int twos = 0;
    for (; !(odd.v[0] & 1); twos++) odd.halve();
    int bits = 64 * W;
    while (!(odd.v[(bits - 1) / 64] >> (bits - 1) % 64)) bits--;   // the top bit is set

    static const word bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41};
    for (int i = 0; i < (W == 1 ? 12 : 13); i++) {
        Words<W> base = mod.make(bases[i]), x = base;
        for (int bit = bits - 1; bit--;) {
            x = mod.multiply(x, x);
            if (odd.v[bit / 64] >> bit % 64 & 1) x = mod.multiply(x, base);
        }
        bool passed = x == one || x == minus_one;
        for (int j = 1; j < twos && !passed; j++) {
            x = mod.multiply(x, x);
            passed = x == minus_one;
        }
        if (!passed) return false;
    }
    return true;
}

// Pollard's rho method in R. Brent's version (1980): follow x -> x**2 + c until
// two values agree modulo an unknown factor.
template <int W>
class Walk {
public:
    Walk(const Modulus<W>& mod, const Words<W>& n, word c) : mod_(mod), n_(n), c_(c) { restart(); }

    // Goes on for a while. Returns a factor if one turns up.
    std::optional<Words<W>> advance(int batches, word step) {
        constexpr int BATCH = 256;
        while (batches--) {
            Words<W> start = y_, product = mod_.one();
            bool compared = false;
            for (int i = 0; i < BATCH; i++) {
                if (count_ == 2 * power_) {
                    if (compared) break;   // so that going back only involves one x_
                    x_ = y_;
                    power_ *= 2;
                    count_ = 0;
                }
                y_ = next(y_);
                if (count_++ >= power_) {
                    product = mod_.multiply(product, mod_.difference(x_, y_));
                    compared = true;
                }
            }
            if (!compared) continue;
            Words<W> found = gcd(product, n_);
            if (found == one_word()) continue;
            if (found == n_) {             // more than one at once: go back over them
                do {
                    start = next(start);
                    found = gcd(mod_.difference(x_, start), n_);
                } while (found == one_word());
            }
            if (!(found == n_)) return found;
            c_ += step;
            restart();
        }
        return std::nullopt;
    }

private:
    static Words<W> one_word() {
        Words<W> r;
        r.v[0] = 1;
        return r;
    }
    Words<W> next(const Words<W>& y) const { return mod_.add(mod_.multiply(y, y), add_); }
    void restart() {
        x_ = y_ = mod_.make(2);
        add_ = mod_.make(c_);
        power_ = 1;
        count_ = 0;
    }

    const Modulus<W>& mod_;
    Words<W> n_, x_, y_, add_;
    word c_, power_ = 1, count_ = 0;
};

template <int W>
BigInt find_factor_of(const BigInt& number) {
    Words<W> n = to_words<W>(number);
    Modulus<W> mod(n);
    std::size_t cores = std::max(1u, std::thread::hardware_concurrency());
    std::vector<Walk<W>> walks;
    for (std::size_t i = 0; i < cores; i++) walks.emplace_back(mod, n, i + 1);
    std::vector<std::optional<Words<W>>> found(cores);
    for (int batches = 64;; batches = std::min(batches * 2, 8192)) {
        // Several walks at once are only worth it when the factors are large.
        std::size_t active = batches < 1024 ? 1 : cores;
        in_parallel(active, active == 1 ? 0 : 1e12, [&](std::size_t i) {
            found[i] = walks[i].advance(batches, cores);
        });
        for (auto& factor : found)
            if (factor) return to_bigint(*factor);
    }
}

}  // namespace

bool is_prime(const BigInt& n) {
    static const std::vector<word> small = primes_up_to(200);
    if (n.is_negative() || n.is_zero()) return false;
    Words<2> x = to_words<2>(n);
    for (word p : small) {
        word rest;
        Divisor by(p);
        by.divide({0, x.v[1]}, rest);
        by.divide({rest, x.v[0]}, rest);
        if (!rest) return !x.v[1] && x.v[0] == p;
    }
    if (!x.v[1] && x.v[0] < 200 * 200) return x.v[0] > 1;
    if (x.v[1]) return is_prime(x);
    Words<1> low;
    low.v[0] = x.v[0];
    return is_prime(low);
}

BigInt find_factor(const BigInt& n) {
    std::size_t bits = 0;
    for (Words<4> x = to_words<4>(n); !x.is_zero(); x.halve()) bits++;
    return bits <= 64    ? find_factor_of<1>(n)
           : bits <= 128 ? find_factor_of<2>(n)
           : bits <= 192 ? find_factor_of<3>(n)
                         : find_factor_of<4>(n);
}

// The sieve of Eratosthenes on odd numbers, one stretch at a time.
std::vector<word> primes_up_to(word limit) {
    if (limit < 2) return {};
    if (limit > 1000000000000) throw std::bad_alloc();
    word root = square_root(limit);
    std::vector<word> base;                    // the odd primes up to root
    std::vector<char> crossed(root + 1);
    for (word p = 3; p <= root; p += 2) {
        if (crossed[p]) continue;
        base.push_back(p);
        for (word i = p * p; i <= root; i += 2 * p) crossed[i] = 1;
    }

    word stretch = std::max<word>(1 << 15, root);   // how many odd numbers at a time
    word count = (limit + 1) / 2;              // the odd numbers 2i + 1 up to limit
    std::size_t jobs = (std::size_t)((count + stretch - 1) / stretch);
    std::vector<std::vector<word>> parts(jobs);
    in_parallel(jobs, (double)limit, [&](std::size_t job) {
        word first = job * stretch, size = std::min(stretch, count - first);
        std::vector<char> out(size);
        for (word p : base) {
            word i = (p * p - 1) / 2;
            if (i >= first + size) break;
            if (i < first) i += (first - i + p - 1) / p * p;
            for (i -= first; i < size; i += p) out[i] = 1;
        }
        if (job == 0) out[0] = 1;              // 1 isn't prime
        auto total = std::count(out.begin(), out.end(), 0);
        parts[job].reserve((std::size_t)total);
        for (word i = 0; i < size; i++)
            if (!out[i]) parts[job].push_back(2 * (first + i) + 1);
    });
    std::vector<word> all{2};
    std::size_t total = 1;
    for (auto& part : parts) total += part.size();
    all.reserve(total);
    for (auto& part : parts) all.insert(all.end(), part.begin(), part.end());
    return all;
}

namespace {

// Legendre's formula, organized the way Min_25 does it. Let S(v) be how many of
// the odd numbers 3 ... v no prime so far divides, other than itself. small holds
// S(v) for v up to the square root of n, and large holds S(n / rough) for each
// number (rough) that has no prime factor so far. Primes past the fourth root
// only take away products of two primes, which the last part counts.
template <class Divide>
word count_with(word n, Divide divide) {
    using integer = std::int64_t;
    integer v = (integer)square_root(n), size = (v + 1) / 2;
    auto place = [](integer i) { return (std::size_t)((i - 1) / 2); };
    std::vector<std::int32_t> small((std::size_t)size), rough((std::size_t)size);
    std::vector<integer> large((std::size_t)size);
    std::vector<char> skip((std::size_t)v + 1);
    for (integer i = 0; i < size; i++) {
        small[(std::size_t)i] = (std::int32_t)i;
        rough[(std::size_t)i] = (std::int32_t)(2 * i + 1);
        large[(std::size_t)i] = ((integer)n / (2 * i + 1) - 1) / 2;
    }
    integer found = 0;                         // odd primes so far
    for (integer p = 3; p * p <= v; p += 2) {
        if (skip[(std::size_t)p]) continue;
        check_interrupt();
        for (integer i = p; i <= v; i += 2 * p) skip[(std::size_t)i] = 1;
        integer kept = 0;
        word m = n / (word)p;
        for (integer k = 0; k < size; k++) {
            integer i = rough[(std::size_t)k];
            if (skip[(std::size_t)i]) continue;
            integer d = i * p;
            integer less = d <= v ? large[(std::size_t)(small[place(d)] - found)]
                                  : small[place((integer)divide(m, (word)i))];
            large[(std::size_t)kept] = large[(std::size_t)k] - less + found;
            rough[(std::size_t)kept++] = (std::int32_t)i;
        }
        size = kept;
        integer i = (v - 1) / 2;
        for (integer j = (v / p - 1) | 1; j >= p; j -= 2) {
            std::int32_t c = small[place(j)] - (std::int32_t)found;
            for (integer end = (j * p) / 2; i >= end; i--) small[(std::size_t)i] -= c;
        }
        found++;
    }

    integer total = large[0] + (size + 2 * (found - 1)) * (size - 1) / 2;
    for (integer k = 1; k < size; k++) total -= large[(std::size_t)k];
    constexpr integer GROUP = 64;
    std::vector<integer> parts((std::size_t)(size / GROUP + 1));
    in_parallel(parts.size(), 2.0 * std::pow((double)n, 2.0 / 3), [&](std::size_t part) {
        integer first = std::max<integer>(1, (integer)part * GROUP), sum = 0;
        for (integer l = first; l < std::min(size, ((integer)part + 1) * GROUP); l++) {
            word q = (word)rough[(std::size_t)l], m = n / q;
            integer end = small[place((integer)(m / q))] - found;
            if (end < l + 1) break;
            for (integer k = l + 1; k <= end; k++)
                sum += small[place((integer)divide(m, (word)rough[(std::size_t)k]))];
            sum -= (end - l) * (l + found - 1);
        }
        parts[part] = sum;
    });
    for (integer part : parts) total += part;
    return (word)total + 1;                    // and the prime 2
}

}  // namespace

word count_primes(word n) {
    if (n < 100) return primes_up_to(n).size();
    if (n < (word(1) << 50))                   // floats divide faster, and exactly enough
        return count_with(n, [](word a, word b) { return (word)((double)a / (double)b); });
    return count_with(n, [](word a, word b) { return a / b; });
}

}  // namespace ash
