#include "polynomial.hpp"

#include <algorithm>
#include <functional>
#include <numeric>

#include "parallel.hpp"

namespace ash {
namespace {

using word = Polynomial::word;

int compare(const word* a, const word* b, std::size_t width) {
    for (std::size_t i = 0; i < width; i++)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

// The powers of a product.
void join(const word* a, const word* b, std::size_t width, word* out) {
    word seen = 0;
    for (std::size_t i = 0; i < width; i++) {
        out[i] = a[i] + b[i];
        seen |= out[i];
    }
    if (seen & Polynomial::TOP_BITS)
        throw std::length_error("a power in this formula is too large (above 32767)");
}

// The powers of a quotient. False if one would be negative.
bool part(const word* a, const word* b, std::size_t width, word* out) {
    word seen = Polynomial::TOP_BITS;
    for (std::size_t i = 0; i < width; i++) {
        word t = (a[i] | Polynomial::TOP_BITS) - b[i];
        seen &= t;
        out[i] = t & ~Polynomial::TOP_BITS;
    }
    return seen == Polynomial::TOP_BITS;
}

void need_alike(const Polynomial& a, const Polynomial& b) {
    if (a.variables() != b.variables())
        throw std::invalid_argument("polynomials in different variables");
}

Polynomial negative(const Polynomial& a) {
    Polynomial r(a.variables());
    for (std::size_t i = 0; i < a.size(); i++) r.append(a.powers(i), -a.coefficient(i));
    return r;
}

Polynomial one_like(const Polynomial& a) { return Polynomial::constant(a.variables(), 1); }

}  // namespace

// ---------------------------------------------------------------------------
// The class, and collecting terms
// ---------------------------------------------------------------------------

Polynomial Polynomial::constant(std::size_t variables, const BigInt& value) {
    Polynomial r(variables);
    if (!value.is_zero()) {
        r.powers_.assign(r.width_, 0);
        r.coefficients_.push_back(value);
    }
    return r;
}

bool Polynomial::is_constant() const {
    return is_zero() || (size() == 1 && std::all_of(powers_.begin(), powers_.end(),
                                                    [](word w) { return w == 0; }));
}

bool Polynomial::is_one() const {
    return size() == 1 && is_constant() && BigInt::compare(coefficients_[0], 1) == 0;
}

unsigned Polynomial::degree(std::size_t v) const {
    unsigned most = 0;
    for (std::size_t i = 0; i < size(); i++) most = std::max(most, power(i, v));
    return most;
}

void Polynomial::append(const word* powers, BigInt&& coefficient) {
    if (coefficient.is_zero()) return;
    powers_.insert(powers_.end(), powers, powers + width_);
    coefficients_.push_back(std::move(coefficient));
}

bool operator==(const Polynomial& a, const Polynomial& b) {
    if (a.size() != b.size() || a.powers_ != b.powers_) return false;
    for (std::size_t i = 0; i < a.size(); i++)
        if (BigInt::compare(a.coefficients_[i], b.coefficients_[i])) return false;
    return true;
}

Collector::Collector(std::size_t variables) : terms_(variables), table_(16) {}

// Where these powers are in the table, or should go.
std::size_t Collector::place(const word* powers) const {
    std::uint64_t h = 0;
    for (std::size_t i = 0; i < terms_.width_; i++) {
        h = (h ^ powers[i]) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 32;
    }
    std::size_t mask = table_.size() - 1, at = (std::size_t)h & mask;
    while (table_[at] && compare(terms_.powers(table_[at] - 1), powers, terms_.width_))
        at = (at + 1) & mask;
    return at;
}

void Collector::grow() {
    table_.assign(4 * table_.size(), 0);
    for (std::size_t i = 0; i < terms_.size(); i++)
        table_[place(terms_.powers(i))] = (std::uint32_t)i + 1;
}

void Collector::add(const word* powers, BigInt&& coefficient) {
    std::size_t at = place(powers);
    if (table_[at]) {
        BigInt& total = terms_.coefficients_[table_[at] - 1];
        total = total + coefficient;
        return;
    }
    terms_.powers_.insert(terms_.powers_.end(), powers, powers + terms_.width_);
    terms_.coefficients_.push_back(std::move(coefficient));
    table_[at] = (std::uint32_t)terms_.size();
    if (2 * terms_.size() > table_.size()) grow();
}

Polynomial Collector::finish() {
    std::vector<std::uint32_t> order(terms_.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return compare(terms_.powers(a), terms_.powers(b), terms_.width_) > 0;
    });
    Polynomial r(terms_.variables_);
    for (std::uint32_t i : order) r.append(terms_.powers(i), std::move(terms_.coefficients_[i]));
    return r;
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

Polynomial add(const Polynomial& a, const Polynomial& b, bool minus) {
    need_alike(a, b);
    Polynomial r(a.variables());
    std::size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        int order = i == a.size() ? -1 : j == b.size() ? 1 : compare(a.powers(i), b.powers(j), a.width());
        if (order > 0) {
            r.append(a.powers(i), BigInt(a.coefficient(i)));
            i++;
        } else if (order < 0) {
            r.append(b.powers(j), minus ? -b.coefficient(j) : BigInt(b.coefficient(j)));
            j++;
        } else {
            r.append(a.powers(i), minus ? a.coefficient(i) - b.coefficient(j)
                                        : a.coefficient(i) + b.coefficient(j));
            i++, j++;
        }
    }
    return r;
}

Polynomial multiply(const Polynomial& a, const Polynomial& b) {
    need_alike(a, b);
    if (a.size() > b.size()) return multiply(b, a);
    std::vector<word> powers(a.width());
    if (a.size() <= 1) {
        Polynomial r(a.variables());
        for (std::size_t j = 0; a.size() && j < b.size(); j++) {
            join(a.powers(0), b.powers(j), a.width(), powers.data());
            r.append(powers.data(), a.coefficient(0) * b.coefficient(j));
        }
        return r;
    }
    Collector sum(a.variables());
    for (std::size_t i = 0; i < a.size(); i++) {
        check_interrupt();
        for (std::size_t j = 0; j < b.size(); j++) {
            join(a.powers(i), b.powers(j), a.width(), powers.data());
            sum.add(powers.data(), a.coefficient(i) * b.coefficient(j));
        }
    }
    return sum.finish();
}

Polynomial power(const Polynomial& a, unsigned long long n) {
    Polynomial r = one_like(a);
    for (; n; n--) r = multiply(r, a);
    return r;
}

Polynomial times(const Polynomial& a, const BigInt& n, const BigInt& d) {
    Polynomial r(a.variables());
    bool whole = BigInt::compare(d, 1) == 0;
    for (std::size_t i = 0; i < a.size(); i++)
        r.append(a.powers(i), (whole ? a.coefficient(i) : BigInt::divmod(a.coefficient(i), d).first) * n);
    return r;
}

Polynomial shifted(const Polynomial& a, const std::vector<unsigned>& by) {
    if (by.size() != a.variables()) throw std::invalid_argument("needs a power for each variable");
    std::vector<word> add(a.width()), powers(a.width());
    for (std::size_t v = 0; v < by.size(); v++) {
        if (by[v] > 32767) throw std::length_error("a power in this formula is too large (above 32767)");
        add[v / 4] |= (word)by[v] << Polynomial::shift(v);
    }
    Polynomial r(a.variables());
    for (std::size_t i = 0; i < a.size(); i++) {
        join(a.powers(i), add.data(), a.width(), powers.data());
        r.append(powers.data(), BigInt(a.coefficient(i)));
    }
    return r;
}

Polynomial slope(const Polynomial& a, std::size_t v) {
    Polynomial r(a.variables());
    std::vector<word> powers(a.width());
    for (std::size_t i = 0; i < a.size(); i++)
        if (unsigned k = a.power(i, v)) {
            std::copy(a.powers(i), a.powers(i) + a.width(), powers.begin());
            powers[v / 4] -= (word)1 << Polynomial::shift(v);
            r.append(powers.data(), a.coefficient(i) * BigInt(k));
        }
    return r;
}

Polynomial positive(const Polynomial& a) {
    return !a.is_zero() && a.coefficient(0).is_negative() ? negative(a) : a;
}

// The highest term left of a - quotient * b, again and again, from a heap with the next
// product for each term of the quotient (S. C. Johnson, 1974).
std::optional<Polynomial> divide(const Polynomial& a, const Polynomial& b) {
    need_alike(a, b);
    if (b.is_zero()) throw DivideByZero();
    std::size_t width = a.width();
    Polynomial q(a.variables());
    std::vector<word> here(width), next, powers(width);
    if (b.size() > 1 && !a.is_zero())
        for (std::size_t v = 0; v < a.variables(); v++)
            if (a.degree(v) < b.degree(v)) return std::nullopt;
    std::vector<std::size_t> heap, at;     // terms of q; the term of b that comes next for each
    auto lower = [&](std::size_t x, std::size_t y) {
        return compare(&next[x * width], &next[y * width], width) < 0;
    };
    auto push = [&](std::size_t i) {
        if (at[i] == b.size()) return;
        join(q.powers(i), b.powers(at[i]), width, &next[i * width]);
        heap.push_back(i);
        std::push_heap(heap.begin(), heap.end(), lower);
    };
    std::size_t k = 0, steps = 0;
    while (k < a.size() || !heap.empty()) {
        if (++steps % 4096 == 0) check_interrupt();
        const word* top = heap.empty() ? nullptr : &next[heap[0] * width];
        if (k < a.size() && (!top || compare(a.powers(k), top, width) > 0)) top = a.powers(k);
        std::copy(top, top + width, here.begin());
        BigInt c;
        if (k < a.size() && !compare(a.powers(k), here.data(), width)) c = a.coefficient(k++);
        while (!heap.empty() && !compare(&next[heap[0] * width], here.data(), width)) {
            std::pop_heap(heap.begin(), heap.end(), lower);
            std::size_t i = heap.back();
            heap.pop_back();
            c = c - q.coefficient(i) * b.coefficient(at[i]++);
            push(i);
        }
        if (c.is_zero()) continue;
        if (!part(here.data(), b.powers(0), width, powers.data())) return std::nullopt;
        auto [quotient, rest] = BigInt::divmod(c, b.coefficient(0));
        if (!rest.is_zero()) return std::nullopt;
        q.append(powers.data(), std::move(quotient));
        at.push_back(1);
        next.resize(next.size() + width);
        push(q.size() - 1);
    }
    return q;
}

BigInt gcd(BigInt a, BigInt b) {
    while (b.size() > 1) {
        BigInt r = BigInt::divmod(a, b).second;
        a = std::move(b);
        b = std::move(r);
    }
    if (b.is_zero()) return a.abs();
    limb y = b[0], x = 0;
    if (a.size() <= 1) {
        x = a.is_zero() ? 0 : a[0];
    } else {
        BigInt r = BigInt::divmod(a, b).second;
        x = r.is_zero() ? 0 : r[0];
    }
    while (x) {
        limb r = y % x;
        y = x;
        x = r;
    }
    return BigInt::from_limb(y);
}

BigInt content(const Polynomial& a) {
    BigInt g;
    for (std::size_t i = 0; i < a.size(); i++) {
        g = gcd(a.coefficient(i), std::move(g));
        if (BigInt::compare(g, 1) == 0) break;
    }
    return g;
}

Stripped strip(const Polynomial& a) {
    if (a.is_zero()) throw std::invalid_argument("strip needs a polynomial that isn't 0");
    Stripped r{content(a), {}, a};
    std::vector<word> low(a.width()), powers(a.width());
    bool any = false;
    for (std::size_t v = 0; v < a.variables(); v++) {
        unsigned least = a.power(0, v);
        for (std::size_t i = 1; least && i < a.size(); i++) least = std::min(least, a.power(i, v));
        r.powers.push_back(least);
        low[v / 4] |= (word)least << Polynomial::shift(v);
        any = any || least;
    }
    bool one = BigInt::compare(r.content, 1) == 0;
    if (any || !one) {
        r.rest = Polynomial(a.variables());
        for (std::size_t i = 0; i < a.size(); i++) {
            part(a.powers(i), low.data(), a.width(), powers.data());
            r.rest.append(powers.data(), one ? BigInt(a.coefficient(i))
                                             : BigInt::divmod(a.coefficient(i), r.content).first);
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// The gcd, worked out modulo primes just below 2**61
// ---------------------------------------------------------------------------

namespace {

// Arithmetic modulo an odd p < 2**62, on numbers kept as x * 2**64 (P. Montgomery, 1985).
class Prime {
public:
    explicit Prime(limb p) : p_(p) {
        limb inverse = p;
        for (int i = 0; i < 5; i++) inverse *= 2 - p * inverse;
        negative_inverse_ = 0 - inverse;
        limb r = 1;
        for (int i = 0; i < 128; i++) {
            r = add(r, r);
            if (i == 63) one_ = r;
        }
        square_ = r;
    }
    limb value() const { return p_; }
    limb one() const { return one_; }
    limb add(limb a, limb b) const {
        limb s = a + b;
        return s >= p_ ? s - p_ : s;
    }
    limb subtract(limb a, limb b) const { return a >= b ? a - b : a + p_ - b; }
    limb multiply(limb a, limb b) const {
        Wide t = mul_wide(a, b);
        Wide u = mul_wide(t.lo * negative_inverse_, p_);
        limb r = t.hi + u.hi + (t.lo != 0);       // the low words add up to 0 or 2**64
        return r >= p_ ? r - p_ : r;
    }
    limb make(limb x) const { return multiply(x % p_, square_); }
    limb make(const BigInt& x) const {
        limb r = 0, base = make(BASE);
        for (std::size_t i = x.size(); i--;) r = add(multiply(r, base), make(x[i]));
        return x.is_negative() ? subtract(0, r) : r;
    }
    limb plain(limb x) const { return multiply(x, 1); }
    limb power(limb x, limb n) const {
        limb r = one_;
        for (; n; n >>= 1, x = multiply(x, x))
            if (n & 1) r = multiply(r, x);
        return r;
    }
    limb inverse(limb x) const { return power(x, p_ - 2); }

private:
    limb p_, negative_inverse_, one_, square_;
};

using List = std::vector<limb>;   // in one variable: coefficients, lowest power first

void trim(List& x) {
    while (!x.empty() && !x.back()) x.pop_back();
}

// Leaves the remainder in x and returns the quotient.
List divide(List& x, const List& y, const Prime& p) {
    if (x.size() < y.size()) return {};
    std::size_t n = y.size();
    List q(x.size() - n + 1);
    limb inverse = y.back() == p.one() ? p.one() : p.inverse(y.back());
    for (std::size_t shift = q.size(); shift--;) {
        limb c = q[shift] = p.multiply(x[shift + n - 1], inverse);
        if (c)
            for (std::size_t i = 0; i < n; i++)
                x[shift + i] = p.subtract(x[shift + i], p.multiply(c, y[i]));
    }
    trim(x);
    return q;
}

List gcd(List x, List y, const Prime& p) {   // its highest coefficient is 1
    while (!y.empty()) {
        divide(x, y, p);
        std::swap(x, y);
    }
    if (!x.empty() && x.back() != p.one()) {
        limb inverse = p.inverse(x.back());
        for (limb& c : x) c = p.multiply(c, inverse);
    }
    return x;
}

limb value(const List& x, limb t, const Prime& p) {
    limb r = 0;
    for (std::size_t i = x.size(); i--;) r = p.add(p.multiply(r, t), x[i]);
    return r;
}

// A polynomial modulo a prime, in the same order.
struct Image {
    std::vector<word> powers;
    List coefficients;
};

// The same, with a list for the powers of one variable, the last that is used.
struct Rows {
    std::vector<word> powers;     // of the other variables
    std::vector<List> lists;
};

Rows rows_of(const Image& a, std::size_t v, std::size_t width) {
    Rows r;
    int shift = Polynomial::shift(v);
    std::vector<word> rest(width);
    for (std::size_t i = 0; i < a.coefficients.size(); i++) {
        const word* m = &a.powers[i * width];
        std::copy(m, m + width, rest.begin());
        std::size_t k = (rest[v / 4] >> shift) & 0xffff;
        rest[v / 4] -= (word)k << shift;
        if (r.lists.empty() || compare(&r.powers[r.powers.size() - width], rest.data(), width)) {
            r.powers.insert(r.powers.end(), rest.begin(), rest.end());
            r.lists.emplace_back(k + 1);
        }
        r.lists.back()[k] = a.coefficients[i];
    }
    return r;
}

List content_of(const Rows& rows, const Prime& p) {
    List r;
    for (const List& x : rows.lists) {
        r = gcd(x, std::move(r), p);
        if (r.size() == 1) break;
    }
    return r;
}

void divide_all(Rows& rows, const List& by, const Prime& p) {
    if (by.size() > 1)
        for (List& x : rows.lists) x = divide(x, by, p);
}

bool only_constant(const std::vector<word>& powers) {
    return std::all_of(powers.begin(), powers.end(), [](word w) { return w == 0; });
}

// The gcd modulo a prime, with 1 as its first coefficient (W. S. Brown, 1971): put
// numbers in place of the last variable until its polynomial can be worked out from the
// answers. It can go wrong, though rarely, so the caller has to check.
Image gcd(const Image& a, const Image& b, const std::size_t* variables, std::size_t count,
          std::size_t width, const Prime& p) {
    std::size_t v = variables[count - 1];
    Rows x = rows_of(a, v, width), y = rows_of(b, v, width);
    List first = content_of(x, p), second = content_of(y, p), shared = gcd(first, second, p);
    Rows found{std::vector<word>(width), {List{p.one()}}};
    if (count > 1) {
        divide_all(x, first, p);
        divide_all(y, second, p);
        const List &top = x.lists[0], &other = y.lists[0];
        List lead = gcd(top, other, p), passed{p.one()};
        found = Rows();
        std::size_t most = 0;
        for (const Rows* rows : {&x, &y})
            for (const List& list : rows->lists) most = std::max(most, list.size());
        most += lead.size();
        for (std::size_t point = 3; point < 4 * most + 50; point++) {
            check_interrupt();
            limb t = p.make((limb)point);
            if (!value(top, t, p) || !value(other, t, p)) continue;
            Image here[2];
            const Rows* from[2] = {&x, &y};
            for (int k = 0; k < 2; k++)
                for (std::size_t i = 0; i < from[k]->lists.size(); i++)
                    if (limb c = value(from[k]->lists[i], t, p)) {
                        const word* m = &from[k]->powers[i * width];
                        here[k].powers.insert(here[k].powers.end(), m, m + width);
                        here[k].coefficients.push_back(c);
                    }
            Image g = gcd(here[0], here[1], variables, count - 1, width, p);
            if (g.coefficients.size() == 1 && only_constant(g.powers)) {
                found = Rows{std::vector<word>(width), {List{p.one()}}};
                break;
            }
            if (!found.lists.empty()) {
                int order = compare(g.powers.data(), found.powers.data(), width);
                if (order > 0) continue;              // this point is an unlucky one
                if (order < 0) found = Rows();        // all the ones before were
            }
            if (found.lists.empty()) passed = List{p.one()};
            limb scale = value(lead, t, p), inverse = p.inverse(value(passed, t, p));
            // found and g are both in order: go through them side by side
            Rows merged;
            bool changed = false;
            std::size_t i = 0, j = 0;
            while (i < found.lists.size() || j < g.coefficients.size()) {
                int order = i == found.lists.size()       ? -1
                            : j == g.coefficients.size() ? 1
                                : compare(&found.powers[i * width], &g.powers[j * width], width);
                const word* m = order >= 0 ? &found.powers[i * width] : &g.powers[j * width];
                merged.powers.insert(merged.powers.end(), m, m + width);
                List old = order >= 0 ? std::move(found.lists[i++]) : List();
                limb c = order <= 0 ? p.multiply(g.coefficients[j++], scale) : 0;
                limb step = p.multiply(p.subtract(c, value(old, t, p)), inverse);
                if (step) {
                    changed = true;
                    old.resize(std::max(old.size(), passed.size()));
                    for (std::size_t k = 0; k < passed.size(); k++)
                        old[k] = p.add(old[k], p.multiply(step, passed[k]));
                }
                merged.lists.push_back(std::move(old));
            }
            found = std::move(merged);
            if (!changed) break;
            passed.push_back(0);                      // times (variable - t)
            for (std::size_t k = passed.size(); k--;)
                passed[k] = p.subtract(k ? passed[k - 1] : 0, p.multiply(t, passed[k]));
        }
        Rows kept;
        for (std::size_t i = 0; i < found.lists.size(); i++) {
            trim(found.lists[i]);
            if (found.lists[i].empty()) continue;
            const word* m = &found.powers[i * width];
            kept.powers.insert(kept.powers.end(), m, m + width);
            kept.lists.push_back(std::move(found.lists[i]));
        }
        divide_all(kept, content_of(kept, p), p);
        found = std::move(kept);
    }
    Image r;
    int shift = Polynomial::shift(v);
    for (std::size_t i = 0; i < found.lists.size(); i++) {
        const List& list = found.lists[i];
        List product(list.size() + shared.size() - 1);
        for (std::size_t j = 0; j < list.size(); j++)
            for (std::size_t k = 0; k < shared.size(); k++)
                product[j + k] = p.add(product[j + k], p.multiply(list[j], shared[k]));
        for (std::size_t k = product.size(); k--;)
            if (product[k]) {
                const word* m = &found.powers[i * width];
                r.powers.insert(r.powers.end(), m, m + width);
                r.powers[r.powers.size() - width + v / 4] += (word)k << shift;
                r.coefficients.push_back(product[k]);
            }
    }
    if (r.coefficients.empty()) return Image{std::vector<word>(width), {p.one()}};
    limb inverse = p.inverse(r.coefficients[0]);
    for (limb& c : r.coefficients) c = p.multiply(c, inverse);
    return r;
}

bool is_small_prime(limb n) {   // by Fermat's test with a few bases, which is enough here
    Prime p(n);
    for (limb base : {2, 3, 5, 7, 11, 13})
        if (p.power(p.make(base), n - 1) != p.one()) return false;
    return true;
}

// At least the degree in variable v of the gcd: that of the gcd modulo a prime, with
// numbers in place of the other variables.
std::size_t gcd_degree(const Polynomial& a, const Polynomial& b, std::size_t v) {
    static const Prime p((1ull << 61) - 1);
    for (limb attempt = 1; attempt < 4; attempt++) {
        List lists[2];
        const Polynomial* both[2] = {&a, &b};
        for (int k = 0; k < 2; k++) {
            const Polynomial& f = *both[k];
            lists[k].resize(f.degree(v) + 1);
            std::vector<List> table(f.variables());        // the powers of each number
            for (std::size_t i = 0; i < f.variables(); i++) {
                limb x = p.make(1000003 * attempt + 7919 * i * i + 104729 * i);
                table[i].push_back(p.one());
                if (i != v)
                    for (unsigned n = f.degree(i); n--;) table[i].push_back(p.multiply(table[i].back(), x));
            }
            for (std::size_t t = 0; t < f.size(); t++) {
                limb c = p.make(f.coefficient(t));
                for (std::size_t i = 0; i < f.variables(); i++)
                    if (unsigned n = f.power(t, i); n && i != v) c = p.multiply(c, table[i][n]);
                limb& total = lists[k][f.power(t, v)];
                total = p.add(total, c);
            }
        }
        if (lists[0].back() && lists[1].back()) return gcd(lists[0], lists[1], p).size() - 1;
    }
    return std::min(a.degree(v), b.degree(v));
}

// The coefficients of the powers of v, shortest first.
std::vector<Polynomial> split(const Polynomial& a, std::size_t v) {
    std::vector<Polynomial> parts(a.degree(v) + 1, Polynomial(a.variables()));
    std::vector<word> rest(a.width());
    for (std::size_t i = 0; i < a.size(); i++) {
        std::copy(a.powers(i), a.powers(i) + a.width(), rest.begin());
        unsigned k = a.power(i, v);
        rest[v / 4] -= (word)k << Polynomial::shift(v);
        parts[k].append(rest.data(), BigInt(a.coefficient(i)));
    }
    parts.erase(std::remove_if(parts.begin(), parts.end(),
                               [](const Polynomial& p) { return p.is_zero(); }), parts.end());
    std::stable_sort(parts.begin(), parts.end(),
                     [](const Polynomial& x, const Polynomial& y) { return x.size() < y.size(); });
    return parts;
}

// The gcd of two polynomials that strip() leaves as they are.
Polynomial primitive_gcd(const Polynomial& a, const Polynomial& b) {
    std::vector<std::size_t> used;
    for (std::size_t v = 0; v < a.variables(); v++) {
        bool in_a = a.degree(v), in_b = b.degree(v);
        if (!in_a && !in_b) continue;
        if (!in_a || !in_b || !gcd_degree(a, b, v)) {
            Polynomial r(a.variables());        // it divides every coefficient of v's powers
            for (const Polynomial* p : {&a, &b})
                for (const Polynomial& c : split(*p, v)) {
                    r = gcd(r, c);
                    if (r.is_constant()) return one_like(a);
                }
            return strip(r).rest;
        }
        used.push_back(v);
    }
    if (used.empty()) return one_like(a);
    const Polynomial &small = a.size() <= b.size() ? a : b, &large = a.size() <= b.size() ? b : a;
    if (divide(large, small)) return small;

    // Put the answers modulo several primes together until they give the true one.
    BigInt first = gcd(a.coefficient(0), b.coefficient(0)), modulus = 1;
    Polynomial found(a.variables());
    limb n = (1ull << 61) + 1;
    for (int tries = 0; tries < 500; tries++) {
        do n -= 2;
        while (!is_small_prime(n));
        Prime p(n);
        if (!p.make(a.coefficient(0)) || !p.make(b.coefficient(0))) continue;
        Image images[2];
        const Polynomial* both[2] = {&a, &b};
        for (int k = 0; k < 2; k++)
            for (std::size_t i = 0; i < both[k]->size(); i++)
                if (limb c = p.make(both[k]->coefficient(i))) {
                    const word* m = both[k]->powers(i);
                    images[k].powers.insert(images[k].powers.end(), m, m + a.width());
                    images[k].coefficients.push_back(c);
                }
        Image g = gcd(images[0], images[1], used.data(), used.size(), a.width(), p);
        if (!found.is_zero()) {
            int order = compare(g.powers.data(), found.powers(0), a.width());
            if (order > 0) continue;
            if (order < 0) found = Polynomial(a.variables());
        }
        if (found.is_zero()) modulus = 1;
        bool fresh = found.is_zero(), changed = false;
        limb scale = p.make(first), inverse = p.inverse(p.make(modulus));
        Polynomial merged(a.variables());
        std::size_t i = 0, j = 0;
        while (i < found.size() || j < g.coefficients.size()) {
            int order = i == found.size()              ? -1
                        : j == g.coefficients.size() ? 1
                            : compare(found.powers(i), &g.powers[j * a.width()], a.width());
            const word* m = order >= 0 ? found.powers(i) : &g.powers[j * a.width()];
            BigInt old = order >= 0 ? found.coefficient(i++) : BigInt();
            limb c = order <= 0 ? p.multiply(g.coefficients[j++], scale) : 0;
            limb step = p.plain(p.multiply(p.subtract(c, p.make(old)), inverse));
            if (step) {
                changed = true;
                old = old + modulus * (step > n / 2 ? BigInt(-(long long)(n - step))
                                                    : BigInt((long long)step));
            }
            merged.append(m, std::move(old));
        }
        found = std::move(merged);
        modulus = modulus * BigInt((long long)n);
        if (found.is_zero() || (changed && !fresh)) continue;
        Polynomial r = strip(found).rest;
        if (divide(a, r) && divide(b, r)) return r;
    }
    return one_like(a);   // not in lowest terms, but not wrong either
}

// a = first * second, with v only in the second and nothing shared by its coefficients.
std::pair<Polynomial, Polynomial> primitive(const Polynomial& a, std::size_t v) {
    Polynomial r(a.variables());
    for (const Polynomial& c : split(a, v)) {
        r = gcd(r, c);
        if (r.is_one()) return {r, a};
    }
    Polynomial rest = *divide(a, r);
    return {std::move(r), std::move(rest)};
}

}  // namespace

Polynomial gcd(const Polynomial& a, const Polynomial& b) {
    need_alike(a, b);
    if (a.is_zero()) return positive(b);
    if (b.is_zero()) return positive(a);
    if (a.is_one() || b.is_one()) return one_like(a);
    Stripped x = strip(a), y = strip(b);
    std::vector<unsigned> shared(a.variables());
    for (std::size_t v = 0; v < shared.size(); v++) shared[v] = std::min(x.powers[v], y.powers[v]);
    Polynomial r = primitive_gcd(x.rest, y.rest);
    return positive(times(shifted(r, shared), gcd(x.content, y.content), 1));
}

// a (with nothing left for strip) as (factor, power)s, where no factor has a repeated
// factor of its own.
std::vector<std::pair<Polynomial, long long>> repeats(const Polynomial& whole) {
    std::vector<std::pair<Polynomial, long long>> out;
    Polynomial a = whole;
    while (!a.is_constant()) {
        std::size_t v = 0;
        while (!a.degree(v)) v++;
        auto [rest, p] = primitive(a, v);
        if (p.degree(v) == 1) {
            out.emplace_back(std::move(p), 1);
        } else {                                      // Yun's algorithm
            Polynomial d = slope(p, v), g = gcd(p, d);
            Polynomial b = *divide(p, g), c = *divide(d, g);
            for (long long power = 1; !b.is_constant(); power++) {
                d = add(c, slope(b, v), true);
                g = d.is_zero() ? positive(b) : gcd(b, d);
                b = *divide(b, g);
                c = *divide(d, g);
                if (!g.is_constant()) out.emplace_back(std::move(g), power);
            }
        }
        a = std::move(rest);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Replacing powers by the rules
// ---------------------------------------------------------------------------

std::pair<Polynomial, Polynomial> reduce(const Polynomial& a, const std::vector<Rule>& rules) {
    Polynomial p = a, below = one_like(a);
    while (true) {
        const Rule* rule = nullptr;
        unsigned degree = 0;
        for (const Rule& r : rules)
            if ((degree = p.degree(r.variable)) >= r.degree) {
                rule = &r;
                break;
            }
        if (!rule) return {std::move(p), std::move(below)};
        if (!rule->top) throw UnknownRule{rule->variable};
        std::size_t v = rule->variable, most = degree / rule->degree;
        std::vector<Polynomial> parts(most + 1, Polynomial(a.variables()));
        std::vector<word> powers(a.width());
        for (std::size_t i = 0; i < p.size(); i++) {
            unsigned k = p.power(i, v), times = k / rule->degree;
            std::copy(p.powers(i), p.powers(i) + a.width(), powers.begin());
            powers[v / 4] -= (word)(times * rule->degree) << Polynomial::shift(v);
            parts[times].append(powers.data(), BigInt(p.coefficient(i)));
        }
        // Horner's rule: (parts[most] * top + parts[most-1] * bottom) * top + ...
        Polynomial total = parts[most], bottoms = one_like(a);
        for (std::size_t j = most; j--;) {
            bottoms = multiply(bottoms, *rule->bottom);
            total = add(multiply(total, *rule->top), multiply(parts[j], bottoms));
        }
        p = std::move(total);
        below = multiply(below, bottoms);
    }
}

std::pair<Polynomial, Polynomial> lowest_terms(Polynomial top, Polynomial bottom,
                                               const std::vector<Rule>& rules, std::size_t most) {
    need_alike(top, bottom);
    std::vector<bool> stuck(rules.size());
    for (bool again = true; again;) {
        again = false;
        auto [p, a] = reduce(top, rules);
        auto [q, b] = reduce(bottom, rules);
        top = b.is_one() ? std::move(p) : multiply(p, b);
        bottom = a.is_one() ? std::move(q) : multiply(q, a);
        if (bottom.is_zero()) throw DivideByZero();
        if (top.is_zero()) return {top, one_like(top)};
        for (std::size_t k = rules.size(); k-- && !again;) {
            std::size_t v = rules[k].variable;
            unsigned degree = bottom.degree(v);
            if (stuck[k] || !degree) continue;
            bool same = true;
            for (std::size_t i = 0; i < bottom.size(); i++) same = same && bottom.power(i, v) == degree;
            Polynomial other(bottom.variables());
            if (same) {
                std::vector<unsigned> powers(bottom.variables());
                powers[v] = rules[k].degree - degree;
                other = shifted(one_like(bottom), powers);
            } else if (rules[k].degree == 2 && bottom.size() <= most) {
                for (std::size_t i = 0; i < bottom.size(); i++)
                    other.append(bottom.powers(i), bottom.power(i, v) ? -bottom.coefficient(i)
                                                                      : BigInt(bottom.coefficient(i)));
                if (reduce(multiply(bottom, other), rules).first.is_zero()) other = Polynomial();
            }
            if (other.is_zero()) {
                stuck[k] = true;
                continue;
            }
            top = multiply(top, other);
            bottom = multiply(bottom, other);
            again = true;
        }
    }
    Polynomial g = gcd(top, bottom);
    if (!g.is_one()) {
        top = *divide(top, g);
        bottom = *divide(bottom, g);
    }
    if (bottom.coefficient(0).is_negative()) {
        top = negative(top);
        bottom = negative(bottom);
    }
    return {std::move(top), std::move(bottom)};
}

}  // namespace ash
