// B. Buchberger's method, with the rules of R. Gebauer and H. M. Moeller for the pairs
// that aren't needed.

#include "groebner.hpp"

#include <algorithm>
#include <optional>

#include "parallel.hpp"
#include "polynomial.hpp"
#include "prime.hpp"

namespace ash {
namespace {

// A term is a row of numbers: first some that compare as the terms do, then the powers.
// Both add up when terms are multiplied.
using number = std::uint32_t;

class Shape {
public:
    Shape(std::size_t variables, Order order, std::size_t block)
        : variables_(variables), block_(block), order_(order) {
        rank_ = order == Order::lex ? 0 : order == Order::grlex ? 1 : variables;
    }
    std::size_t width() const { return rank_ + variables_; }

    void make(const Powers& m, std::vector<number>& row) const {
        row.assign(width(), 0);
        number total = 0;
        for (std::size_t i = 0; i < variables_; i++) {
            row[rank_ + i] = m[i];
            if (i == block_) total = 0;
            total += m[i];
            // in each block the sums of the first 1, 2, ... powers, the longest sum first
            if (order_ == Order::grevlex)
                row[i < block_ ? block_ - 1 - i : block_ + variables_ - 1 - i] = total;
        }
        if (order_ == Order::grlex) row[0] = total;
    }
    Powers powers(const number* row) const { return {row + rank_, row + width()}; }

    int compare(const number* a, const number* b) const {
        // with grevlex the first numbers decide, otherwise the powers come after them
        for (std::size_t i = 0; i < width(); i++)
            if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
        return 0;
    }
    bool divides(const number* a, const number* b) const {
        for (std::size_t i = rank_; i < width(); i++)
            if (a[i] > b[i]) return false;
        return true;
    }
    bool apart(const number* a, const number* b) const {
        for (std::size_t i = rank_; i < width(); i++)
            if (a[i] && b[i]) return false;
        return true;
    }
    std::vector<number> join(const number* a, const number* b) const {
        Powers m(variables_);
        for (std::size_t i = 0; i < variables_; i++) m[i] = std::max(a[rank_ + i], b[rank_ + i]);
        std::vector<number> row;
        make(m, row);
        return row;
    }

private:
    std::size_t variables_, block_, rank_;
    Order order_;
};

template <class C>
struct Poly {
    std::vector<number> rows;     // highest term first
    std::vector<C> coefficients;
    std::size_t size() const { return coefficients.size(); }
};

// The coefficients: how to combine two polynomials so that their leading terms cancel.
template <class Field>
struct Modular {
    using C = limb;
    Field f;

    C make(const BigInt& x) const {
        BigInt r = BigInt::divmod(x, BigInt::from_limb(f.value())).second;
        limb low = r.is_zero() ? 0 : r[0];
        return f.make(low);
    }
    BigInt plain(C x) const { return BigInt::from_limb(f.plain(x)); }
    static bool is_zero(C x) { return !x; }

    // x * first = y * second, for the leading coefficients x and y
    void balance(C x, C y, C& first, C& second) const {
        first = f.one();
        second = y == f.one() ? x : f.multiply(x, f.inverse(y));
    }
    bool is_one(C x) const { return x == f.one(); }
    void scale(C& x, C by) const { x = f.multiply(x, by); }
    C negative_product(C x, C y) const { return f.subtract(0, f.multiply(x, y)); }
    void subtract_product(C& r, C x, C y) const { r = f.subtract(r, f.multiply(x, y)); }
    void tidy(std::vector<C>& a, std::vector<C>* = nullptr) const {   // the first one becomes 1
        if (a.empty() || is_one(a[0])) return;
        C by = f.inverse(a[0]);
        for (C& x : a) x = f.multiply(x, by);
    }
    static constexpr bool grows = false;
};

struct Whole {
    using C = BigInt;

    C make(const BigInt& x) const { return x; }
    BigInt plain(const C& x) const { return x; }
    static bool is_zero(const C& x) { return x.is_zero(); }
    void balance(const C& x, const C& y, C& first, C& second) const {
        BigInt common = gcd(x, y);
        first = BigInt::divmod(y, common).first;
        second = BigInt::divmod(x, common).first;
    }
    static bool is_one(const C& x) { return x.size() == 1 && x[0] == 1 && !x.is_negative(); }
    static void scale(C& x, const C& by) { x = x * by; }
    static C negative_product(const C& x, const C& y) { return -(x * y); }
    static void subtract_product(C& r, const C& x, const C& y) { r = r - x * y; }

    // Take out common factors, of both lists together. The first number becomes positive.
    void tidy(std::vector<C>& a, std::vector<C>* b = nullptr) const {
        BigInt common;
        for (auto* list : {&a, b})
            if (list)
                for (const C& x : *list) {
                    common = gcd(common, x);
                    if (is_one(common)) break;
                }
        if (common.is_zero()) return;
        if (!b && !a.empty() && a[0].is_negative()) common = -common;
        if (is_one(common)) return;
        for (auto* list : {&a, b})
            if (list)
                for (C& x : *list) x = BigInt::divmod(x, common).first;
    }
    static constexpr bool grows = true;
};

template <class Domain>
class Buchberger {
    using C = typename Domain::C;
    using P = Poly<C>;

public:
    Buchberger(const Shape& shape, Domain domain)
        : shape_(shape), w_(shape.width()), d_(std::move(domain)) {}

    std::vector<Terms> run(const std::vector<Terms>& given) {
        build<Modular<Prime>>(given, nullptr);
        return result();
    }

    // Most pairs give 0, and finding that out is slow when the numbers get large. So a
    // shadow does the same modulo a prime, and pairs that give 0 there are left out.
    // Returns nothing if the prime was a bad one.
    template <class Other>
    std::optional<std::vector<Terms>> run_with(const std::vector<Terms>& given,
                                               Buchberger<Other>& shadow) {
        if (!build(given, &shadow)) return {};
        std::vector<Terms> found = result();
        // Is it a basis? All in it is in the ideal, so this is certain if the given ones and
        // its own pairs reduce to 0. Now the numbers are small.
        Buchberger check(shape_, d_);
        for (const Terms& terms : found) check.add(check.make(terms));
        for (const Terms& terms : given)
            if (check.reduce(check.make(terms), nullptr).size()) return {};
        for (const Pair& q : check.pairs_) {
            check_interrupt();
            if (check.reduce(check.combine(check.basis_[q.i], check.basis_[q.j], q.join), nullptr).size())
                return {};
        }
        return found;
    }

private:
    template <class>
    friend class Buchberger;

    // Fills the basis. False if the shadow turned out different.
    template <class Other>
    bool build(const std::vector<Terms>& given, Buchberger<Other>* shadow) {
        std::vector<std::pair<P, const Terms*>> start;
        for (const Terms& terms : given) {
            P p = make(terms);
            if (p.size()) start.emplace_back(std::move(p), &terms);
        }
        std::stable_sort(start.begin(), start.end(), [&](const auto& a, const auto& b) {
            return shape_.compare(lead(a.first), lead(b.first)) < 0;
        });
        for (auto& p : start) {
            P r = reduce(std::move(p.first), nullptr);
            if (shadow && !shadow->follow(shadow->reduce(shadow->make(*p.second), nullptr), r.rows))
                return false;
            if (r.size() && (everything_ = add(std::move(r)))) return true;
        }
        while (!pairs_.empty()) {
            check_interrupt();
            Pair pair = next_pair();
            Poly<typename Other::C> image;
            if (shadow) {
                auto same = shadow->next_pair();
                if (same.i != pair.i || same.j != pair.j) return false;
                image = shadow->reduce(
                    shadow->combine(shadow->basis_[same.i], shadow->basis_[same.j], same.join), nullptr);
                if (!image.size()) continue;
            }
            P r = reduce(combine(basis_[pair.i], basis_[pair.j], pair.join), nullptr);
            if (shadow && !shadow->follow(std::move(image), r.rows)) return false;
            if (r.size() && (everything_ = add(std::move(r)))) return true;
        }
        return true;
    }

    // Adds p, if it has the leading term of these rows.
    bool follow(P&& p, const std::vector<number>& rows) {
        if (!p.size() || rows.empty()) return !p.size() && rows.empty();
        if (!std::equal(p.rows.begin(), p.rows.begin() + (std::ptrdiff_t)w_, rows.begin())) return false;
        add(std::move(p));
        return true;
    }

    std::vector<Terms> result() const {
        if (everything_) return {{{Powers(shape_.powers(lead(basis_.back())).size()), BigInt(1)}}};
        std::vector<Terms> out;
        for (std::size_t i = 0; i < basis_.size(); i++) {
            if (!needed_[i]) continue;
            P r = reduce(P(basis_[i]), &basis_[i]);
            Terms terms;
            for (std::size_t t = 0; t < r.size(); t++)
                terms.emplace_back(shape_.powers(&r.rows[t * w_]), d_.plain(r.coefficients[t]));
            out.push_back(std::move(terms));
        }
        return out;
    }

    struct Pair {
        std::size_t i, j;
        std::vector<number> join;
    };

    Pair next_pair() {
        auto best = std::min_element(pairs_.begin(), pairs_.end(), [&](const Pair& a, const Pair& b) {
            int c = shape_.compare(a.join.data(), b.join.data());
            return c ? c < 0 : std::pair(a.j, a.i) < std::pair(b.j, b.i);
        });
        Pair pair = std::move(*best);
        if (&*best != &pairs_.back()) *best = std::move(pairs_.back());
        pairs_.pop_back();
        return pair;
    }

    static const number* lead(const P& p) { return p.rows.data(); }

    P make(const Terms& terms) const {
        std::vector<std::pair<std::vector<number>, C>> all;
        for (const auto& t : terms) {
            C c = d_.make(t.second);
            if (Domain::is_zero(c)) continue;
            all.emplace_back(std::vector<number>(), std::move(c));
            shape_.make(t.first, all.back().first);
        }
        std::sort(all.begin(), all.end(), [&](const auto& a, const auto& b) {
            return shape_.compare(a.first.data(), b.first.data()) > 0;
        });
        P p;
        for (auto& t : all) {
            p.rows.insert(p.rows.end(), t.first.begin(), t.first.end());
            p.coefficients.push_back(std::move(t.second));
        }
        return p;
    }

    // a[from ...] * first - g[1 ...] * second * term, where term = top / (leading term of g)
    P subtract(P& a, std::size_t from, const P& g, const C& first, const C& second,
               const number* top) const {
        P r;
        std::size_t most = a.size() - from + g.size() - 1;
        r.rows.reserve(most * w_);
        r.coefficients.reserve(most);
        std::vector<number> next(w_);
        const bool scaled = !d_.is_one(first);
        std::size_t i = from, j = 1;
        auto step = [&] {
            for (std::size_t k = 0; k < w_; k++)
                next[k] = g.rows[j * w_ + k] + (top[k] - g.rows[k]);
        };
        if (j < g.size()) step();
        while (i < a.size() || j < g.size()) {
            int c = i == a.size() ? -1 : j == g.size() ? 1
                                       : shape_.compare(&a.rows[i * w_], next.data());
            if (c >= 0) {
                C x = std::move(a.coefficients[i]);
                if (scaled) d_.scale(x, first);
                if (c == 0) d_.subtract_product(x, second, g.coefficients[j]);
                if (!Domain::is_zero(x)) {
                    r.rows.insert(r.rows.end(), &a.rows[i * w_], &a.rows[i * w_] + w_);
                    r.coefficients.push_back(std::move(x));
                }
                i++;
            } else {
                r.rows.insert(r.rows.end(), next.begin(), next.end());
                r.coefficients.push_back(d_.negative_product(second, g.coefficients[j]));
            }
            if (c <= 0 && ++j < g.size()) step();
        }
        return r;
    }

    // The remainder after division by the basis, except for one of it.
    P reduce(P rest, const P* skip) const {
        P out;
        std::size_t from = 0, steps = 0;
        while (from < rest.size()) {
            const std::vector<number> top(&rest.rows[from * w_], &rest.rows[from * w_] + w_);
            const P* by = nullptr;
            for (std::size_t i = 0; i < basis_.size() && !by; i++)
                if (needed_[i] && &basis_[i] != skip && shape_.divides(lead(basis_[i]), top.data()))
                    by = &basis_[i];
            if (!by) {
                out.rows.insert(out.rows.end(), top.begin(), top.end());
                out.coefficients.push_back(std::move(rest.coefficients[from++]));
                continue;
            }
            C first, second;
            d_.balance(rest.coefficients[from], by->coefficients[0], first, second);
            if (!d_.is_one(first))
                for (C& x : out.coefficients) d_.scale(x, first);
            rest = subtract(rest, from + 1, *by, first, second, top.data());
            from = 0;
            if (++steps % 16 == 0) {
                check_interrupt();
                if (Domain::grows) d_.tidy(rest.coefficients, &out.coefficients);
            }
        }
        d_.tidy(out.coefficients);
        return out;
    }

    // The combination of a and b where the leading terms cancel.
    P combine(const P& a, const P& b, const std::vector<number>& join) const {
        P moved = a;
        for (std::size_t t = 0; t < a.size(); t++)
            for (std::size_t k = 0; k < w_; k++) moved.rows[t * w_ + k] += join[k] - a.rows[k];
        C first, second;
        d_.balance(a.coefficients[0], b.coefficients[0], first, second);
        return subtract(moved, 1, b, first, second, join.data());
    }

    // Returns whether p is a number, so that the ideal is everything.
    bool add(P&& p) {
        const std::vector<number> top(p.rows.begin(), p.rows.begin() + (std::ptrdiff_t)w_);
        const std::size_t place = basis_.size();
        std::vector<std::vector<number>> joins;
        for (const P& g : basis_) joins.push_back(shape_.join(lead(g), top.data()));
        pairs_.erase(std::remove_if(pairs_.begin(), pairs_.end(),
                                    [&](const Pair& q) {
                                        return shape_.divides(top.data(), q.join.data()) &&
                                               joins[q.i] != q.join && joins[q.j] != q.join;
                                    }),
                     pairs_.end());
        // of the pairs with the same join only one, and none if two leading terms are apart
        std::vector<std::size_t> fresh;
        std::vector<bool> none;
        for (std::size_t i = 0; i < place; i++) {
            if (!needed_[i]) continue;
            bool apart = shape_.apart(lead(basis_[i]), top.data());
            auto same = std::find_if(fresh.begin(), fresh.end(),
                                     [&](std::size_t k) { return joins[k] == joins[i]; });
            if (same == fresh.end()) {
                fresh.push_back(i);
                none.push_back(apart);
            } else if (apart) {
                none[(std::size_t)(same - fresh.begin())] = true;
            }
        }
        for (std::size_t k = 0; k < fresh.size(); k++) {
            const auto& join = joins[fresh[k]];
            if (none[k] || std::any_of(fresh.begin(), fresh.end(), [&](std::size_t i) {
                    return joins[i] != join && shape_.divides(joins[i].data(), join.data());
                }))
                continue;
            pairs_.push_back({fresh[k], place, join});
        }
        for (std::size_t i = 0; i < place; i++)
            if (shape_.divides(top.data(), lead(basis_[i]))) needed_[i] = false;
        basis_.push_back(std::move(p));
        needed_.push_back(true);
        return std::all_of(top.begin(), top.end(), [](number x) { return x == 0; });
    }

    Shape shape_;
    std::size_t w_;
    Domain d_;
    std::vector<P> basis_;
    std::vector<bool> needed_;     // is its leading term not a multiple of a later one?
    std::vector<Pair> pairs_;
    bool everything_ = false;
};

}  // namespace

std::vector<Terms> groebner_basis(const std::vector<Terms>& given, std::size_t variables,
                                  Order order, limb p, std::size_t block) {
    const Shape shape(variables, order, block);
    if (p == 0) {
        const Modular<Prime> modular{Prime(2305843009213693951)};        // 2**61 - 1
        Buchberger<Modular<Prime>> shadow(shape, modular);
        if (auto found = Buchberger<Whole>(shape, Whole()).run_with(given, shadow)) return *found;
        return Buchberger<Whole>(shape, Whole()).run(given);
    }
    if (p == 2) return Buchberger<Modular<Two>>(shape, {Two()}).run(given);
    return Buchberger<Modular<Prime>>(shape, {Prime(p)}).run(given);
}

}  // namespace ash
