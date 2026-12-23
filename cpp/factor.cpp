// Factors polynomials modulo a prime: first those of one degree together, then apart
// (D. Cantor and H. Zassenhaus, 1981).

#include "parallel.hpp"
#include "prime.hpp"

namespace ash {
namespace {

template <class Field>
class Factoring {
public:
    explicit Factoring(const Field& f) : f_(f) {}

    std::vector<std::pair<List, std::size_t>> run(const List& given) {
        List a;
        for (limb x : given) a.push_back(f_.make(x));
        std::vector<std::pair<List, std::size_t>> out;
        std::size_t times = 1;
        while (a.size() > 1) {
            List d = derivative(a);
            if (!d.empty()) {
                List c = gcd(a, d, f_), w = quotient(a, c);
                for (std::size_t k = 1; w.size() > 1; k++) {
                    List y = gcd(w, c, f_), part = quotient(w, y);
                    if (part.size() > 1)
                        for (List& g : squarefree(part)) out.emplace_back(std::move(g), k * times);
                    c = quotient(c, y);
                    w = std::move(y);
                }
                a = std::move(c);
            }
            if (a.size() > 1) {              // what is left is a p-th power
                std::size_t p = (std::size_t)f_.value(), n = (a.size() - 1) / p;
                for (std::size_t i = 0; i <= n; i++) a[i] = a[i * p];
                a.resize(n + 1);
                times *= p;
            }
        }
        for (auto& part : out)
            for (limb& x : part.first) x = f_.plain(x);
        return out;
    }

private:
    List derivative(const List& a) const {
        List d;
        for (std::size_t i = 1; i < a.size(); i++) d.push_back(f_.multiply(a[i], f_.make(i)));
        trim(d);
        return d;
    }

    List quotient(List a, const List& b) const { return divide(a, b, f_); }

    // a * b modulo m, which has the highest coefficient 1
    List multiply(const List& a, const List& b, const List& m) const {
        if (a.empty() || b.empty()) return {};
        List r(a.size() + b.size() - 1);
        for (std::size_t i = 0; i < a.size(); i++)
            if (a[i])
                for (std::size_t j = 0; j < b.size(); j++)
                    r[i + j] = f_.add(r[i + j], f_.multiply(a[i], b[j]));
        trim(r);
        divide(r, m, f_);
        return r;
    }

    List power(List a, limb n, const List& m) const {
        List r{f_.one()};
        while (true) {
            if (n & 1) r = multiply(r, a, m);
            if (!(n >>= 1)) return r;
            a = multiply(a, a, m);
        }
    }

    // rows[i] = x**(p*i) modulo m, so that a**p is the sum of the a[i] * rows[i]
    std::vector<List> frobenius(const List& m) const {
        std::vector<List> rows{{f_.one()}};
        List x{0, f_.one()};
        divide(x, m, f_);
        List step = power(x, f_.value(), m);
        while (rows.size() + 1 < m.size()) {
            check_interrupt();
            rows.push_back(multiply(rows.back(), step, m));
        }
        return rows;
    }

    List raise(const List& a, const std::vector<List>& rows) const {   // a**p
        List r(rows.size());
        for (std::size_t i = 0; i < a.size(); i++)
            if (a[i])
                for (std::size_t j = 0; j < rows[i].size(); j++)
                    r[j] = f_.add(r[j], f_.multiply(a[i], rows[i][j]));
        trim(r);
        return r;
    }

    std::vector<List> squarefree(List a) {
        std::vector<List> out;
        if (a.size() > 2) {
            auto rows = frobenius(a);
            const List x{0, f_.one()};
            List power = x, rest = a;        // power is x**(p**d) modulo a, a multiple of rest
            for (std::size_t d = 1; rest.size() - 1 >= 2 * d; d++) {
                check_interrupt();
                power = raise(power, rows);
                List difference = power;
                if (difference.size() < 2) difference.resize(2);
                difference[1] = f_.subtract(difference[1], f_.one());
                trim(difference);
                divide(difference, rest, f_);
                List g = gcd(rest, difference, f_);
                if (g.size() > 1) {
                    split(g, d, out);
                    rest = quotient(rest, g);
                }
            }
            a = std::move(rest);
        }
        if (a.size() > 1) out.push_back(std::move(a));
        return out;
    }

    limb random() {
        state_ = state_ * 6364136223846793005ull + 1442695040888963407ull;
        return f_.make(state_ >> 2);
    }

    // The factors of a, which all have degree d.
    void split(const List& a, std::size_t d, std::vector<List>& out) {
        if (a.size() == d + 1) {
            out.push_back(a);
            return;
        }
        auto rows = frobenius(a);
        while (true) {
            check_interrupt();
            List r(a.size() - 1);
            for (limb& x : r) x = random();
            trim(r);
            if (r.size() < 2) continue;
            List s = r;
            if (f_.value() == 2) {           // r + r**2 + r**4 + ...: 0 or 1 modulo each factor
                List t = r;
                for (std::size_t i = 1; i < d; i++) {
                    t = raise(t, rows);
                    if (s.size() < t.size()) s.resize(t.size());
                    for (std::size_t j = 0; j < t.size(); j++) s[j] = f_.add(s[j], t[j]);
                    trim(s);
                }
            } else {                         // r**((p**d - 1)/2): 1 or -1 modulo each factor
                for (std::size_t i = 1; i < d; i++) s = multiply(raise(s, rows), r, a);
                s = power(s, (f_.value() - 1) / 2, a);
                if (s.empty()) s.push_back(0);
                s[0] = f_.subtract(s[0], f_.one());
                trim(s);
            }
            List g = gcd(a, s, f_);
            if (g.size() > 1 && g.size() < a.size()) {
                split(g, d, out);
                split(quotient(a, g), d, out);
                return;
            }
        }
    }

    Field f_;
    std::uint64_t state_ = 1;
};

}  // namespace

std::vector<std::pair<List, std::size_t>> factor_modulo(const List& a, limb p) {
    return p == 2 ? Factoring<Two>(Two()).run(a) : Factoring<Prime>(Prime(p)).run(a);
}

List gcd_modulo(const List& a, const List& b, limb p) {
    const Prime f(p);
    List x, y;
    for (limb c : a) x.push_back(f.make(c));
    for (limb c : b) y.push_back(f.make(c));
    trim(x);
    trim(y);
    List g = gcd(std::move(x), std::move(y), f);
    for (limb& c : g) c = f.plain(c);
    return g;
}

}  // namespace ash
