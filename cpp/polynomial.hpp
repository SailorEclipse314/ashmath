// Polynomials in several variables with whole-number coefficients, for the exact
// formulas of tensor calculus. ashmath/tensors/polynomials.py has the same in Python.
#pragma once

#include <optional>
#include <utility>
#include <vector>

#include "bigint.hpp"

namespace ash {

// The terms are in order, highest powers of the first variable first. The powers of
// one term are packed four to a word, so that words compare as the powers do. The top
// bit of each power stays 0 and shows when one gets too large.
class Polynomial {
public:
    using word = std::uint64_t;
    static constexpr word TOP_BITS = 0x8000800080008000ull;

    explicit Polynomial(std::size_t variables = 0)
        : variables_(variables), width_((variables + 3) / 4) {}
    static Polynomial constant(std::size_t variables, const BigInt& value);

    std::size_t variables() const { return variables_; }
    std::size_t width() const { return width_; }   // words per term
    std::size_t size() const { return coefficients_.size(); }
    bool is_zero() const { return coefficients_.empty(); }
    bool is_constant() const;                      // also for 0
    bool is_one() const;
    const word* powers(std::size_t term) const { return powers_.data() + term * width_; }
    const BigInt& coefficient(std::size_t term) const { return coefficients_[term]; }
    unsigned power(std::size_t term, std::size_t v) const {
        return (unsigned)(powers(term)[v / 4] >> shift(v)) & 0xffff;
    }
    static int shift(std::size_t v) { return 48 - 16 * (int)(v % 4); }
    unsigned degree(std::size_t v) const;

    // For building: each term must come after the last one in the order.
    void append(const word* powers, BigInt&& coefficient);

    friend bool operator==(const Polynomial& a, const Polynomial& b);

private:
    friend class Collector;
    std::size_t variables_, width_;
    std::vector<word> powers_;
    std::vector<BigInt> coefficients_;
};

// Adds up terms that come in any order.
class Collector {
public:
    explicit Collector(std::size_t variables);
    void add(const Polynomial::word* powers, BigInt&& coefficient);
    Polynomial finish();

private:
    void grow();
    std::size_t place(const Polynomial::word* powers) const;

    Polynomial terms_;                    // not in order
    std::vector<std::uint32_t> table_;    // 1 + the number of a term, or 0
};

Polynomial add(const Polynomial& a, const Polynomial& b, bool minus = false);
Polynomial multiply(const Polynomial& a, const Polynomial& b);
Polynomial power(const Polynomial& a, unsigned long long n);
Polynomial times(const Polynomial& a, const BigInt& n, const BigInt& d);   // a * n / d, exactly
Polynomial shifted(const Polynomial& a, const std::vector<unsigned>& by);
Polynomial slope(const Polynomial& a, std::size_t v);
Polynomial positive(const Polynomial& a);          // a or -a, with the first coefficient above 0
std::optional<Polynomial> divide(const Polynomial& a, const Polynomial& b);   // if exact

BigInt gcd(BigInt a, BigInt b);
BigInt content(const Polynomial& a);               // the gcd of the coefficients

// a = content * variables ** powers * rest
struct Stripped {
    BigInt content;
    std::vector<unsigned> powers;
    Polynomial rest;
};
Stripped strip(const Polynomial& a);

Polynomial gcd(const Polynomial& a, const Polynomial& b);
std::vector<std::pair<Polynomial, long long>> repeats(const Polynomial& a);

// variable ** degree is top / bottom.
struct Rule {
    std::size_t variable;
    unsigned degree;
    std::optional<Polynomial> top, bottom;   // both or neither: not known yet
};

struct UnknownRule {   // thrown when such a rule is needed
    std::size_t variable;
};

// a = first / second, without powers that a rule can replace.
std::pair<Polynomial, Polynomial> reduce(const Polynomial& a, const std::vector<Rule>& rules);

// top / bottom in lowest terms, with variables that have a rule cleared from the
// bottom, as long as it has at most `most` terms.
std::pair<Polynomial, Polynomial> lowest_terms(Polynomial top, Polynomial bottom,
                                               const std::vector<Rule>& rules, std::size_t most);

}  // namespace ash
