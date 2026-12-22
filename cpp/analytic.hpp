// Rigorous complex analysis: functions with Taylor series whose coefficients and
// errors are proven. ashmath/calculus/complex_analysis.py makes these from Python
// functions.
#pragma once

#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "box.hpp"

namespace ash {

// Special functions that have a Taylor series everywhere, except for loggamma
// (which has a cut at the negative numbers) and hyper with as many a as b + 1.
struct SpecialFunction {
    // zeta is (s - 1) zeta(s, a[0]), and zeta_without_pole is zeta(s, a[0]) - 1/(s - 1).
    enum Kind { reciprocal_gamma, loggamma, zeta, zeta_without_pole, hyper };
    Kind kind;
    std::vector<Box> a, b;       // numbers that go with it, not depending on z
    long long derivative = 0;    // which derivative is meant
};

// One step of a function, working on the results of earlier ones.
struct AnalyticStep {
    std::string kind;   // var, c, add, mul, div, power, special, or the name of a function
    std::size_t a = 0, b = 0;
    long long n = 0;    // for power, a whole number
    Box value;          // for c
    SpecialFunction function{};   // for special
};

using BoxSeries = std::vector<Box>;   // coefficients that are left out at the end are 0

// ---------------------------------------------------------------------------
// The function f in two forms. One is the steps as they were given. The other
// is a product of powers of functions that are never infinite, such as
// sin(z)**1 * cos(z)**-1 for tan(z). So zeros and poles of f are zeros of these
// factors, and what they have in common has already been cancelled.
// ---------------------------------------------------------------------------

class Analytic {
public:
    explicit Analytic(const std::vector<AnalyticStep>& steps);

    enum Kind { variable, constant, add, multiply, divide, power, exp, ln, sqrt, wave, sine, cosine,
                special };
    struct Node {
        Kind kind;
        std::size_t a, b;
        long long n;          // the exponent, or which special function
        Box value;            // of a constant that was given
        bool is_constant;     // doesn't depend on the variable
    };
    using Factors = std::map<std::size_t, long long>;   // node -> exponent, never 0

    const std::vector<Node>& nodes() const { return nodes_; }
    const SpecialFunction& special_function(long long n) const { return specials_[(std::size_t)n]; }
    std::size_t direct() const { return direct_; }
    const Factors& factors() const { return factors_; }
    std::size_t reduced() const { return reduced_; }    // the factors, multiplied out

private:
    std::size_t make(Kind kind, std::size_t a = 0, std::size_t b = 0, long long n = 0);
    std::size_t number(const Box& value);
    std::size_t sum(std::size_t a, std::size_t b);
    std::size_t product(std::size_t a, std::size_t b);
    std::size_t raised(std::size_t a, long long n);
    std::size_t called(const std::string& name, std::size_t a);
    std::size_t applied(const SpecialFunction& f, std::size_t a);
    std::size_t multiplied(const Factors& f);
    Factors factors_of_sum(const Factors& f, const Factors& g);

    std::vector<Node> nodes_;
    std::vector<SpecialFunction> specials_;
    std::map<std::tuple<int, std::size_t, std::size_t, long long>, std::size_t> known_;
    Factors factors_;
    std::size_t direct_, reduced_;
};

// One node of an Analytic, ready to be worked out with p digits.
class Evaluator {
public:
    Evaluator(const Analytic& f, std::size_t root, long long p, Edge edge = Edge::none);

    // The coefficients of f(x + t) up to t**order: coefficient k is sure to hold
    // f^(k)(z) / k! for every z in x. An error if f may not be analytic there.
    // Safe to call from several threads at once.
    BoxSeries operator()(const Box& x, std::size_t order) const;
    Box value(const Box& x) const;

    long long precision() const { return p_; }

private:
    const Analytic& f_;
    std::size_t root_;
    long long p_;
    Edge edge_;
    std::vector<std::size_t> needed_;
    std::vector<BoxSeries> constants_;
};

BoxSeries product(const BoxSeries& a, const BoxSeries& b, std::size_t order, long long p);
BoxSeries quotient(const BoxSeries& a, const BoxSeries& b, std::size_t order, long long p);
BoxSeries whole_power(const BoxSeries& a, unsigned long long n, std::size_t order, long long p);
BoxSeries exp_series(const BoxSeries& a, std::size_t order, long long p);
BoxSeries ln_series(const BoxSeries& a, std::size_t order, long long p, Edge edge = Edge::none);

// The coefficients at every point of the box (special_series.cpp).
BoxSeries special_series(const SpecialFunction& f, const Box& z, std::size_t order, long long p);

// ---------------------------------------------------------------------------
// What the coefficients that are left out can add up to. If |f| <= M on the disc
// around c with radius R, then Cauchy's estimate says that coefficient k is at
// most M / R**k. So past the first m terms, |z - c| <= r gives at most
// M * (r/R)**m / (1 - r/R).
// ---------------------------------------------------------------------------

struct Discs {
    std::vector<std::pair<Real, Real>> known;   // (R, M)

    // The best bound these give, or a negative number if there is none.
    Real remainder(const Real& r, std::size_t m) const;
};

// Tries discs with radius r * ratio for these ratios, which must go up.
Discs find_discs(const Evaluator& f, const Complex& center, const Real& r,
                 const std::vector<double>& ratios);

// ---------------------------------------------------------------------------
// Zeros and poles (locate.cpp)
// ---------------------------------------------------------------------------

struct Zero {
    Box where;             // holds exactly this many zeros, counted with multiplicity
    long long count;
    bool exact;            // it's one zero, at the one point in where
};

// The number of zeros in the disc if that can be proven from this series, else -1.
long long count_in_disc(const BoxSeries& series, const Real& r, const Real& remainder);

// Closes in on zeros that are close together, until the disc is smaller than
// goal(size of the center). False if they can't be proven to be that close.
struct Cluster {
    Complex center;
    Real radius;
    long long count;
    Discs discs;           // around the first center
    bool exact = false;
};
bool close_in(const Analytic& f, std::size_t root, Cluster& cluster, long long digits,
              const Real& smallest_goal);

struct Located {
    std::vector<std::pair<Box, long long>> points;   // the order: above 0 a zero, below 0 a pole
    std::vector<Box> unsettled;                      // anything else is in these
};

// All zeros and poles in the region, and maybe some just outside it. mirrored
// says that f(conj(z)) = conj(f(z)).
Located locate(const Analytic& f, const Box& region, long long digits, bool mirrored);

// ---------------------------------------------------------------------------
// Integrals and Laurent series (contour.cpp)
// ---------------------------------------------------------------------------

struct Curve {
    enum Kind { line, arc, general };
    Kind kind;
    Box a, b;                    // line: the ends. arc: center and radius
    Interval from, to;           // arc: angles. general: the variable
    long long turns = 0;         // arc: if not 0, to is from + 2 pi * turns
    const Analytic* z = nullptr; // general
};

Box contour_integral(const Analytic& f, std::size_t root, const std::vector<Curve>& path,
                     long long digits);

struct Laurent {
    Box center;
    long long first;     // the exponent of the first coefficient
    BoxSeries c;
};

// Raised if there are poles so close together that they can't be told apart.
struct Crowded : std::domain_error {
    using std::domain_error::domain_error;
};

// The Laurent series up to (z - center)**last. If within isn't negative and there
// is a pole no further than that from the middle of at, the center is that pole.
Laurent laurent(const Analytic& f, const Box& at, const Real& within, long long last,
                long long digits);

// The coefficients from first to last of the Laurent series that is right on the
// circle around center with radius r.
BoxSeries laurent_on_circle(const Analytic& f, const Complex& center, const Real& r,
                            long long first, long long last, long long digits);

// The sum of the residues at the poles no further than within from the middle of at.
Box residue(const Analytic& f, const Box& at, const Real& within, long long digits);

}  // namespace ash
