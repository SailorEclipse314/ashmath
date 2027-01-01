// A formula as a list of steps, each working on the results of earlier ones.
// ashmath/core/compiled.py makes these from Python functions.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "functions.hpp"
#include "parallel.hpp"

namespace ash {

using Function = Complex (*)(const Complex&, long long);

struct Step {
    enum Kind {
        variable, constant, pi, e, negate, add, subtract, multiply, divide, power, root, call,
        real, imaginary, conjugate, absolute,
        // Only in formulas for Taylor series:
        exp, ln, sin_cos, pick, constant_power, integrate
    };
    Kind kind;
    std::size_t a = 0, b = 0;      // which earlier steps to use; which variable; sin or cos
    Complex value;                 // a constant, or a constant exponent
    BigInt n;                      // for root
    Function function = nullptr;   // for call and integrate
};

Step::Kind step_kind(const std::string& name);   // throws invalid_argument
Function find_function(const std::string& name);

using Series = std::vector<Complex>;

class Formula {
public:
    // The answer is the result of the last output. Steps must only look back.
    Formula(std::vector<Step> steps, std::vector<std::size_t> outputs, std::size_t variables);

    std::size_t variables() const { return variables_; }

    // The value of the first output.
    const Complex& operator()(const std::vector<Complex>& x, long long p);

    // The same with one variable after the other: start works out what needs none of them, fix(k) what
    // needs variable k and maybe earlier ones, and result is the value after the last one.
    void start(long long p);
    void fix(std::size_t variable, const std::vector<Complex>& x, long long p);
    const Complex& result() const { return results_[outputs_[0]]; }

    // For an ODE: outputs are the highest derivatives of m unknowns, and the
    // variables are t and the state y. Returns the Taylor series of each y.
    std::vector<Series> taylor(const Complex& t, const std::vector<Complex>& y, std::size_t order,
                               long long p);

private:
    void work_out(std::size_t i, const std::vector<Complex>& x, long long p);
    void next_coefficient(std::size_t i, std::size_t k, long long p);

    std::vector<Step> steps_;
    std::vector<std::size_t> outputs_;
    std::size_t variables_;
    std::vector<Complex> results_;
    std::vector<std::vector<std::size_t>> stages_;   // the steps for each variable, for fix
    long long ready_for_ = 0;      // the precision pi and e are worked out for

    struct Work {                  // for Taylor series
        Series c, extra, scaled;
    };
    std::vector<Work> work_;
};

// The values at many points, on all cores.
std::vector<Complex> values_at(const Formula& f, const std::vector<std::vector<Complex>>& points,
                               long long p);

// f(first) + f(first + 1) + ..., count terms, on all cores. The answer doesn't depend on how many there are.
Complex sum_of(const Formula& f, long long first, std::size_t count, long long p);

// ---------------------------------------------------------------------------
// Integrals of the formula over its last variable. x holds all variables; the
// last one is overwritten. See ashmath/calculus/integrals.py.
// ---------------------------------------------------------------------------

struct Node {
    Real t, weight;
};
std::vector<Node> gauss_nodes(long long m, long long digits);

struct Estimate {
    Complex value;
    Real size;   // about the integral of the absolute value
};
Estimate gauss(Formula& f, std::vector<Complex>& x, const Complex& a, const Complex& b,
               const std::vector<const Complex*>& nodes, long long p);
std::optional<Estimate> tanh_sinh(Formula& f, std::vector<Complex>& x, const Complex& a,
                                  const Complex& b, long long digits, long long p);

}  // namespace ash
