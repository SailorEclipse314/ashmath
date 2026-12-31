// Plots: functions in ordinary 16-digit floats, and the points and triangles that
// draw them. ashmath/plotting makes these from Python functions.
//
// Proofs and exact digits are not the aim here. A picture needs about 4 digits,
// but it needs a great many points, many times a second.
#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ash {

// Gives points for many inputs at once. in has the inputs of each point one
// after the other, and out gets the coordinates in the same way. A coordinate
// that doesn't exist or isn't real is NaN.
using Points = std::function<void(std::size_t count, const double* in, double* out)>;

// One step of a function, working on the results of earlier ones.
struct FloatStep {
    enum Kind {
        variable, constant, negate, add, subtract, multiply, divide, power, whole_power, root,
        real, imaginary, conjugate, absolute, argument, atan2, gamma, zeta, log_gamma,
        erf, erfc, gamma_part, beta_part, floor, ceil, sign,
        sqrt, exp, ln, sin, cos, tan, sec, csc, cot, asin, acos, atan,
        sinh, cosh, tanh, asinh, acosh, atanh
    };
    Kind kind;
    std::size_t a = 0, b = 0;      // which earlier steps to use, or which variable
    long long n = 0;               // for root and whole_power, and the third step of beta_part
    std::complex<double> value;    // of a constant
};

FloatStep::Kind float_step_kind(const std::string& name);   // throws invalid_argument

class FloatFormula {
public:
    // Each output is the result of a step. Steps must only look back.
    FloatFormula(std::vector<FloatStep> steps, std::vector<std::size_t> outputs,
                 std::size_t variables);

    std::size_t variables() const { return variables_; }
    std::size_t outputs() const { return outputs_.size(); }

    // The values at many points, on all cores if there are enough of them. Each
    // point gives the first variables, and more has the rest, the same for all.
    void operator()(std::size_t count, const double* in, const std::vector<double>& more,
                    double* out) const;

    // The first output at up to 64 points, on this core. Where a step has no real result, the
    // answer is NaN, even if later steps would bring it back to the real numbers.
    static constexpr std::size_t TOGETHER = 64;
    void only_real(std::size_t count, const double* in, double* out) const;
    bool is_real() const { return real_; }
    std::size_t steps() const { return steps_.size(); }

    // The same with complex numbers in and out, and only for the first output.
    void with_complex(std::size_t count, const std::complex<double>* in, const std::vector<double>& more,
                      std::complex<double>* out) const;

private:
    void some(std::size_t count, const double* in, const std::vector<double>& more,
              double* out, bool complex_too = true) const;
    const std::complex<double>* with_complex(const double* in,
                                             const std::vector<double>& more) const;

    std::vector<FloatStep> steps_;
    std::vector<std::size_t> outputs_;
    std::size_t variables_;
    bool real_ = true;             // no constants with an imaginary part
};

// Data on a grid as a function of 2 numbers, NaN outside it.
struct Table {
    std::size_t columns, rows;
    std::array<double, 4> range;   // x from and to, y from and to
    bool smooth;                   // blend between the values, or a flat cell for each
    std::vector<double> values;    // row by row, from the lowest y
    std::size_t inputs = 2;        // 1 for a single row, where only x counts
    bool graph = false;            // give the inputs too, before the value

    void operator()(std::size_t count, const double* in, double* out) const;
};

// The scale of an axis: what is at x is shown at f(x). f must go up from low to high.
struct Axis {
    Points f;                      // one number to one number
    double low, high;

    double inverse(double shown) const;    // NaN if nothing is shown there
};

// f with the numbers of the axes instead of its own. The first `inputs` of the numbers that
// it takes are places on the axes, and so is each output if `places`. An axis may be missing.
Points on_axes(Points f, const std::vector<std::optional<Axis>>& axes, std::size_t given,
               std::size_t inputs, std::size_t outputs, bool places);

// ---------------------------------------------------------------------------
// The shapes. They come out relative to the middle of the view and scaled, so
// that they fit in 32-bit floats however far the view is zoomed in.
// ---------------------------------------------------------------------------

struct View {
    std::size_t dimensions = 2;
    std::array<double, 3> center{}, scale{1, 1, 1};   // shown is (x - center) * scale
    std::array<double, 3> limit{};                    // what is further out can't be seen
};

// The curve f(t) for t from a to b: points one after the other, with NaNs where
// the curve is broken. In 2D the scale should give pixels. It takes more points
// where the curve bends, and looks for jumps, poles and the ends of its domain.
// If breaks is given, it gets the t on both sides of each jump.
std::vector<float> curve_points(const Points& f, double a, double b, std::size_t count,
                                const View& view, std::size_t most,
                                std::vector<double>* breaks = nullptr);

struct Triangles {
    std::vector<float> vertices;           // x, y, z and then the normal
    std::vector<std::uint32_t> corners;    // 3 for each triangle
    std::vector<std::uint32_t> lines;      // 2 for each piece of a mesh line
    std::vector<double> inputs;            // u and v of each vertex, on a surface f(u, v)
    std::vector<float> levels;             // of each vertex, on a surface f(x, y, z) = level
};

// The surface f(u, v) on a grid of columns by rows cells, with `mesh` lines each
// way. If graph, it is z = f(x, y), which is cut where z jumps.
Triangles surface_triangles(const Points& f, const std::array<double, 4>& range,
                            std::size_t columns, std::size_t rows, std::size_t mesh, bool graph,
                            const View& view);

// The curves f(x, y) = level, for each level: points with NaNs between the pieces. With
// touching, also where f only touches the level, as (x - y)**2 = 0 does.
std::vector<std::vector<float>> level_curves(const Points& f, const std::array<double, 4>& range,
                                             std::size_t columns, std::size_t rows,
                                             const std::vector<double>& levels, bool touching,
                                             const View& view);

// The surfaces f(x, y, z) = level, on a grid of cells * cells * cells.
Triangles level_surfaces(const Points& f, const std::array<double, 6>& range, std::size_t cells,
                         const std::vector<double>& levels, const View& view);

// A solution of differential equations, as steps one after the other from the lowest time to
// the highest. Each has a time, the length of the step (below 0 if it was taken backwards)
// and 5 numbers for each value, from which any time in it can be worked out.
struct Solution {
    std::size_t values = 0;        // how many there are at each time
    std::vector<double> steps;
    double from = 0, to = 0;       // the times that it reaches
    bool tired = false;            // did it stop because it took too many steps?

    void at(double time, double* out) const;
    std::size_t width() const { return 2 + 5 * values; }
};

// Starts at `start` when it is `time`, and goes to `from` and `to`, or until the solution blows
// up or f stops existing. f gives the highest derivatives. It gets the time (if timed), then
// the unknowns, then their first derivatives, and so on, as in solve_ode.
Solution solve(const Points& f, bool timed, std::size_t unknowns, const std::vector<double>& start,
               double time, double from, double to, double accuracy, std::size_t most);

// The values of f on a grid: counts[d] of them from range[2d] to range[2d + 1], where the
// first input goes fastest. If f has several outputs, those of a place stay together.
std::vector<float> grid_values(const Points& f, const std::vector<double>& range,
                               const std::vector<std::size_t>& counts, std::size_t outputs = 1);

}  // namespace ash
