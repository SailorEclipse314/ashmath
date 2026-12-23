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
        real, imaginary, conjugate, absolute, argument,
        sqrt, exp, ln, sin, cos, tan, sec, csc, cot, asin, acos, atan,
        sinh, cosh, tanh, asinh, acosh, atanh
    };
    Kind kind;
    std::size_t a = 0, b = 0;      // which earlier steps to use, or which variable
    long long n = 0;               // for root and whole_power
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

private:
    void some(std::size_t count, const double* in, const std::vector<double>& more,
              double* out) const;
    std::complex<double> with_complex(std::size_t output, const double* in,
                                      const std::vector<double>& more) const;

    std::vector<FloatStep> steps_;
    std::vector<std::size_t> outputs_;
    std::size_t variables_;
    bool real_ = true;             // no constants with an imaginary part
};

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
std::vector<float> curve_points(const Points& f, double a, double b, std::size_t count,
                                const View& view, std::size_t most);

struct Triangles {
    std::vector<float> vertices;           // x, y, z and then the normal
    std::vector<std::uint32_t> corners;    // 3 for each triangle
    std::vector<std::uint32_t> lines;      // 2 for each piece of a mesh line
};

// The surface f(u, v) on a grid of columns by rows cells, with `mesh` lines each
// way. If graph, it is z = f(x, y), which is cut where z jumps past the limits.
Triangles surface_triangles(const Points& f, const std::array<double, 4>& range,
                            std::size_t columns, std::size_t rows, std::size_t mesh, bool graph,
                            const View& view);

}  // namespace ash
