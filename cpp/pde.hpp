// Partial differential equations with ordinary floats, for plots: finite differences on an
// even grid. solve_pde in Python is the one with digits that are checked.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "plot.hpp"

namespace ash {

// a*u + b*(du/dn) = g on one side, where n points out.
struct Side {
    enum Kind { free, given, around } kind = free;   // around: the other side comes next
    double a = 1, b = 0;
    Points g;                                        // of the time (if timed) and the place
};

struct Equation {
    std::size_t dimensions = 1;
    std::array<double, 2> low{}, high{};
    std::array<std::size_t, 2> cells{1, 0};
    Points f;           // of the time (if timed), the place, u, and then the derivatives of u
    std::vector<std::array<int, 2>> derivatives;     // how often in x and in y, for each
    std::array<Side, 4> sides;                       // left, right, bottom, top
    std::size_t order = 0;                           // of the derivative in time that f gives, or 0
    std::vector<Points> start;                       // u, and u_t if order is 2, of the place
};

struct Frames {
    std::vector<double> values;    // all places for the first time, then for the next
    std::size_t count = 0;         // how many times it got to
    bool tired = false;            // did it stop because it would take too long?
};

// Every frame has (cells[0] + 1) * (cells[1] + 1) values, where x goes fastest. Without a time
// there is one frame, and times is ignored.
Frames solve_equation(const Equation& e, const std::vector<double>& times, double accuracy,
                      double most_work);

}  // namespace ash
