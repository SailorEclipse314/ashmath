// Fractals: how many steps it takes until a number gets large, when z becomes z**2 + c again and
// again, for each place of a picture. In ordinary 16-digit floats.
#pragma once

#include <complex>
#include <cstddef>
#include <functional>
#include <vector>

namespace ash {

struct Fractal {
    // What to give for each place, after the number of steps.
    enum Gives {
        smooth,             // the steps with a fraction, so that there are no bands of color
        distance,           // also about how far the place is from the set
        point,              // also how close the path came to 0,
        cross,              // to one of the axes,
        circle,             // or to the circle around 0 with radius 1
        last                // instead of the fraction, the number z where it stopped
    };

    double power = 2;
    bool fold = false;      // the Burning Ship: take the size of both parts of z before each step
    bool upright = false;   // and then turn the imaginary part around, so that the ship is upright
    bool fixed = false;     // is the number below c, and each place a start? If not, it's the other way.
    double re = 0, im = 0;
    std::size_t most = 200; // steps, before a place counts as inside
    Gives gives = smooth;

    std::size_t width() const { return gives == smooth ? 2 : 3; }
};

// For each y and each x: the steps until |z| is above 2 and above |c| (-1 if that doesn't happen, NaN
// if x or y is), and then what `gives` says.
std::vector<float> escape(const Fractal& f, const std::vector<double>& xs, const std::vector<double>& ys);

// ---------------------------------------------------------------------------
// The same with a formula of the user in place of z**2 + c
// ---------------------------------------------------------------------------

using Complexes = std::function<void(std::size_t count, const std::complex<double>* in, std::complex<double>* out)>;

struct Repeated {
    Complexes step;                 // the next z, from z, or from z and c
    Complexes first;                // the first z, from c. Without it that's 0
    Complexes stop;                 // from the same as step: above 0 if z has left. Without it |z| > 100
    bool fixed = false;             // is there no c, so that each place is the first z?
    bool settles = false;           // does z come to rest at a number, instead of leaving?
    double tolerance = 1e-6;        // how short a step is then
    bool alone = false;             // do the functions need the main thread, as Python's do?
    std::size_t most = 200;
    Fractal::Gives gives = Fractal::smooth;

    // Are there places that settle at the same number? With a c, each has its own.
    bool groups() const { return settles && fixed; }
    std::size_t width() const { return gives == Fractal::smooth && !groups() ? 2 : 3; }
};

// As escape(). If f.groups(), the last value says where z settles: at which of `ends`, which gets the new
// ones. That's instead of what `gives` says, unless it's `last`.
std::vector<float> repeat(const Repeated& f, const std::vector<double>& xs, const std::vector<double>& ys,
                          std::vector<std::complex<double>>& ends);

}  // namespace ash
