// Fractals: how many steps it takes until a number gets large, when z becomes z**2 + c again and
// again, for each place of a picture. In ordinary 16-digit floats.
#pragma once

#include <cstddef>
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

}  // namespace ash
