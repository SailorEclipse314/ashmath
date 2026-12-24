// Shapes made of smaller copies of themselves, such as the Sierpinski triangle and ferns. Each function
// says where one of the copies goes.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "plot.hpp"

namespace ash {

struct Copies {
    std::vector<Points> functions;  // from x and y to x and y
    std::vector<double> weights;    // how often to use each one. If empty, so that dots are evenly apart
    bool alone = false;             // do they need the main thread and take long, as Python's do?

    // The picture: the edges of its columns and rows, or only the first and last if they're evenly apart.
    std::vector<double> xs, ys;
    std::size_t columns = 0, rows = 0;      // with 0 there is only the range below
    std::size_t dots = 0;
};

struct CopiesPicture {
    // For each y and each x: in which copy most of its dots are, from 0, plus sqrt(dots / (most + 1)). Or
    // -1 if there are none.
    std::vector<float> values;
    std::array<double, 4> range;    // of the whole shape: x from and to, y from and to
    double usual = 0, most = 0;     // the dots in an ordinary place that has some, and in the fullest one
};

// All the dots go where they can be seen, so that there are as many in a view that's far zoomed in.
// Throws invalid_argument if the copies don't get smaller.
CopiesPicture copies(const Copies& given);

}  // namespace ash
