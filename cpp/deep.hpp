// The Mandelbrot set and Julia sets in a view so small that floats can't tell its places apart. One path
// is worked out with many digits, and each place only as a small difference from it.
#pragma once

#include <complex>
#include <vector>

#include "fractal.hpp"

namespace ash {

struct DeepFractal {
    using Path = std::vector<std::complex<double>>;
    // z after each step, starting with the first z, until it has left or there are enough steps.
    Path path;                      // for one place
    Path zero;                      // the same from 0 with the same c. If empty, that's what path is
    std::complex<double> c;         // of these paths
};

// As escape(), but xs and ys count from the place that has the path. f must have a whole power and no fold.
// The distances come out in units of `pixel`.
std::vector<float> escape_deep(const Fractal& f, const DeepFractal& paths, const std::vector<double>& xs,
                               const std::vector<double>& ys, double pixel);

}  // namespace ash
