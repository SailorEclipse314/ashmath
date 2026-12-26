// What all simulations share: when to stop.
#pragma once

#include <chrono>
#include <limits>

#include "parallel.hpp"
#include "simulate.hpp"

namespace ash {

constexpr double INFINITE = std::numeric_limits<double>::infinity();

// Counts the time that is left, and the seconds of work.
class Clock {
public:
    explicit Clock(const Run& run) : run_(run), start_(std::chrono::steady_clock::now()) {}

    // The next step, when the system would allow this one. 0 at the end.
    double step(double most) {
        check_interrupt();
        double left = run_.duration - done_;
        if (left <= 1e-12 * run_.duration) return 0;
        if (done_ > 0 && run_.budget > 0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count() > run_.budget)
            return 0;
        if (!(most > 1e-12 * run_.duration)) most = 1e-12 * run_.duration;
        last_ = most >= left;
        return last_ ? left : most < left / 2 ? most : left / 2;   // no tiny step at the end
    }
    // shorter: it had to take less than that.
    void took(double step, bool shorter = false) { done_ = last_ && !shorter ? run_.duration : done_ + step; }
    double done() const { return done_; }

private:
    const Run& run_;
    std::chrono::steady_clock::time_point start_;
    double done_ = 0;
    bool last_ = false;
};

}  // namespace ash
