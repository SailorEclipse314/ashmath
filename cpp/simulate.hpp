// Simulations in ordinary 16-digit floats: bodies that attract each other, springs, balls
// that bounce, and pendulums. ashmath/simulations/kernels.py does the same in Python.
#pragma once

#include <cstddef>
#include <vector>

namespace ash {

// A state has all places, one after the other, and then all velocities.
struct Run {
    double duration = 0;        // how far to go
    double accuracy = 0;        // a step is this part of the fastest time in the system
    double budget = 0;          // seconds of work after which it stops early, or 0
};

struct Gravity {
    std::size_t dimensions = 2;
    std::vector<double> masses;     // 0 or more
    std::vector<double> fixed;      // not 0 for a body that keeps its velocity
    double G = 1;
    double softening = 0;           // added to all distances, as in sqrt(r**2 + softening**2)
    double opening = 0;             // above 0: far away groups wider than this times their distance
                                    // aren't opened, but pull as one body. It needs a softening
};

// Moves the state, and returns the time that it went.
double run_gravity(const Gravity& g, std::vector<double>& state, const Run& run);
double gravity_energy(const Gravity& g, const std::vector<double>& state);    // the potential energy

struct Springs {
    std::size_t dimensions = 2;
    std::vector<double> masses, fixed;
    std::vector<double> ends;       // for each spring its two bodies,
    std::vector<double> lengths;    // its length at rest,
    std::vector<double> stiffness;
    double damping = 0;             // how much each spring resists, for its stiffness: a time
    double drag = 0;                // the part of the speed that the air takes in a second
    std::vector<double> gravity;    // an acceleration
    double floor = 0;               // the lowest place of the last coordinate, or -infinity
    double bounce = 0, friction = 0;    // of the floor
};

double run_springs(const Springs& s, std::vector<double>& state, const Run& run);

struct Balls {
    std::size_t dimensions = 2;
    std::vector<double> masses, radii, fixed;
    std::vector<double> gravity;
    std::vector<double> box;        // from and to, for each dimension. They may be infinite
    double bounce = 1;              // the part of the speed that is left after a hit
    double hits = 0;                // between balls: it counts them
    double push = 0;                // the momentum that the walls took
};

double run_balls(Balls& b, std::vector<double>& state, const Run& run);

struct Pendulums {
    std::vector<double> lengths, masses;    // from the top to the end
    double gravity = 9.8, friction = 0;     // friction: the part of the spin that is lost in a second
};

// The state has, for each pendulum, all angles and then how fast they change.
double run_pendulums(const Pendulums& p, std::vector<double>& state, const Run& run);

}  // namespace ash
