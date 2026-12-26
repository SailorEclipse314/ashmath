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
    std::vector<double> moving;     // how fast each of those moves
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

// Heat in cells of a plate, or of a rod with one row. Each cell exchanges heat with its neighbors.
struct Heat {
    std::size_t columns = 0, rows = 0;
    std::vector<double> across;     // for each cell the conductance to the next one in its row,
    std::vector<double> up;         // and to the one in the next row, in W/K
    std::vector<double> capacity;   // J/K, or 0 for a cell that keeps its temperature
    std::vector<double> source;     // W: what heats it
    std::vector<double> loss;       // W/K: to the surroundings
    double outside = 0;             // the temperature of those
};

double run_heat(const Heat& h, std::vector<double>& temperatures, const Run& run);

// Air or water that flows in square cells, by the lattice Boltzmann method. Lengths are in cells and times in steps.
// It carries something along: smoke, or heat.
struct Flow {
    std::size_t columns = 0, rows = 0;
    std::vector<double> solid;      // for each cell: not 0 if nothing flows there
    std::vector<double> keeps;      // the amount of smoke that a cell keeps, or NaN
    enum Sides { WALLS = 0, OPEN = 1, AROUND = 2 };
    int across = WALLS;             // left and right. OPEN: wind comes from the left and leaves on the right
    int up = WALLS;                 // bottom and top. OPEN: it slides along them freely
    double viscosity = 0.02, turbulence = 0;    // turbulence: Smagorinsky's constant
    double wind = 0;
    double push_x = 0, push_y = 0;  // an acceleration
    double lift = 0, usual = 0;     // the acceleration up for each unit of smoke above the usual
    double spread = 0, fade = 0;    // of the smoke: how it diffuses, and the part that is lost in a step
    double force_x = 0, force_y = 0;    // on what is solid inside, on average
};

// state: nine numbers for each cell, then the smoke. Returns the number of steps.
double run_flow(Flow& f, std::vector<double>& state, double steps, double budget);
// The density, both parts of the velocity, or the curl (0 to 3) in each cell. NaN in solid ones.
std::vector<double> flow_field(const Flow& f, const std::vector<double>& state, int what);
std::vector<double> flow_start(const std::vector<double>& u, const std::vector<double>& v);

// Shallow water over an uneven ground. The state has the depths, and then the flows depth*velocity both ways.
struct Water {
    std::size_t columns = 0, rows = 0;
    double dx = 1, dy = 1, gravity = 9.8, friction = 0;
    int open = 0;                   // not 0: waves leave at the edges
    std::vector<double> ground;
};

double run_water(const Water& w, std::vector<double>& state, const Run& run);

// Drops of water that keep their distance, after Macklin and Mueller's "Position based fluids".
struct Splash {
    std::size_t dimensions = 2;
    double spacing = 0.1;           // between neighbors at rest
    double stickiness = 0;          // how much neighbors move alike
    std::vector<double> gravity, box;
};

// Here the accuracy is the longest step, as a time.
double run_splash(const Splash& s, std::vector<double>& state, const Run& run);

}  // namespace ash
