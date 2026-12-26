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

// Light in a plane, by the method of Yee. The electric field points out of the plane. The speed of light in empty space is
// 1, lengths are in cells, and each step takes `step`.
struct Light {
    std::size_t columns = 0, rows = 0;
    std::vector<double> index;      // of refraction, 0 for a mirror
    std::vector<double> loss;       // conductivity
    bool open_across = true, open_up = true, around = false;    // around: the top goes on at the bottom
    double step = 0.7, frequency = 0.3, phase = 0;              // the angle of the waves for each unit of time, and now
    double time = 0, middle = 0, width = 0;                     // of a pulse. width 0: waves that go on
    double memory = 0;              // the part of the average brightness that is kept in a step
    std::vector<double> sources, strengths, delays;             // cells, and how strong and late the waves start there
    enum { EDGE = 12 };             // so many cells take up the light at open sides
};

// state: the electric field, both parts of the magnetic one, four helpers for the edges, and the average of the square of
// the electric field, each with a number for each cell. Returns the number of steps.
double run_light(Light& l, std::vector<double>& state, double steps, double budget);

// Charges that act on each other and are in electric and magnetic fields.
struct Charges {
    std::size_t dimensions = 2;
    std::vector<double> charges, masses, fixed;
    double strength = 1, softening = 0, drag = 0;
    std::vector<double> electric;   // for each body, or for all
    std::vector<double> magnetic;   // three parts for each body, or for all
    std::vector<double> box;        // empty without walls
};

double run_charges(const Charges& c, std::vector<double>& state, const Run& run);
double charges_energy(const Charges& c, const std::vector<double>& state);      // of the forces between them
// The potential at points in the plane, each with `dimensions` numbers.
std::vector<double> charges_potential(const Charges& c, const std::vector<double>& state, const std::vector<double>& points);

// Magnets in a plane that turn and move. The state has x, y and the angle of each, and then how fast these change.
struct Magnets {
    std::vector<double> moments, masses, turning, radii, fixed;     // fixed: 1 stays in its place, 2 doesn't turn either
    double strength = 1, drag = 0, field_x = 0, field_y = 0;
    std::vector<double> box;
};

double run_magnets(const Magnets& m, std::vector<double>& state, const Run& run);
double magnets_energy(const Magnets& m, const std::vector<double>& state);
// Both parts of the field at points in the plane.
std::vector<double> magnets_field(const Magnets& m, const std::vector<double>& state, const std::vector<double>& points);

// A circuit. Each part has PART numbers: its kind, three nodes (-1 is the one at 0 volts), six values, and which branch
// has its current, or -1. The kinds are in _Circuit in kernels.py too:
//   0 resistor (resistance)         1 capacitor (capacitance)      2 coil (inductance, shared inductance; third node: the other coil)
//   3 voltage source and 4 current source (middle, size, frequency, phase in turns, shape, resistance)
//   5 diode (small current, voltage, where it breaks through)     6 transistor (sign, small current, both gains)
//   7 field effect transistor (sign, strength, where it starts)   8 amplifier (how quick, most per second, highest voltage)
//   9 switch (closed)
struct Circuit {
    enum { PART = 11 };
    std::vector<double> parts;
    std::size_t nodes = 0, branches = 0;
    double start = 0, longest = 0;  // the time now, and the longest step
};

// state: the voltages of all nodes, the currents of all branches, what each part keeps, two currents for each part, and the
// length of the last step. The accuracy is that of one step.
double run_circuit(const Circuit& c, std::vector<double>& state, const Run& run);

// A flat solid: points in a plane that are joined by bonds. The state has the places and then the velocities.
struct Solid {
    enum { BOND = 5 };              // its two points, the length at rest now, that at the start, and the stiffness, 0 once it broke
    std::vector<double> masses, fixed, bonds;
    double damping = 0;             // how much bonds resist, for their stiffness: a time
    double yields = 0, breaks = 0;  // how far they stretch, as a part of their length, until they stay longer, and until they break
    double gravity = 0, drag = 0, floor = 0, friction = 0;
    double spacing = 1;             // points that aren't joined push each other apart when they are closer than 0.9 of this
    double hard = 0;                // how much, at least
    bool loose = false;             // are there parts that aren't joined from the start?
};

double run_solid(Solid& s, std::vector<double>& state, const Run& run);
// The strongest pull at each point, or push if that is below 0.
std::vector<double> solid_stress(const Solid& s, const std::vector<double>& state, double density);

// Cloth in space: points that are joined by links, after Macklin, Mueller and Chentanez, "XPBD", with many short steps.
struct Cloth {
    enum { LINK = 5 };              // its two points, the length (below 0 once it tore), how soft it is, and 1 if it can tear
    std::vector<double> masses, fixed, links, faces;        // faces: the points of each triangle
    double wind[3] = {0, 0, 0}, air = 0;                    // air: its density
    double drag = 0, gravity = 0, floor = 0, tears = 0, friction = 0;
    std::vector<double> balls;      // the middle, the radius and the velocity of each
};

// Here the accuracy is the longest step, as a time.
double run_cloth(Cloth& c, std::vector<double>& state, const Run& run);

// Atoms with the forces of Lennard and Jones. All masses, sizes and energies are 1.
struct Atoms {
    std::size_t dimensions = 2;
    double gravity = 0, temperature = 0, bath = 0;          // bath: how fast they get the temperature
    std::ptrdiff_t held = -1;       // one that keeps its velocity
    std::vector<double> box;
};

// Here the accuracy is the longest step, as a time.
double run_atoms(const Atoms& a, std::vector<double>& state, const Run& run);
// For each atom its energy, how many are next to it, and the sum of exp(6i*angle) for those.
std::vector<double> atoms_around(const std::vector<double>& state, std::size_t dimensions);

// The equations of a user as small steps on numbers. The inputs are the time, the state and the values. Each step takes some of
// what is there already, and its result comes after them.
struct RuleStep {
    unsigned op = 0;
    std::size_t a = 0, b = 0, c = 0;
};

struct Rules {
    std::vector<RuleStep> steps;
    std::size_t still = 0;              // so many of them only need the values, and come first
    std::vector<double> values;
    std::vector<std::size_t> outputs;   // where the slope of each number of the state is, and then what each event looks at
    std::vector<std::size_t> groups;    // where each kind of number ends in the state
    double first = 0;                   // how long the first step is, or 0
};

bool rules_fit(const Rules& r, std::size_t inputs);
// All outputs at a moment.
std::vector<double> rule_values(const Rules& r, double time, const std::vector<double>& state);
// It stops when an event happens, which is when its number gets below 0. The flags say for each event: 0 if its number isn't below 0,
// 1 if it is and has happened, and 2 if it was from the start. Throws std::domain_error if it can't go on.
double run_rules(const Rules& r, double time, std::vector<double>& state, std::vector<double>& flags, long& fired, const Run& run);

// A black hole, in units where G = c = 1. The spin is a length up to the mass, and so is the charge.
struct Hole {
    double mass = 1, spin = 0, charge = 0;
};

constexpr std::size_t HOLE_NUMBERS = 10;    // of each body: place, momentum, its clock, its mass, its energy, and is it gone?

// The momentum and the energy of something at x that moves with v, for one who hovers there without angular momentum.
void hole_momentum(const Hole& h, const double* x, const double* v, double mass, double* out);
void run_hole(const Hole& h, std::vector<double>& state, const Run& run);

// A disk around a black hole of mass 1, seen from far away.
struct DiskView {
    double spin = 0, inclination = 0, distance = 100;
    double pixel = 0.1;                     // how wide one is at the hole
    std::size_t columns = 0, rows = 0;
    double inner = 6, outer = 20, accuracy = 1e-6;
};

// For each pixel of some rows where its light comes from: r, phi, how much its frequency changes, and how long it takes.
// r is 0 for the hole and -1 for the sky.
std::vector<double> see_disk(const DiskView& view, std::size_t first, std::size_t last);
std::vector<double> disk_light(const std::vector<double>& seen, double spin, double inner, double time, const std::vector<double>& spots, double sky);

// A quantum wave on a line or in a plane. The state has all real parts, and then the imaginary ones.
struct Quantum {
    std::size_t columns = 0;
    std::vector<double> potential;          // how fast it turns the wave, infinite in a wall
    std::vector<double> loss;               // how fast the wave gets weaker
    double speed = 0;                       // hbar/(2*m*h**2), with the size h of a cell
    double step = 0;                        // the time of a step
};

// Here the duration and the result are counted in steps.
double run_quantum(const Quantum& q, std::vector<double>& state, const Run& run);

}  // namespace ash
