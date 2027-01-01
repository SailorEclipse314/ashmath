// The steps of simulations. Numbers come and go as bytes of floats.

#include <algorithm>
#include <cmath>

#include "python.hpp"
#include "simulate.hpp"
#include "float_math.hpp"

namespace ash {
namespace {

void need(bool good) {
    if (!good) throw std::invalid_argument("the numbers of this simulation don't fit together");
}

// Checks what all of them have: a state with n bodies, and how long to go on.
void check_run(const Run& run) { need(run.duration >= 0 && std::isfinite(run.duration) && run.accuracy > 0); }

bool positive(const std::vector<double>& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return x > 0 && std::isfinite(x); });
}

PyObject* result(double time, const std::vector<double>& state) {
    Ref all(bytes_of(state));
    return Py_BuildValue("dO", time, all.get());
}

// state, dimensions, masses, fixed, G, softening, opening
Gravity gravity_from(const std::vector<double>& state, Py_ssize_t dimensions, PyObject* masses, PyObject* fixed,
                     double G, double softening, double opening) {
    Gravity g;
    g.dimensions = (std::size_t)dimensions, g.masses = from_bytes(masses), g.fixed = from_bytes(fixed);
    g.G = G, g.softening = softening, g.opening = opening;
    need((dimensions == 2 || dimensions == 3) && g.fixed.size() == g.masses.size() && !g.masses.empty() &&
         state.size() == 2 * g.masses.size() * g.dimensions);
    return g;
}

PyObject* gravity(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *masses, *fixed;
        Py_ssize_t dimensions;
        double G, softening, opening;
        Run run;
        if (!PyArg_ParseTuple(args, "OnOOdddddd", &given, &dimensions, &masses, &fixed, &G, &softening, &opening,
                              &run.duration, &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        double time = run_gravity(gravity_from(state, dimensions, masses, fixed, G, softening, opening), state, run);
        return result(time, state);
    });
}

PyObject* energy(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *masses;
        Py_ssize_t dimensions;
        double G, softening, opening;
        if (!PyArg_ParseTuple(args, "OnOddd", &given, &dimensions, &masses, &G, &softening, &opening)) return nullptr;
        std::vector<double> state = from_bytes(given);
        return PyFloat_FromDouble(gravity_energy(gravity_from(state, dimensions, masses, masses, G, softening, opening), state));
    });
}

// state, dimensions, masses, fixed, ends, lengths, stiffness, damping, drag, gravity, floor, bounce, friction
PyObject* springs(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *masses, *fixed, *ends, *lengths, *stiffness, *down;
        Py_ssize_t dimensions;
        Springs s;
        Run run;
        if (!PyArg_ParseTuple(args, "OnOOOOOddOdddddd", &given, &dimensions, &masses, &fixed, &ends, &lengths, &stiffness,
                              &s.damping, &s.drag, &down, &s.floor, &s.bounce, &s.friction,
                              &run.duration, &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        s.dimensions = (std::size_t)dimensions, s.masses = from_bytes(masses), s.fixed = from_bytes(fixed);
        s.ends = from_bytes(ends), s.lengths = from_bytes(lengths), s.stiffness = from_bytes(stiffness);
        s.gravity = from_bytes(down);
        const std::size_t n = s.masses.size();
        need((dimensions == 2 || dimensions == 3) && s.fixed.size() == n && positive(s.masses) &&
             state.size() == 2 * n * s.dimensions && s.gravity.size() == s.dimensions &&
             s.ends.size() == 2 * s.lengths.size() && s.stiffness.size() == s.lengths.size() &&
             std::all_of(s.ends.begin(), s.ends.end(), [&](double k) { return k >= 0 && k < (double)n; }));
        double time = run_springs(s, state, run);
        return result(time, state);
    });
}

// state, dimensions, masses, radii, fixed, gravity, box, how fast that moves, bounce: also the hits and the push on the walls
PyObject* balls(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *masses, *radii, *fixed, *down, *box, *moving;
        Py_ssize_t dimensions;
        Balls b;
        Run run;
        if (!PyArg_ParseTuple(args, "OnOOOOOOdddd", &given, &dimensions, &masses, &radii, &fixed, &down, &box, &moving, &b.bounce,
                              &run.duration, &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        b.dimensions = (std::size_t)dimensions, b.masses = from_bytes(masses), b.radii = from_bytes(radii);
        b.fixed = from_bytes(fixed), b.gravity = from_bytes(down), b.box = from_bytes(box), b.moving = from_bytes(moving);
        const std::size_t n = b.masses.size();
        need((dimensions == 2 || dimensions == 3) && n < 10000000 && b.radii.size() == n && b.fixed.size() == n &&
             positive(b.masses) && positive(b.radii) && state.size() == 2 * n * b.dimensions &&
             b.gravity.size() == b.dimensions && b.box.size() == 2 * b.dimensions && b.moving.size() == b.box.size());
        double time = run_balls(b, state, run);
        Ref all(bytes_of(state));
        return Py_BuildValue("dOdd", time, all.get(), b.hits, b.push);
    });
}

// state, lengths, masses, gravity, friction
PyObject* pendulums(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *lengths, *masses;
        Pendulums p;
        Run run;
        if (!PyArg_ParseTuple(args, "OOOddddd", &given, &lengths, &masses, &p.gravity, &p.friction,
                              &run.duration, &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        p.lengths = from_bytes(lengths), p.masses = from_bytes(masses);
        need(!p.lengths.empty() && p.masses.size() == p.lengths.size() && positive(p.lengths) && positive(p.masses) &&
             state.size() % (2 * p.lengths.size()) == 0);
        double time = run_pendulums(p, state, run);
        return result(time, state);
    });
}

// temperatures, columns, across, up, capacity, source, loss, outside
PyObject* heat(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *across, *up, *capacity, *source, *loss;
        Py_ssize_t columns;
        Heat h;
        Run run;
        if (!PyArg_ParseTuple(args, "OnOOOOOdddd", &given, &columns, &across, &up, &capacity, &source, &loss, &h.outside,
                              &run.duration, &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        const std::size_t n = state.size();
        need(columns > 0 && n > 0 && n % (std::size_t)columns == 0);
        h.columns = (std::size_t)columns, h.rows = n / h.columns;
        h.across = from_bytes(across), h.up = from_bytes(up), h.capacity = from_bytes(capacity);
        h.source = from_bytes(source), h.loss = from_bytes(loss);
        need(h.across.size() == n && h.up.size() == n && h.capacity.size() == n && h.source.size() == n && h.loss.size() == n);
        double time = run_heat(h, state, run);
        return result(time, state);
    });
}

// columns, solid, keeps, and the sides
Flow flow_from(Py_ssize_t columns, PyObject* solid, PyObject* keeps, int across, int up) {
    Flow f;
    f.solid = from_bytes(solid), f.keeps = from_bytes(keeps), f.across = across, f.up = up;
    need(columns > 0 && !f.solid.empty() && f.solid.size() % (std::size_t)columns == 0 && f.keeps.size() == f.solid.size() &&
         across >= 0 && across <= 2 && up >= 0 && up <= 2);
    f.columns = (std::size_t)columns, f.rows = f.solid.size() / f.columns;
    return f;
}

// state, columns, solid, keeps, across, up, (viscosity, turbulence, wind, push x, push y, lift, usual, spread, fade), steps, budget
PyObject* flow(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *solid, *keeps;
        Py_ssize_t columns;
        int across, up;
        double viscosity, turbulence, wind, px, py, lift, usual, spread, fade, steps, budget;
        if (!PyArg_ParseTuple(args, "OnOOii(ddddddddd)dd", &given, &columns, &solid, &keeps, &across, &up, &viscosity, &turbulence,
                              &wind, &px, &py, &lift, &usual, &spread, &fade, &steps, &budget))
            return nullptr;
        Flow f = flow_from(columns, solid, keeps, across, up);
        std::vector<double> state = from_bytes(given);
        need(state.size() == 10 * f.solid.size() && steps >= 0 && std::isfinite(steps) && viscosity > 0);
        f.viscosity = viscosity, f.turbulence = turbulence, f.wind = wind, f.push_x = px, f.push_y = py;
        f.lift = lift, f.usual = usual, f.spread = spread, f.fade = fade;
        double done = run_flow(f, state, steps, budget);
        Ref all(bytes_of(state));
        return Py_BuildValue("dOdd", done, all.get(), f.force_x, f.force_y);
    });
}

PyObject* flow_numbers(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *solid;
        Py_ssize_t columns;
        int what;
        if (!PyArg_ParseTuple(args, "OnOi", &given, &columns, &solid, &what)) return nullptr;
        Flow f = flow_from(columns, solid, solid, 0, 0);
        std::vector<double> state = from_bytes(given);
        need(state.size() == 10 * f.solid.size());
        return bytes_of(flow_field(f, state, what));
    });
}

PyObject* flow_begin(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *u, *v;
        if (!PyArg_ParseTuple(args, "OO", &u, &v)) return nullptr;
        std::vector<double> a = from_bytes(u), b = from_bytes(v);
        need(a.size() == b.size());
        return bytes_of(flow_start(a, b));
    });
}

// state, columns, ground, dx, dy, gravity, friction, open
PyObject* water(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *ground;
        Py_ssize_t columns;
        Water w;
        Run run;
        if (!PyArg_ParseTuple(args, "OnOddddiddd", &given, &columns, &ground, &w.dx, &w.dy, &w.gravity, &w.friction, &w.open,
                              &run.duration, &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        w.ground = from_bytes(ground);
        const std::size_t n = w.ground.size();
        need(columns > 1 && n > 0 && n % (std::size_t)columns == 0 && state.size() == 3 * n && w.dx > 0 && w.dy > 0 && w.gravity >= 0);
        w.columns = (std::size_t)columns, w.rows = n / w.columns;
        double time = run_water(w, state, run);
        return result(time, state);
    });
}

// state, dimensions, spacing, stickiness, gravity, box
PyObject* splash(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *down, *box;
        Py_ssize_t dimensions;
        Splash s;
        Run run;
        if (!PyArg_ParseTuple(args, "OnddOOddd", &given, &dimensions, &s.spacing, &s.stickiness, &down, &box, &run.duration,
                              &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        s.dimensions = (std::size_t)dimensions, s.gravity = from_bytes(down), s.box = from_bytes(box);
        need((dimensions == 2 || dimensions == 3) && !state.empty() && state.size() % (2 * s.dimensions) == 0 && s.spacing > 0 &&
             state.size() < 40000000 && s.gravity.size() == s.dimensions && s.box.size() == 2 * s.dimensions);
        double time = run_splash(s, state, run);
        return result(time, state);
    });
}

// state, columns, index, loss, sides (1: open across, 2: open up, 4: around), (step, frequency, phase, time, middle, width,
// memory), sources, strengths, delays, steps, budget
PyObject* light(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *index, *loss, *sources, *strengths, *delays;
        Py_ssize_t columns;
        int sides;
        double steps, budget;
        Light l;
        if (!PyArg_ParseTuple(args, "OnOOi(ddddddd)OOOdd", &given, &columns, &index, &loss, &sides, &l.step, &l.frequency, &l.phase,
                              &l.time, &l.middle, &l.width, &l.memory, &sources, &strengths, &delays, &steps, &budget))
            return nullptr;
        std::vector<double> state = from_bytes(given);
        l.index = from_bytes(index), l.loss = from_bytes(loss);
        l.sources = from_bytes(sources), l.strengths = from_bytes(strengths), l.delays = from_bytes(delays);
        const std::size_t n = l.index.size();
        need(columns > 2 && n > 0 && n % (std::size_t)columns == 0 && l.loss.size() == n && state.size() == 8 * n && steps >= 0 &&
             std::isfinite(steps) && l.strengths.size() == l.sources.size() && l.delays.size() == l.sources.size() &&
             std::all_of(l.sources.begin(), l.sources.end(), [&](double k) { return k >= 0 && k < (double)n; }));
        l.columns = (std::size_t)columns, l.rows = n / l.columns;
        l.open_across = sides & 1, l.open_up = sides & 2, l.around = sides & 4;
        double done = run_light(l, state, steps, budget);
        return result(done, state);
    });
}

Charges charges_from(const std::vector<double>& state, Py_ssize_t dimensions, PyObject* charges, double strength, double softening) {
    Charges c;
    c.dimensions = (std::size_t)dimensions, c.charges = from_bytes(charges), c.strength = strength, c.softening = softening;
    need((dimensions == 2 || dimensions == 3) && !c.charges.empty() && state.size() == 2 * c.charges.size() * c.dimensions);
    return c;
}

// state, dimensions, charges, masses, fixed, strength, softening, drag, electric, magnetic, box
PyObject* charged(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *charges, *masses, *fixed, *electric, *magnetic, *box;
        Py_ssize_t dimensions;
        double strength, softening, drag;
        Run run;
        if (!PyArg_ParseTuple(args, "OnOOOdddOOOddd", &given, &dimensions, &charges, &masses, &fixed, &strength, &softening, &drag,
                              &electric, &magnetic, &box, &run.duration, &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        Charges c = charges_from(state, dimensions, charges, strength, softening);
        c.masses = from_bytes(masses), c.fixed = from_bytes(fixed), c.drag = drag;
        c.electric = from_bytes(electric), c.magnetic = from_bytes(magnetic), c.box = from_bytes(box);
        const std::size_t n = c.charges.size(), d = c.dimensions;
        need(positive(c.masses) && c.masses.size() == n && c.fixed.size() == n && (c.electric.size() == d || c.electric.size() == n * d) &&
             (c.magnetic.size() == 3 || c.magnetic.size() == 3 * n) && (c.box.empty() || c.box.size() == 2 * d));
        double time = run_charges(c, state, run);
        return result(time, state);
    });
}

PyObject* charged_energy(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *charges;
        Py_ssize_t dimensions;
        double strength, softening;
        if (!PyArg_ParseTuple(args, "OnOdd", &given, &dimensions, &charges, &strength, &softening)) return nullptr;
        std::vector<double> state = from_bytes(given);
        return PyFloat_FromDouble(charges_energy(charges_from(state, dimensions, charges, strength, softening), state));
    });
}

PyObject* potential(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *charges, *points;
        Py_ssize_t dimensions;
        double strength, softening;
        if (!PyArg_ParseTuple(args, "OnOddO", &given, &dimensions, &charges, &strength, &softening, &points)) return nullptr;
        std::vector<double> state = from_bytes(given), at = from_bytes(points);
        need(at.size() % (std::size_t)std::max<Py_ssize_t>(dimensions, 1) == 0);
        return bytes_of(charges_potential(charges_from(state, dimensions, charges, strength, softening), state, at));
    });
}

// moments, masses, turning, radii, fixed, (strength, drag, field x, field y), box
Magnets magnets_from(const std::vector<double>& state, PyObject* given) {
    PyObject *moments, *masses, *turning, *radii, *fixed, *box;
    Magnets m;
    if (!PyArg_ParseTuple(given, "OOOOO(dddd)O", &moments, &masses, &turning, &radii, &fixed, &m.strength, &m.drag, &m.field_x,
                          &m.field_y, &box))
        throw PythonError();
    m.moments = from_bytes(moments), m.masses = from_bytes(masses), m.turning = from_bytes(turning), m.radii = from_bytes(radii);
    m.fixed = from_bytes(fixed), m.box = from_bytes(box);
    const std::size_t n = m.moments.size();
    need(n > 0 && state.size() == 6 * n && m.masses.size() == n && m.turning.size() == n && m.radii.size() == n && m.fixed.size() == n &&
         positive(m.masses) && positive(m.turning) && positive(m.radii) && (m.box.empty() || m.box.size() == 4));
    return m;
}

PyObject* magnets(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *what;
        Run run;
        if (!PyArg_ParseTuple(args, "OOddd", &given, &what, &run.duration, &run.accuracy, &run.budget)) return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        double time = run_magnets(magnets_from(state, what), state, run);
        return result(time, state);
    });
}

PyObject* magnetic_energy(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *what;
        if (!PyArg_ParseTuple(args, "OO", &given, &what)) return nullptr;
        std::vector<double> state = from_bytes(given);
        return PyFloat_FromDouble(magnets_energy(magnets_from(state, what), state));
    });
}

PyObject* magnetic_field(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *what, *points;
        if (!PyArg_ParseTuple(args, "OOO", &given, &what, &points)) return nullptr;
        std::vector<double> state = from_bytes(given), at = from_bytes(points);
        need(at.size() % 2 == 0);
        return bytes_of(magnets_field(magnets_from(state, what), state, at));
    });
}

PyObject* circuit(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *parts;
        Py_ssize_t nodes, branches;
        Circuit c;
        Run run;
        if (!PyArg_ParseTuple(args, "OOnnddddd", &given, &parts, &nodes, &branches, &c.start, &run.duration, &c.longest, &run.accuracy,
                              &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        c.parts = from_bytes(parts), c.nodes = (std::size_t)nodes, c.branches = (std::size_t)branches;
        const std::size_t n = c.parts.size() / Circuit::PART;
        need(nodes >= 0 && branches >= 0 && c.longest > 0 && c.parts.size() == n * Circuit::PART && state.size() == c.nodes + c.branches + 3 * n + 1);
        for (std::size_t k = 0; k < n; k++) {
            const double* p = &c.parts[k * Circuit::PART];
            for (int i = 1; i < 4; i++) need(p[i] >= -1 && p[i] < (double)(p[0] == 2 && i == 3 ? n : c.nodes));
            const bool has = p[0] == 2 || p[0] == 3 || p[0] == 8 || p[0] == 9;
            need(p[0] >= 0 && p[0] <= 9 && p[10] >= (has ? 0 : -1) && p[10] < (double)c.branches);
        }
        double time = run_circuit(c, state, run);
        return result(time, state);
    });
}

// masses, fixed, bonds, (damping, yields, breaks, gravity, drag, floor, friction, spacing, hard, loose)
Solid solid_from(const std::vector<double>& state, PyObject* given) {
    PyObject *masses, *fixed, *bonds;
    int loose;
    Solid s;
    if (!PyArg_ParseTuple(given, "OOO(dddddddddi)", &masses, &fixed, &bonds, &s.damping, &s.yields, &s.breaks, &s.gravity, &s.drag, &s.floor,
                          &s.friction, &s.spacing, &s.hard, &loose))
        throw PythonError();
    s.masses = from_bytes(masses), s.fixed = from_bytes(fixed), s.bonds = from_bytes(bonds), s.loose = loose != 0;
    const std::size_t n = s.masses.size();
    need(n > 0 && positive(s.masses) && s.fixed.size() == n && state.size() == 4 * n && s.bonds.size() % Solid::BOND == 0 && s.spacing > 0);
    for (std::size_t k = 0; k < s.bonds.size(); k++) need(k % Solid::BOND > 1 || (s.bonds[k] >= 0 && s.bonds[k] < (double)n));
    return s;
}

PyObject* solid(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *what;
        Run run;
        if (!PyArg_ParseTuple(args, "OOddd", &given, &what, &run.duration, &run.accuracy, &run.budget)) return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        Solid s = solid_from(state, what);
        double time = run_solid(s, state, run);
        Ref all(bytes_of(state)), bonds(bytes_of(s.bonds));
        return Py_BuildValue("dOO", time, all.get(), bonds.get());
    });
}

PyObject* stress(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *what;
        double density;
        if (!PyArg_ParseTuple(args, "OOd", &given, &what, &density)) return nullptr;
        std::vector<double> state = from_bytes(given);
        return bytes_of(solid_stress(solid_from(state, what), state, density));
    });
}

PyObject* cloth(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *masses, *fixed, *links, *faces, *balls;
        Cloth c;
        Run run;
        if (!PyArg_ParseTuple(args, "OOOOO(ddd)(dddddd)Oddd", &given, &masses, &fixed, &links, &faces, &c.wind[0], &c.wind[1], &c.wind[2], &c.air,
                              &c.drag, &c.gravity, &c.floor, &c.tears, &c.friction, &balls, &run.duration, &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        c.masses = from_bytes(masses), c.fixed = from_bytes(fixed), c.links = from_bytes(links), c.faces = from_bytes(faces);
        c.balls = from_bytes(balls);
        const std::size_t n = c.masses.size();
        need(positive(c.masses) && c.fixed.size() == n && state.size() == 6 * n && c.links.size() % Cloth::LINK == 0 && c.balls.size() % 7 == 0);
        for (std::size_t k = 0; k < c.links.size(); k++) need(k % Cloth::LINK > 1 || (c.links[k] >= 0 && c.links[k] < (double)n));
        for (double k : c.faces) need(k >= 0 && k < (double)n);
        double time = run_cloth(c, state, run);
        Ref all(bytes_of(state)), left(bytes_of(c.links));
        return Py_BuildValue("dOO", time, all.get(), left.get());
    });
}

// (steps in rows of 4, how many of them are still, values, outputs, groups)
bool rules_from(PyObject* args, Rules& r) {
    PyObject *steps, *values, *outputs, *groups;
    Py_ssize_t still;
    if (!PyArg_ParseTuple(args, "OnOOO", &steps, &still, &values, &outputs, &groups)) return false;
    auto places = [](const std::vector<double>& from) {
        std::vector<std::size_t> to;
        for (double v : from) {
            need(v >= 0 && v < 1e15);
            to.push_back((std::size_t)v);
        }
        return to;
    };
    const std::vector<std::size_t> rows = places(from_bytes(steps));
    need(rows.size() % 4 == 0 && still >= 0);
    r.steps.resize(rows.size() / 4), r.still = (std::size_t)still;
    for (std::size_t k = 0; k < r.steps.size(); k++) r.steps[k] = {(unsigned)rows[4 * k], rows[4 * k + 1], rows[4 * k + 2], rows[4 * k + 3]};
    r.values = from_bytes(values), r.outputs = places(from_bytes(outputs)), r.groups = places(from_bytes(groups));
    return true;
}

PyObject* rules(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *flagged, *made;
        Rules r;
        Run run;
        double time;
        if (!PyArg_ParseTuple(args, "O!dOOdddd", &PyTuple_Type, &made, &time, &given, &flagged, &run.duration, &run.accuracy, &r.first, &run.budget) ||
            !rules_from(made, r))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given), flags = from_bytes(flagged);
        need(rules_fit(r, 1 + state.size() + r.values.size()) && r.outputs.size() == state.size() + flags.size() &&
             std::is_sorted(r.groups.begin(), r.groups.end()) && (r.groups.empty() ? state.empty() : r.groups.back() == state.size()));
        long fired = -1;
        double done = 0;
        try {
            done = run_rules(r, time, state, flags, fired, run);
        } catch (const std::domain_error&) {
            done = -1;
        }
        Ref all(bytes_of(state)), marks(bytes_of(flags));
        return Py_BuildValue("dOOl", done, all.get(), marks.get(), fired);
    });
}

PyObject* values_of_rules(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *made;
        Rules r;
        double time;
        if (!PyArg_ParseTuple(args, "O!dO", &PyTuple_Type, &made, &time, &given) || !rules_from(made, r)) return nullptr;
        std::vector<double> state = from_bytes(given);
        need(rules_fit(r, 1 + state.size() + r.values.size()));
        return bytes_of(rule_values(r, time, state));
    });
}

bool good_hole(const Hole& h) {
    return h.mass > 0 && std::isfinite(h.mass) && h.spin * h.spin + h.charge * h.charge <= h.mass * h.mass * (1 + 1e-12);
}

// (mass, spin, charge), place, velocity, mass of the body
PyObject* momentum_at_hole(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *place, *velocity;
        Hole h;
        double mass;
        if (!PyArg_ParseTuple(args, "(ddd)OOd", &h.mass, &h.spin, &h.charge, &place, &velocity, &mass)) return nullptr;
        const std::vector<double> x = from_bytes(place), v = from_bytes(velocity);
        need(good_hole(h) && x.size() == 3 && v.size() == 3);
        std::vector<double> out(4);
        hole_momentum(h, x.data(), v.data(), mass, out.data());
        return bytes_of(out);
    });
}

PyObject* hole(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* given;
        Hole h;
        Run run;
        if (!PyArg_ParseTuple(args, "(ddd)Odd", &h.mass, &h.spin, &h.charge, &given, &run.duration, &run.accuracy)) return nullptr;
        std::vector<double> state = from_bytes(given);
        check_run(run);
        need(good_hole(h) && state.size() % HOLE_NUMBERS == 0);
        run_hole(h, state, run);
        return bytes_of(state);
    });
}

// (spin, inclination, distance, pixel, columns, rows, inner, outer, accuracy), first row, last row
PyObject* disk_seen(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        DiskView view;
        Py_ssize_t columns, rows, first, last;
        if (!PyArg_ParseTuple(args, "(ddddnnddd)nn", &view.spin, &view.inclination, &view.distance, &view.pixel, &columns, &rows, &view.inner,
                              &view.outer, &view.accuracy, &first, &last))
            return nullptr;
        need(columns > 0 && rows > 0 && columns <= 4000 && 0 <= first && first <= last && last <= rows && std::fabs(view.spin) <= 1 &&
             view.distance > 10 && view.pixel > 0 && view.inner >= 1 && view.accuracy > 0);
        view.columns = (std::size_t)columns, view.rows = (std::size_t)rows;
        return bytes_of(see_disk(view, (std::size_t)first, (std::size_t)last));
    });
}

// seen, spin, inner, time, spots, sky
PyObject* light_of_disk(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *seen, *spots;
        double spin, inner, time, sky;
        if (!PyArg_ParseTuple(args, "OdddOd", &seen, &spin, &inner, &time, &spots, &sky)) return nullptr;
        const std::vector<double> all = from_bytes(seen), bright = from_bytes(spots);
        need(all.size() % 4 == 0 && bright.size() % 4 == 0);
        return bytes_of(disk_light(all, spin, inner, time, bright, sky));
    });
}

// state, columns, potential, loss, speed, step, steps, budget
PyObject* quantum(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *potential, *loss;
        Py_ssize_t columns;
        Quantum q;
        Run run;
        if (!PyArg_ParseTuple(args, "OnOOdddd", &given, &columns, &potential, &loss, &q.speed, &q.step, &run.duration, &run.budget)) return nullptr;
        std::vector<double> state = from_bytes(given);
        q.potential = from_bytes(potential), q.loss = from_bytes(loss);
        const std::size_t n = q.potential.size();
        need(columns > 0 && n > 0 && n % (std::size_t)columns == 0 && q.loss.size() == n && state.size() == 2 * n && q.speed > 0 &&
             std::isfinite(q.step) && run.duration >= 0 && std::isfinite(run.duration));
        q.columns = (std::size_t)columns;
        return result(run_quantum(q, state, run), state);
    });
}

PyObject* atoms(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *box;
        Py_ssize_t dimensions, held;
        Atoms a;
        Run run;
        if (!PyArg_ParseTuple(args, "OnOdddnddd", &given, &dimensions, &box, &a.gravity, &a.temperature, &a.bath, &held, &run.duration,
                              &run.accuracy, &run.budget))
            return nullptr;
        check_run(run);
        std::vector<double> state = from_bytes(given);
        a.dimensions = (std::size_t)dimensions, a.box = from_bytes(box), a.held = held;
        need((dimensions == 2 || dimensions == 3) && !state.empty() && state.size() % (2 * a.dimensions) == 0 && a.box.size() == 2 * a.dimensions);
        double time = run_atoms(a, state, run);
        return result(time, state);
    });
}

PyObject* around(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* given;
        Py_ssize_t dimensions;
        if (!PyArg_ParseTuple(args, "On", &given, &dimensions)) return nullptr;
        std::vector<double> state = from_bytes(given);
        need((dimensions == 2 || dimensions == 3) && !state.empty() && state.size() % (2 * (std::size_t)dimensions) == 0);
        return bytes_of(atoms_around(state, (std::size_t)dimensions));
    });
}

// Places of corners, and three numbers of corners for each triangle, all as bytes of floats, and a center and a scale for
// each dimension: the vertices with their normals, for the page of a plot.
PyObject* shown_mesh(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *triangles, *centers, *scales;
        if (!PyArg_ParseTuple(args, "OOOO", &given, &triangles, &centers, &scales)) return nullptr;
        std::vector<double> x = from_bytes(given), faces = from_bytes(triangles), center = doubles(centers), scale = doubles(scales);
        need(x.size() % 3 == 0 && faces.size() % 3 == 0 && center.size() == 3 && scale.size() == 3);
        std::vector<double> normals(x.size());
        for (std::size_t k = 0; k < faces.size(); k += 3) {
            for (int c = 0; c < 3; c++) need(faces[k + c] >= 0 && faces[k + c] < (double)(x.size() / 3));
            const std::size_t p[3] = {3 * (std::size_t)faces[k], 3 * (std::size_t)faces[k + 1], 3 * (std::size_t)faces[k + 2]};
            double a[3], b[3];
            for (int d = 0; d < 3; d++) a[d] = x[p[1] + d] - x[p[0] + d], b[d] = x[p[2] + d] - x[p[0] + d];
            for (std::size_t q : p)
                for (int d = 0; d < 3; d++) normals[q + d] += a[(d + 1) % 3] * b[(d + 2) % 3] - a[(d + 2) % 3] * b[(d + 1) % 3];
        }
        std::vector<float> out(2 * x.size());
        for (std::size_t i = 0; i < x.size(); i += 3) {
            const double size = std::max(1e-300, flt::hypot(flt::hypot(normals[i], normals[i + 1]), normals[i + 2]));
            for (int d = 0; d < 3; d++) {
                out[2 * i + d] = (float)((x[i + d] - center[d]) * scale[d]);
                out[2 * i + 3 + d] = (float)(normals[i + d] / size * scale[2] / scale[d]);
            }
        }
        return bytes_of(out);
    });
}

// Heights in a grid, row by row, from where to where it goes, and a center and a scale for each dimension: the
// vertices of the surface with their normals, for the page of a plot.
PyObject* shown_surface(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *centers, *scales;
        Py_ssize_t columns;
        double x0, x1, y0, y1;
        if (!PyArg_ParseTuple(args, "On(dddd)OO", &given, &columns, &x0, &x1, &y0, &y1, &centers, &scales)) return nullptr;
        std::vector<double> z = from_bytes(given), center = doubles(centers), scale = doubles(scales);
        need(columns > 1 && z.size() % (std::size_t)columns == 0 && center.size() == 3 && scale.size() == 3);
        const std::size_t nx = (std::size_t)columns, ny = z.size() / nx;
        need(ny > 1);
        const double dx = (x1 - x0) / (double)(nx - 1), dy = (y1 - y0) / (double)(ny - 1);
        std::vector<float> out(6 * z.size());
        for (std::size_t j = 0, i = 0; j < ny; j++)
            for (std::size_t c = 0; c < nx; c++, i++) {
                const std::size_t l = c ? i - 1 : i, r = c + 1 < nx ? i + 1 : i, d = j ? i - nx : i, u = j + 1 < ny ? i + nx : i;
                float* p = &out[6 * i];
                p[0] = (float)((x0 + (double)c * dx - center[0]) * scale[0]), p[1] = (float)((y0 + (double)j * dy - center[1]) * scale[1]);
                p[2] = (float)((z[i] - center[2]) * scale[2]);
                p[3] = (float)(-(z[r] - z[l]) / ((double)(r - l) * dx) * scale[2] / scale[0]);
                p[4] = (float)(-(z[u] - z[d]) / ((double)((u - d) / nx) * dy) * scale[2] / scale[1]), p[5] = 1;
            }
        return bytes_of(out);
    });
}

// Places as bytes of floats, and a center and a scale for each dimension: (place - center)*scale as
// bytes of 32-bit floats, for the page of a plot.
PyObject* shown_places(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *given, *centers, *scales;
        if (!PyArg_ParseTuple(args, "OOO", &given, &centers, &scales)) return nullptr;
        std::vector<double> places = from_bytes(given), center = doubles(centers), scale = doubles(scales);
        need(!center.empty() && center.size() == scale.size() && places.size() % center.size() == 0);
        std::vector<float> out(places.size());
        for (std::size_t i = 0; i < places.size(); i++) {
            const std::size_t d = i % center.size();
            const double v = (places[i] - center[d]) * scale[d];
            out[i] = v != v ? NAN : (float)std::max(-1e6, std::min(1e6, v));
        }
        return bytes_of(out);
    });
}

PyMethodDef methods[] = {
    {"run_gravity", gravity, METH_VARARGS, "(time, state) of bodies that attract each other."},
    {"gravity_energy", energy, METH_VARARGS, "Their potential energy."},
    {"run_springs", springs, METH_VARARGS, "(time, state) of bodies on springs."},
    {"run_balls", balls, METH_VARARGS, "(time, state, hits, push on the walls) of balls that bounce."},
    {"run_pendulums", pendulums, METH_VARARGS, "(time, state) of pendulums."},
    {"run_heat", heat, METH_VARARGS, "(time, temperatures) of cells that exchange heat."},
    {"run_flow", flow, METH_VARARGS, "(steps, state, force x, force y) of a flow in cells."},
    {"flow_field", flow_numbers, METH_VARARGS, "The density, a part of the velocity or the curl of a flow."},
    {"flow_start", flow_begin, METH_VARARGS, "The state of a flow with these velocities."},
    {"run_water", water, METH_VARARGS, "(time, state) of shallow water."},
    {"run_splash", splash, METH_VARARGS, "(time, state) of drops."},
    {"run_light", light, METH_VARARGS, "(steps, state) of light in a plane."},
    {"run_charges", charged, METH_VARARGS, "(time, state) of charges."},
    {"charges_energy", charged_energy, METH_VARARGS, "The energy of the forces between charges."},
    {"charges_potential", potential, METH_VARARGS, "The potential of charges at some points."},
    {"run_magnets", magnets, METH_VARARGS, "(time, state) of magnets in a plane."},
    {"magnets_energy", magnetic_energy, METH_VARARGS, "The energy of magnets."},
    {"magnets_field", magnetic_field, METH_VARARGS, "The field of magnets at some points."},
    {"run_circuit", circuit, METH_VARARGS, "(time, state) of a circuit."},
    {"run_solid", solid, METH_VARARGS, "(time, state, bonds) of a flat solid."},
    {"solid_stress", stress, METH_VARARGS, "The stress in a flat solid."},
    {"run_cloth", cloth, METH_VARARGS, "(time, state, links) of cloth."},
    {"run_atoms", atoms, METH_VARARGS, "(time, state) of atoms."},
    {"atoms_around", around, METH_VARARGS, "What is around each atom."},
    {"run_rules", rules, METH_VARARGS, "(time, state, flags, event) of equations. The time is below 0 if they can't go on."},
    {"rule_values", values_of_rules, METH_VARARGS, "What equations give at one moment."},
    {"hole_momentum", momentum_at_hole, METH_VARARGS, "The momentum and energy of something near a black hole."},
    {"run_hole", hole, METH_VARARGS, "The state of bodies and light around a black hole."},
    {"see_disk", disk_seen, METH_VARARGS, "Where the light in a picture of a black hole comes from."},
    {"disk_light", light_of_disk, METH_VARARGS, "How bright each pixel of that picture is."},
    {"run_quantum", quantum, METH_VARARGS, "(steps, state) of a quantum wave."},
    {"shown_mesh", shown_mesh, METH_VARARGS, "The vertices of a mesh as a plot's page gets them."},
    {"shown_surface", shown_surface, METH_VARARGS, "The vertices of a surface as a plot's page gets them."},
    {"shown_places", shown_places, METH_VARARGS, "Places as a plot's page gets them."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_simulations(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
