// The steps of simulations. Numbers come and go as bytes of floats.

#include <algorithm>
#include <cmath>

#include "python.hpp"
#include "simulate.hpp"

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
    {"shown_places", shown_places, METH_VARARGS, "Places as a plot's page gets them."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_simulations(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
