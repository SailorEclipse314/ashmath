// The Python type Drawer: works out the points and triangles of a plot.

#include <algorithm>
#include <cstring>
#include <memory>

#include "copies.hpp"
#include "deep.hpp"
#include "fractal.hpp"
#include "pde.hpp"
#include "plot.hpp"
#include "python.hpp"

namespace ash {
namespace {

struct Object {
    PyObject_HEAD
    FloatFormula* formula;    // either a formula that runs in C++
    Table* table;             // or data on a grid
    PyObject* function;       // or a Python function, from bytes of floats to bytes of floats
    std::size_t outputs;      // of the function
};

PyTypeObject* drawer_type = nullptr;

Object& object(PyObject* o) { return *reinterpret_cast<Object*>(o); }

std::size_t index(PyObject* o) {
    std::size_t n = PyLong_AsSize_t(o);
    if (PyErr_Occurred()) throw PythonError();
    return n;
}

std::string text(PyObject* o) {
    if (!PyUnicode_Check(o)) wrong_type("needs a string");
    Ref bytes(PyUnicode_AsUTF8String(o));
    return PyBytes_AsString(bytes.get());
}

std::vector<double> doubles(PyObject* list) {
    Ref tuple(PySequence_Tuple(list));
    std::vector<double> r;
    for (Py_ssize_t i = 0; i < PyTuple_Size(tuple.get()); i++)
        r.push_back(PyFloat_AsDouble(PyTuple_GetItem(tuple.get(), i)));
    if (PyErr_Occurred()) throw PythonError();
    return r;
}

template <class T>
PyObject* bytes_of(const std::vector<T>& items) {
    return check(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(items.data()),
                                           (Py_ssize_t)(items.size() * sizeof(T))));
}

std::vector<double> from_bytes(PyObject* o) {
    char* data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(o, &data, &size)) throw PythonError();
    if ((std::size_t)size % sizeof(double)) throw std::invalid_argument("needs bytes of floats");
    std::vector<double> r((std::size_t)size / sizeof(double));
    if (size) std::memcpy(r.data(), data, (std::size_t)size);
    return r;
}

// A step is (kind, a, b, extra). extra is the value of a constant, or a whole number.
FloatStep step_from(PyObject* o) {
    if (!PyTuple_Check(o) || PyTuple_Size(o) != 4) wrong_type("a step is a tuple of 4");
    PyObject *a = PyTuple_GetItem(o, 1), *b = PyTuple_GetItem(o, 2),
             *extra = PyTuple_GetItem(o, 3);
    FloatStep s;
    s.kind = float_step_kind(text(PyTuple_GetItem(o, 0)));
    if (a != Py_None) s.a = index(a);
    if (b != Py_None) s.b = index(b);
    if (s.kind == FloatStep::constant)
        s.value = {PyComplex_RealAsDouble(extra), PyComplex_ImagAsDouble(extra)};
    else if (extra != Py_None)
        s.n = PyLong_AsLongLong(extra);
    if (PyErr_Occurred()) throw PythonError();
    return s;
}

PyObject* create(PyTypeObject* type, PyObject* args, PyObject*) {
    return guard([&]() -> PyObject* {
        PyObject *work, *outputs, *variables;    // steps or a function; which steps or how many
        if (!PyArg_ParseTuple(args, "OOO:Drawer", &work, &outputs, &variables)) return nullptr;
        std::unique_ptr<FloatFormula> formula;
        std::size_t count = 0;
        if (PyCallable_Check(work)) {
            count = index(outputs);
        } else {
            Ref all(PySequence_Tuple(work)), out(PySequence_Tuple(outputs));
            std::vector<FloatStep> steps;
            for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++)
                steps.push_back(step_from(PyTuple_GetItem(all.get(), i)));
            std::vector<std::size_t> ends;
            for (Py_ssize_t i = 0; i < PyTuple_Size(out.get()); i++)
                ends.push_back(index(PyTuple_GetItem(out.get(), i)));
            count = ends.size();
            formula = std::make_unique<FloatFormula>(std::move(steps), std::move(ends),
                                                     index(variables));
        }
        Ref o(PyType_GenericAlloc(type, 0));
        Object& made = object(o.get());
        made.outputs = count;
        made.function = nullptr;
        made.table = nullptr;
        if (formula) {
            made.formula = formula.release();
        } else {
            Py_INCREF(work);
            made.function = work;
        }
        return o.release();
    });
}

void destroy(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    delete object(self).formula;
    delete object(self).table;
    Py_XDECREF(object(self).function);
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

// The function of the object, where more has the values of its last variables.
Points points_of(PyObject* self, std::size_t inputs, std::vector<double> more) {
    Object& o = object(self);
    if (o.table) {
        if (inputs != o.table->inputs) wrong_type("wrong number of values for data on a grid");
        const Table* table = o.table;
        return [table](std::size_t count, const double* in, double* out) { (*table)(count, in, out); };
    }
    if (o.formula) {
        if (o.formula->variables() != inputs + more.size())
            wrong_type("wrong number of values for this formula");
        const FloatFormula* f = o.formula;
        return [f, more = std::move(more)](std::size_t count, const double* in, double* out) {
            (*f)(count, in, more, out);
        };
    }
    PyObject* f = o.function;
    std::size_t outputs = o.outputs;
    return [=](std::size_t count, const double* in, double* out) {
        Ref given(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(in),
                                            (Py_ssize_t)(count * inputs * sizeof(double))));
        Ref answer(PyObject_CallFunctionObjArgs(f, given.get(), nullptr));
        std::vector<double> values = from_bytes(answer.get());
        if (values.size() != count * outputs) wrong_type("wrong number of values from a function");
        std::copy(values.begin(), values.end(), out);
    };
}

// None, or for each axis None or (Drawer, more, low, high).
std::vector<std::optional<Axis>> axes_from(PyObject* o) {
    std::vector<std::optional<Axis>> axes;
    if (o == Py_None) return axes;
    Ref all(PySequence_Tuple(o));
    for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) {
        PyObject* one = PyTuple_GetItem(all.get(), i);
        axes.emplace_back();
        if (one == Py_None) continue;
        if (!PyTuple_Check(one) || PyTuple_Size(one) != 4 ||
            Py_TYPE(PyTuple_GetItem(one, 0)) != drawer_type)
            wrong_type("an axis is a tuple of 4");
        double low = PyFloat_AsDouble(PyTuple_GetItem(one, 2)),
               high = PyFloat_AsDouble(PyTuple_GetItem(one, 3));
        if (PyErr_Occurred()) throw PythonError();
        axes.back() = Axis{points_of(PyTuple_GetItem(one, 0), 1, doubles(PyTuple_GetItem(one, 1))),
                           low, high};
    }
    return axes;
}

// The function on scaled axes. The first `shown` inputs are places on the axes, and so are
// all outputs if `places`.
Points scaled(PyObject* self, std::size_t inputs, PyObject* more, PyObject* axes, std::size_t shown,
              bool places) {
    return on_axes(points_of(self, inputs, doubles(more)), axes_from(axes), inputs, shown,
                   object(self).outputs, places);
}

template <std::size_t N>
std::array<double, N> numbers(PyObject* o) {
    std::vector<double> given = doubles(o);
    if (given.size() != N) throw std::invalid_argument("wrong number of values");
    std::array<double, N> r;
    std::copy(given.begin(), given.end(), r.begin());
    return r;
}

View view_from(PyObject* center, PyObject* scale, PyObject* limit) {
    std::vector<double> c = doubles(center), s = doubles(scale), l = doubles(limit);
    if ((c.size() != 2 && c.size() != 3) || s.size() != c.size() || l.size() != c.size())
        throw std::invalid_argument("a view needs 2 or 3 dimensions");
    View view;
    view.dimensions = c.size();
    std::copy(c.begin(), c.end(), view.center.begin());
    std::copy(s.begin(), s.end(), view.scale.begin());
    std::copy(l.begin(), l.end(), view.limit.begin());
    return view;
}

// The columns, rows, range, smooth and values of data, as a new Drawer.
PyObject* table(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        Py_ssize_t columns, rows;
        PyObject *range, *data;
        int smooth, graph = 0;
        Py_ssize_t inputs = 2;
        if (!PyArg_ParseTuple(args, "nnOpO|np", &columns, &rows, &range, &smooth, &data, &inputs,
                              &graph))
            return nullptr;
        auto made = std::make_unique<Table>();
        made->values = from_bytes(data);
        if (columns < 1 || rows < 1 || made->values.size() != (std::size_t)columns * (std::size_t)rows)
            throw std::invalid_argument("wrong number of values");
        made->columns = (std::size_t)columns;
        made->rows = (std::size_t)rows;
        made->range = numbers<4>(range);
        made->smooth = smooth != 0;
        made->graph = graph != 0;
        made->inputs = inputs == 1 ? 1 : 2;
        Ref o(PyType_GenericAlloc(drawer_type, 0));
        object(o.get()).outputs = made->graph ? made->inputs + 1 : 1;
        object(o.get()).table = made.release();
        return o.release();
    });
}

PyObject* values(PyObject* self, PyObject* args) {   // inputs as bytes, how many each, more,
    return guard([&]() -> PyObject* {                // axes, how many of the inputs are shown, places
        PyObject *given, *more, *axes = Py_None;
        Py_ssize_t inputs, shown = 0;
        int places = 0;
        if (!PyArg_ParseTuple(args, "OnO|Onp", &given, &inputs, &more, &axes, &shown, &places))
            return nullptr;
        std::vector<double> in = from_bytes(given);
        if (inputs < 1 || shown < 0 || shown > inputs || in.size() % (std::size_t)inputs)
            throw std::invalid_argument("wrong number of inputs");
        std::size_t count = in.size() / (std::size_t)inputs;
        std::vector<double> out(count * object(self).outputs);
        scaled(self, (std::size_t)inputs, more, axes, (std::size_t)shown, places != 0)(
            count, in.data(), out.data());
        return bytes_of(out);
    });
}

PyObject* inverse(PyObject*, PyObject* args) {   // an axis and a place on it: the number there
    return guard([&]() -> PyObject* {
        PyObject* axis;
        double shown;
        if (!PyArg_ParseTuple(args, "Od", &axis, &shown)) return nullptr;
        Ref one(PyTuple_Pack(1, axis));
        auto axes = axes_from(one.get());
        return PyFloat_FromDouble(axes[0] ? axes[0]->inverse(shown) : shown);
    });
}

// a, b, count, most, more, axes, graph, center, scale, limit: (points, the t beside each jump)
PyObject* curve(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        double a, b;
        Py_ssize_t count, most;
        PyObject *more, *axes, *center, *scale, *limit;
        int graph;
        if (!PyArg_ParseTuple(args, "ddnnOOpOOO", &a, &b, &count, &most, &more, &axes, &graph,
                              &center, &scale, &limit))
            return nullptr;
        View view = view_from(center, scale, limit);
        if (object(self).outputs != view.dimensions)
            throw std::invalid_argument("the points have the wrong number of coordinates");
        std::vector<double> breaks;
        Ref points(bytes_of(curve_points(scaled(self, 1, more, axes, graph ? 1 : 0, true), a, b,
                                         (std::size_t)std::max<Py_ssize_t>(count, 0), view,
                                         (std::size_t)std::max<Py_ssize_t>(most, 0), &breaks)));
        Ref jumps(bytes_of(breaks));
        return PyTuple_Pack(2, points.get(), jumps.get());
    });
}

// timed, unknowns, start, time, from, to, accuracy, most, more: (steps, from, to, tired)
PyObject* run_solve(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        int timed;
        Py_ssize_t most;
        PyObject *start, *more;
        double time, from, to, accuracy;
        if (!PyArg_ParseTuple(args, "pOddddnO", &timed, &start, &time, &from, &to, &accuracy, &most,
                              &more))
            return nullptr;
        if (!(from <= time && time <= to && accuracy > 0) || most < 1)
            throw std::invalid_argument("wrong times");
        std::vector<double> values = doubles(start);
        Solution s = solve(points_of(self, values.size() + (timed ? 1 : 0), doubles(more)), timed != 0,
                           object(self).outputs, values, time, from, to, accuracy, (std::size_t)most);
        Ref steps(bytes_of(s.steps));
        return Py_BuildValue("Oddi", steps.get(), s.from, s.to, (int)s.tired);
    });
}

// Which numbers of a solution are the coordinates: -1 for the time, or a value.
struct Shown {
    Solution solution;
    std::vector<long> which;

    void operator()(std::size_t count, const double* in, double* out) const {
        std::vector<double> all(solution.values);
        for (std::size_t k = 0; k < count; k++) {
            solution.at(in[k], all.data());
            for (std::size_t d = 0; d < which.size(); d++)
                out[k * which.size() + d] = which[d] < 0 ? in[k] : all[(std::size_t)which[d]];
        }
    }
};

Shown shown_from(PyObject* steps, Py_ssize_t values, double from, double to, PyObject* which) {
    Shown s;
    s.solution.steps = from_bytes(steps);
    s.solution.values = (std::size_t)std::max<Py_ssize_t>(values, 0);
    s.solution.from = from, s.solution.to = to;
    for (double w : doubles(which)) s.which.push_back((long)w);
    for (long w : s.which)
        if (w < -1 || w >= (long)values) throw std::invalid_argument("wrong value");
    if (values < 1 || s.solution.steps.size() % s.solution.width())
        throw std::invalid_argument("wrong solution");
    return s;
}

// steps, values, from, to, which, a, b, count, most, axes, center, scale, limit
PyObject* path(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *steps, *which, *axes, *center, *scale, *limit;
        Py_ssize_t values, count, most;
        double from, to, a, b;
        if (!PyArg_ParseTuple(args, "OnddOddnnOOOO", &steps, &values, &from, &to, &which, &a, &b,
                              &count, &most, &axes, &center, &scale, &limit))
            return nullptr;
        View view = view_from(center, scale, limit);
        auto s = std::make_shared<Shown>(shown_from(steps, values, from, to, which));
        if (s->which.size() != view.dimensions || count < 1 || most < 1)
            throw std::invalid_argument("wrong numbers for a path");
        Points f = [s](std::size_t n, const double* in, double* out) { (*s)(n, in, out); };
        return bytes_of(curve_points(on_axes(f, axes_from(axes), 1, 0, view.dimensions, true), a, b,
                                     (std::size_t)count, view, (std::size_t)most));
    });
}

// steps, values, from, to, which, times as bytes: the coordinates at those times
PyObject* states(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *steps, *which, *times;
        Py_ssize_t values;
        double from, to;
        if (!PyArg_ParseTuple(args, "OnddOO", &steps, &values, &from, &to, &which, &times)) return nullptr;
        Shown s = shown_from(steps, values, from, to, which);
        std::vector<double> in = from_bytes(times), out(in.size() * s.which.size());
        s(in.size(), in.data(), out.data());
        return bytes_of(out);
    });
}

// range, columns, rows, mesh, graph, more, axes, center, scale, limit
PyObject* surface(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *range, *more, *axes, *center, *scale, *limit;
        Py_ssize_t columns, rows, mesh;
        int graph;
        if (!PyArg_ParseTuple(args, "OnnnpOOOOO", &range, &columns, &rows, &mesh, &graph, &more, &axes,
                              &center, &scale, &limit))
            return nullptr;
        View view = view_from(center, scale, limit);
        if (columns < 1 || rows < 1 || mesh < 0 || columns > 5000 || rows > 5000)
            throw std::invalid_argument("wrong numbers for a surface");
        if (object(self).outputs != 3)
            throw std::invalid_argument("the points have the wrong number of coordinates");
        Triangles t = surface_triangles(scaled(self, 2, more, axes, graph ? 2 : 0, true),
                                        numbers<4>(range), (std::size_t)columns, (std::size_t)rows,
                                        (std::size_t)mesh, graph != 0, view);
        Ref vertices(bytes_of(t.vertices)), corners(bytes_of(t.corners)), lines(bytes_of(t.lines)),
            inputs(bytes_of(t.inputs));
        return PyTuple_Pack(4, vertices.get(), corners.get(), lines.get(), inputs.get());
    });
}

void need_a_number(PyObject* self) {
    if (object(self).outputs != 1) throw std::invalid_argument("the function must give a number");
}

// range, columns, rows, levels, touching, more, axes, center, scale, limit
PyObject* run_level_curves(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *range, *levels, *more, *axes, *center, *scale, *limit;
        Py_ssize_t columns, rows;
        int touching;
        if (!PyArg_ParseTuple(args, "OnnOpOOOOO", &range, &columns, &rows, &levels, &touching, &more,
                              &axes, &center, &scale, &limit))
            return nullptr;
        need_a_number(self);
        if (columns < 1 || rows < 1 || columns > 5000 || rows > 5000)
            throw std::invalid_argument("wrong size of the grid");
        auto all = level_curves(scaled(self, 2, more, axes, 2, false), numbers<4>(range),
                                (std::size_t)columns, (std::size_t)rows, doubles(levels),
                                touching != 0, view_from(center, scale, limit));
        return list_of(all, [](std::vector<float>& points) { return bytes_of(points); });
    });
}

// range, cells, levels, more, axes, center, scale, limit: (vertices, triangles, level of each vertex)
PyObject* run_level_surfaces(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *range, *levels, *more, *axes, *center, *scale, *limit;
        Py_ssize_t cells;
        if (!PyArg_ParseTuple(args, "OnOOOOOO", &range, &cells, &levels, &more, &axes, &center,
                              &scale, &limit))
            return nullptr;
        need_a_number(self);
        Triangles t = level_surfaces(scaled(self, 3, more, axes, 3, false), numbers<6>(range),
                                     (std::size_t)std::max<Py_ssize_t>(cells, 0), doubles(levels),
                                     view_from(center, scale, limit));
        Ref vertices(bytes_of(t.vertices)), corners(bytes_of(t.corners)), heights(bytes_of(t.levels));
        return PyTuple_Pack(3, vertices.get(), corners.get(), heights.get());
    });
}

PyObject* grid(PyObject* self, PyObject* args) {   // range, how many each way, more, axes
    return guard([&]() -> PyObject* {
        PyObject *range, *counts, *more, *axes;
        if (!PyArg_ParseTuple(args, "OOOO", &range, &counts, &more, &axes)) return nullptr;
        std::vector<double> r = doubles(range);
        std::vector<std::size_t> n;
        double total = 1;
        for (double c : doubles(counts)) {
            if (!(c >= 1 && (total *= c) <= 2e7)) throw std::invalid_argument("wrong size of the grid");
            n.push_back((std::size_t)c);
        }
        if (n.empty() || r.size() != 2 * n.size()) throw std::invalid_argument("wrong range");
        return bytes_of(grid_values(scaled(self, n.size(), more, axes, n.size(), false), r, n,
                                    object(self).outputs));
    });
}

// (Drawer, more), a function of `inputs` numbers and then the sliders.
Points given_function(PyObject* o, std::size_t inputs, std::size_t outputs = 1) {
    if (!PyTuple_Check(o) || PyTuple_Size(o) != 2 || Py_TYPE(PyTuple_GetItem(o, 0)) != drawer_type)
        wrong_type("a function is a tuple of 2");
    PyObject* drawer = PyTuple_GetItem(o, 0);
    if (object(drawer).outputs != outputs)
        throw std::invalid_argument(outputs == 1 ? "the function must give a number" : "the function must give a point");
    return points_of(drawer, inputs, doubles(PyTuple_GetItem(o, 1)));
}

// low, high, cells, f, derivatives (orders in x and y), sides, order in time, start, times,
// accuracy, most work: (values, how many frames, did it take too long?). A side is None,
// "around" or (a, b, g).
PyObject* run_solve_equation(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *low, *high, *cells, *f, *derivatives, *sides, *start, *times;
        Py_ssize_t order;
        double accuracy, most;
        if (!PyArg_ParseTuple(args, "OOOOOOnOOdd", &low, &high, &cells, &f, &derivatives, &sides,
                              &order, &start, &times, &accuracy, &most))
            return nullptr;
        Equation e;
        std::vector<double> from = doubles(low), to = doubles(high), sizes = doubles(cells);
        e.dimensions = from.size();
        if (e.dimensions < 1 || e.dimensions > 2 || to.size() != from.size() ||
            sizes.size() != from.size() || order < 0 || order > 2 || !(accuracy > 0))
            throw std::invalid_argument("wrong numbers for an equation");
        for (std::size_t d = 0; d < e.dimensions; d++) {
            if (!(from[d] < to[d] && sizes[d] >= 1 && sizes[d] <= 2000))
                throw std::invalid_argument("wrong domain");
            e.low[d] = from[d], e.high[d] = to[d], e.cells[d] = (std::size_t)sizes[d];
        }
        e.order = (std::size_t)order;
        Ref all(PySequence_Tuple(derivatives));
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) {
            auto n = numbers<2>(PyTuple_GetItem(all.get(), i));
            if (!(n[0] >= 0 && n[1] >= 0 && n[0] <= 4 && n[1] <= 4 && (n[1] == 0 || e.dimensions == 2)))
                throw std::invalid_argument("wrong derivative");
            e.derivatives.push_back({(int)n[0], (int)n[1]});
        }
        std::size_t place = e.dimensions + (order ? 1 : 0);
        e.f = given_function(f, place + 1 + e.derivatives.size());
        Ref four(PySequence_Tuple(sides));
        if (PyTuple_Size(four.get()) != 4) throw std::invalid_argument("there are 4 sides");
        for (std::size_t i = 0; i < 2 * e.dimensions; i++) {
            PyObject* side = PyTuple_GetItem(four.get(), (Py_ssize_t)i);
            if (side == Py_None) continue;
            if (PyUnicode_Check(side)) { e.sides[i].kind = Side::around; continue; }
            if (!PyTuple_Check(side) || PyTuple_Size(side) != 3) wrong_type("a side is a tuple of 3");
            e.sides[i].kind = Side::given;
            e.sides[i].a = PyFloat_AsDouble(PyTuple_GetItem(side, 0));
            e.sides[i].b = PyFloat_AsDouble(PyTuple_GetItem(side, 1));
            if (PyErr_Occurred()) throw PythonError();
            e.sides[i].g = given_function(PyTuple_GetItem(side, 2), place);
        }
        Ref starts(PySequence_Tuple(start));
        for (Py_ssize_t i = 0; i < PyTuple_Size(starts.get()); i++)
            e.start.push_back(given_function(PyTuple_GetItem(starts.get(), i), e.dimensions));
        Frames r = solve_equation(e, doubles(times), accuracy, most);
        Ref values(bytes_of(r.values));
        return Py_BuildValue("Oni", values.get(), (Py_ssize_t)r.count, (int)r.tired);
    });
}

// power, fold, upright, fixed, re, im, most steps, what to give, xs and ys as bytes: 32-bit floats,
// 2 or 3 for each place
PyObject* run_escape(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        Fractal f;
        int fold, upright, fixed, gives;
        Py_ssize_t most;
        PyObject *xs, *ys;
        if (!PyArg_ParseTuple(args, "dpppddniOO", &f.power, &fold, &upright, &fixed, &f.re, &f.im, &most,
                              &gives, &xs, &ys))
            return nullptr;
        if (most < 1 || gives < 0 || gives > (int)Fractal::last)
            throw std::invalid_argument("wrong numbers for a fractal");
        f.fold = fold != 0, f.upright = upright != 0, f.fixed = fixed != 0;
        f.most = (std::size_t)most;
        f.gives = (Fractal::Gives)gives;
        std::vector<double> across = from_bytes(xs), up = from_bytes(ys);
        if ((double)across.size() * (double)up.size() > 2e7)
            throw std::invalid_argument("wrong size of the picture");
        return bytes_of(escape(f, across, up));
    });
}

// power, fixed, re and im of c, the path, the path from 0 (or nothing), most steps, what to give, xs and ys
// from the place that has the path, the size of a pixel: as run_escape
PyObject* run_escape_deep(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        Fractal f;
        DeepFractal paths;
        int fixed, gives;
        double re, im, pixel;
        Py_ssize_t most;
        PyObject *path, *zero, *xs, *ys;
        if (!PyArg_ParseTuple(args, "dpddOOniOOd", &f.power, &fixed, &re, &im, &path, &zero, &most, &gives, &xs, &ys,
                              &pixel))
            return nullptr;
        if (most < 1 || gives < 0 || gives > (int)Fractal::last)
            throw std::invalid_argument("wrong numbers for a fractal");
        f.fixed = fixed != 0, f.most = (std::size_t)most, f.gives = (Fractal::Gives)gives;
        paths.c = {re, im};
        for (auto [from, to] : {std::pair{path, &paths.path}, std::pair{zero, &paths.zero}}) {
            std::vector<double> numbers = from_bytes(from);
            if (numbers.size() % 2) throw std::invalid_argument("a path has pairs of numbers");
            for (std::size_t i = 0; i < numbers.size(); i += 2) to->emplace_back(numbers[i], numbers[i + 1]);
        }
        std::vector<double> across = from_bytes(xs), up = from_bytes(ys);
        if ((double)across.size() * (double)up.size() > 2e7)
            throw std::invalid_argument("wrong size of the picture");
        return bytes_of(escape_deep(f, paths, across, up, pixel));
    });
}

// (Drawer, more) as a function of complex numbers, or None. Python's work with bytes of floats, two for
// each number.
Complexes complex_function(PyObject* o, std::size_t inputs, bool& alone) {
    if (o == Py_None) return {};
    if (!PyTuple_Check(o) || PyTuple_Size(o) != 2 || Py_TYPE(PyTuple_GetItem(o, 0)) != drawer_type)
        wrong_type("a function is a tuple of 2");
    PyObject* drawer = PyTuple_GetItem(o, 0);
    std::vector<double> more = doubles(PyTuple_GetItem(o, 1));
    if (const FloatFormula* f = object(drawer).formula) {
        if (f->variables() != inputs + more.size()) wrong_type("wrong number of values for this formula");
        return [f, more](std::size_t count, const std::complex<double>* in, std::complex<double>* out) {
            f->with_complex(count, in, more, out);
        };
    }
    if (object(drawer).outputs != 2) throw std::invalid_argument("the function must give a complex number");
    alone = true;
    Points f = points_of(drawer, 2 * inputs, {});
    return [f](std::size_t count, const std::complex<double>* in, std::complex<double>* out) {
        f(count, reinterpret_cast<const double*>(in), reinterpret_cast<double*>(out));
    };
}

// step, first z, stop, is there no c, does it settle, tolerance, most steps, what to give, xs, ys, the
// ends so far: (as run_escape, all the ends), where numbers and ends are bytes
PyObject* run_repeat(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        Repeated f;
        PyObject *step, *first, *stop, *xs, *ys, *known;
        int fixed, settles, gives;
        Py_ssize_t most;
        if (!PyArg_ParseTuple(args, "OOOppdniOOO", &step, &first, &stop, &fixed, &settles, &f.tolerance, &most,
                              &gives, &xs, &ys, &known))
            return nullptr;
        if (most < 1 || gives < 0 || gives > (int)Fractal::last || !(f.tolerance > 0) || step == Py_None)
            throw std::invalid_argument("wrong numbers for a fractal");
        f.fixed = fixed != 0, f.settles = settles != 0, f.most = (std::size_t)most;
        f.gives = (Fractal::Gives)gives;
        std::size_t inputs = fixed ? 1 : 2;
        f.step = complex_function(step, inputs, f.alone);
        f.first = complex_function(first, 1, f.alone);
        f.stop = complex_function(stop, inputs, f.alone);
        std::vector<double> across = from_bytes(xs), up = from_bytes(ys), old = from_bytes(known);
        if ((double)across.size() * (double)up.size() > 2e7 || old.size() % 2)
            throw std::invalid_argument("wrong size of the picture");
        std::vector<std::complex<double>> ends;
        for (std::size_t i = 0; i < old.size(); i += 2) ends.emplace_back(old[i], old[i + 1]);
        std::vector<float> found = repeat(f, across, up, ends);
        Ref values(bytes_of(found)), all(bytes_of(ends));
        return PyTuple_Pack(2, values.get(), all.get());
    });
}

// a function as for run_repeat, how many inputs, and those as bytes: its values as bytes
PyObject* complex_values(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *f, *given;
        Py_ssize_t inputs;
        if (!PyArg_ParseTuple(args, "OnO", &f, &inputs, &given)) return nullptr;
        std::vector<double> in = from_bytes(given);
        if (f == Py_None || inputs < 1 || in.size() % (2 * (std::size_t)inputs))
            throw std::invalid_argument("wrong number of inputs");
        std::vector<std::complex<double>> out(in.size() / 2 / (std::size_t)inputs);
        bool alone = false;
        complex_function(f, (std::size_t)inputs, alone)(
            out.size(), reinterpret_cast<const std::complex<double>*>(in.data()), out.data());
        return bytes_of(out);
    });
}

// functions, weights or None, xs, ys (as bytes, with the edges of the columns and rows), how many of
// those, how many dots: (as bytes a 32-bit float for each place, the range, the usual count, the largest)
PyObject* run_copies(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *functions, *weights, *xs, *ys;
        Py_ssize_t columns, rows, dots;
        if (!PyArg_ParseTuple(args, "OOOOnnn", &functions, &weights, &xs, &ys, &columns, &rows, &dots)) return nullptr;
        Copies c;
        Ref all(PySequence_Tuple(functions));
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) {
            PyObject* one = PyTuple_GetItem(all.get(), i);
            c.functions.push_back(given_function(one, 2, 2));
            c.alone = c.alone || object(PyTuple_GetItem(one, 0)).function;
        }
        if (weights != Py_None) c.weights = doubles(weights);
        c.xs = from_bytes(xs), c.ys = from_bytes(ys);
        if (columns < 0 || rows < 0 || (double)columns * (double)rows > 2e7 || dots < 0 || dots > 1000000000)
            throw std::invalid_argument("wrong size of the picture");
        c.columns = (std::size_t)columns, c.rows = (std::size_t)rows, c.dots = (std::size_t)dots;
        auto wrong = [](const std::vector<double>& edges, std::size_t count) {
            return count && ((edges.size() != 2 && edges.size() != count + 1) || !(edges.front() < edges.back()));
        };
        if (wrong(c.xs, c.columns) || wrong(c.ys, c.rows)) throw std::invalid_argument("wrong edges");
        CopiesPicture r = copies(c);
        Ref values(bytes_of(r.values));
        return Py_BuildValue("O(dddd)dd", values.get(), r.range[0], r.range[1], r.range[2], r.range[3], r.usual, r.most);
    });
}

PyMethodDef methods[] = {
    {"values", values, METH_VARARGS, "The values at many points."},
    {"curve", curve, METH_VARARGS, "(points of a curve, the places of its jumps)."},
    {"surface", surface, METH_VARARGS, "(vertices, triangles, mesh lines, inputs) of a surface."},
    {"level_curves", run_level_curves, METH_VARARGS, "The curves f(x, y) = level, for each level."},
    {"level_surfaces", run_level_surfaces, METH_VARARGS, "The surfaces f(x, y, z) = level."},
    {"grid", grid, METH_VARARGS, "The values on a grid, as bytes of 32-bit floats."},
    {"solve", run_solve, METH_VARARGS, "The steps of a solution of differential equations."},
    {"path", path, METH_VARARGS | METH_STATIC, "The points of a curve from such a solution."},
    {"states", states, METH_VARARGS | METH_STATIC, "The values of such a solution at some times."},
    {"solve_equation", run_solve_equation, METH_VARARGS | METH_STATIC,
     "The values of the solution of a partial differential equation on a grid."},
    {"escape", run_escape, METH_VARARGS | METH_STATIC,
     "How many steps the numbers of a picture take to get large."},
    {"escape_deep", run_escape_deep, METH_VARARGS | METH_STATIC,
     "The same as escape in a view that is too small for floats, from a path with many digits."},
    {"repeat", run_repeat, METH_VARARGS | METH_STATIC,
     "The same as escape for a formula, which may also settle."},
    {"copies", run_copies, METH_VARARGS | METH_STATIC, "How many dots of a shape made of copies are where."},
    {"complex_values", complex_values, METH_VARARGS | METH_STATIC, "The values of a function of complex numbers."},
    {"inverse", inverse, METH_VARARGS | METH_STATIC, "The number at a place on a scaled axis."},
    {"table", table, METH_VARARGS | METH_STATIC, "A Drawer for data on a grid."},
    {nullptr, nullptr, 0, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"Works out a plot's points. Made by ashmath/plotting/drawing.py."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_methods, methods},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.Drawer", sizeof(Object), 0, Py_TPFLAGS_DEFAULT, slots};

}  // namespace

bool add_plot(PyObject* module) { return add_type(module, "Drawer", &spec, &drawer_type); }

}  // namespace ash
