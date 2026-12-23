// The Python type Drawer: works out the points and triangles of a plot.

#include <algorithm>
#include <cstring>
#include <memory>

#include "plot.hpp"
#include "python.hpp"

namespace ash {
namespace {

struct Object {
    PyObject_HEAD
    FloatFormula* formula;    // either a formula that runs in C++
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
    Py_XDECREF(object(self).function);
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

// The function of the object, where more has the values of its last variables.
Points points_of(PyObject* self, std::size_t inputs, std::vector<double> more) {
    Object& o = object(self);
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

PyObject* values(PyObject* self, PyObject* args) {   // inputs as bytes, how many each, more
    return guard([&]() -> PyObject* {
        PyObject *given, *more;
        Py_ssize_t inputs;
        if (!PyArg_ParseTuple(args, "OnO", &given, &inputs, &more)) return nullptr;
        std::vector<double> in = from_bytes(given);
        if (inputs < 1 || in.size() % (std::size_t)inputs)
            throw std::invalid_argument("wrong number of inputs");
        std::size_t count = in.size() / (std::size_t)inputs;
        std::vector<double> out(count * object(self).outputs);
        points_of(self, (std::size_t)inputs, doubles(more))(count, in.data(), out.data());
        return bytes_of(out);
    });
}

PyObject* curve(PyObject* self, PyObject* args) {   // a, b, count, most, more, center, scale, limit
    return guard([&]() -> PyObject* {
        double a, b;
        Py_ssize_t count, most;
        PyObject *more, *center, *scale, *limit;
        if (!PyArg_ParseTuple(args, "ddnnOOOO", &a, &b, &count, &most, &more, &center, &scale,
                              &limit))
            return nullptr;
        View view = view_from(center, scale, limit);
        if (object(self).outputs != view.dimensions)
            throw std::invalid_argument("the points have the wrong number of coordinates");
        Points f = points_of(self, 1, doubles(more));
        return bytes_of(curve_points(f, a, b, (std::size_t)std::max<Py_ssize_t>(count, 0), view,
                                     (std::size_t)std::max<Py_ssize_t>(most, 0)));
    });
}

// range, columns, rows, mesh, graph, more, center, scale, limit
PyObject* surface(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *range, *more, *center, *scale, *limit;
        Py_ssize_t columns, rows, mesh;
        int graph;
        if (!PyArg_ParseTuple(args, "OnnnpOOOO", &range, &columns, &rows, &mesh, &graph, &more,
                              &center, &scale, &limit))
            return nullptr;
        std::vector<double> r = doubles(range);
        View view = view_from(center, scale, limit);
        if (r.size() != 4 || columns < 1 || rows < 1 || mesh < 0 || columns > 5000 || rows > 5000)
            throw std::invalid_argument("wrong numbers for a surface");
        if (object(self).outputs != 3)
            throw std::invalid_argument("the points have the wrong number of coordinates");
        Triangles t = surface_triangles(points_of(self, 2, doubles(more)), {r[0], r[1], r[2], r[3]},
                                        (std::size_t)columns, (std::size_t)rows, (std::size_t)mesh,
                                        graph != 0, view);
        Ref vertices(bytes_of(t.vertices)), corners(bytes_of(t.corners)), lines(bytes_of(t.lines));
        return PyTuple_Pack(3, vertices.get(), corners.get(), lines.get());
    });
}

PyMethodDef methods[] = {
    {"values", values, METH_VARARGS, "The values at many points."},
    {"curve", curve, METH_VARARGS, "The points of a curve, as bytes of 32-bit floats."},
    {"surface", surface, METH_VARARGS, "(vertices, triangles, mesh lines) of a surface."},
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
