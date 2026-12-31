// The Python type Floats: a matrix of 16-digit floats.

#include "floats.hpp"
#include "python.hpp"

namespace ash {
namespace {

struct Object {
    PyObject_HEAD
    Floats* floats;
};

PyTypeObject* floats_type = nullptr;

const Floats& floats_of(PyObject* o) {
    if (Py_TYPE(o) != floats_type) wrong_type("needs Floats");
    return *reinterpret_cast<Object*>(o)->floats;
}

PyObject* make(Floats&& f) {
    auto moved = std::make_unique<Floats>(std::move(f));
    Ref o(PyType_GenericAlloc(floats_type, 0));
    reinterpret_cast<Object*>(o.get())->floats = moved.release();
    return o.release();
}

PyObject* to_python(std::complex<double> z) {
    return z.imag() == 0 ? PyFloat_FromDouble(z.real())
                         : PyComplex_FromDoubles(z.real(), z.imag());
}

std::complex<double> from_python(PyObject* o) {
    if (PyComplex_Check(o)) return {PyComplex_RealAsDouble(o), PyComplex_ImagAsDouble(o)};
    double x = PyFloat_AsDouble(o);
    if (x == -1 && PyErr_Occurred()) throw PythonError();
    return x;
}

PyObject* create(PyTypeObject*, PyObject* args, PyObject*) {   // rows of floats or complexes
    return guard([&]() -> PyObject* {
        PyObject* rows;
        if (!PyArg_ParseTuple(args, "O:Floats", &rows)) return nullptr;
        Ref all(PySequence_Tuple(rows));
        std::size_t n = (std::size_t)PyTuple_Size(all.get());
        Floats f(0, 0);
        for (std::size_t i = 0; i < n; i++) {
            Ref row(PySequence_Tuple(PyTuple_GetItem(all.get(), (Py_ssize_t)i)));
            std::size_t m = (std::size_t)PyTuple_Size(row.get());
            if (i == 0) f = Floats(n, m);
            if (m != f.columns) throw std::invalid_argument("rows must be the same length");
            for (std::size_t j = 0; j < m; j++) {
                std::complex<double> z = from_python(PyTuple_GetItem(row.get(), (Py_ssize_t)j));
                f.re[i * m + j] = z.real();
                if (z.imag() != 0 && f.is_real()) f.make_complex();
                if (!f.is_real()) f.im[i * m + j] = z.imag();
            }
        }
        return make(std::move(f));
    });
}

void destroy(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    delete reinterpret_cast<Object*>(self)->floats;
    reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
    Py_DECREF(type);
}

PyObject* shape(PyObject* self, void*) {
    return guard([&] {
        const Floats& f = floats_of(self);
        return Py_BuildValue("(nn)", (Py_ssize_t)f.rows, (Py_ssize_t)f.columns);
    });
}

PyObject* rows(PyObject* self, PyObject*) {
    return guard([&] {
        const Floats& f = floats_of(self);
        Ref list(PyList_New((Py_ssize_t)f.rows));
        for (std::size_t i = 0; i < f.rows; i++) {
            Ref row(PyList_New((Py_ssize_t)f.columns));
            for (std::size_t j = 0; j < f.columns; j++)
                PyList_SetItem(row.get(), (Py_ssize_t)j, check(to_python(f.at(i, j))));
            PyList_SetItem(list.get(), (Py_ssize_t)i, row.release());
        }
        return list.release();
    });
}

PyObject* item(PyObject* self, PyObject* args) {
    return guard([&]() -> PyObject* {
        const Floats& f = floats_of(self);
        Py_ssize_t i, j, m = (Py_ssize_t)f.rows, n = (Py_ssize_t)f.columns;
        if (!PyArg_ParseTuple(args, "nn", &i, &j)) return nullptr;
        if (i < 0) i += m;
        if (j < 0) j += n;
        if (i < 0 || j < 0 || i >= m || j >= n) {
            PyErr_SetString(PyExc_IndexError, "matrix index out of range");
            return nullptr;
        }
        return to_python(f.at((std::size_t)i, (std::size_t)j));
    });
}

void need(bool fits) {
    if (!fits) throw std::invalid_argument("the shapes don't fit");
}

template <int SIGN>
PyObject* run_add(PyObject* self, PyObject* other) {
    return guard([&] {
        const Floats &a = floats_of(self), &b = floats_of(other);
        need(a.rows == b.rows && a.columns == b.columns);
        return make(add(a, b, SIGN));
    });
}

PyObject* run_scale(PyObject* self, PyObject* factor) {
    return guard([&] { return make(floats_of(self).scaled(from_python(factor))); });
}

template <bool CONJUGATE>
PyObject* run_transpose(PyObject* self, PyObject*) {
    return guard([&] { return make(floats_of(self).transpose(CONJUGATE)); });
}

PyObject* run_multiply(PyObject* self, PyObject* other) {
    return guard([&] {
        const Floats &a = floats_of(self), &b = floats_of(other);
        need(a.columns == b.rows);
        return make(multiply(a, b));
    });
}

PyObject* run_solve(PyObject* self, PyObject* other) {
    return guard([&] {
        const Floats &a = floats_of(self), &b = floats_of(other);
        need(a.rows == a.columns && a.rows == b.rows);
        return make(solve(a, b));
    });
}

PyObject* run_det(PyObject* self, PyObject*) {
    return guard([&]() -> PyObject* {
        const Floats& a = floats_of(self);
        need(a.rows == a.columns);
        Scaled d = determinant(a);
        Ref fraction(to_python(d.fraction));
        return Py_BuildValue("(Ol)", fraction.get(), d.exponent);
    });
}

PyObject* run_eigenvalues(PyObject* self, PyObject*) {
    return guard([&] {
        const Floats& a = floats_of(self);
        need(a.rows == a.columns);
        Eigenvalues found = eigenvalues(a);
        Ref values(list_of(found.values, [](std::complex<double>& z) { return to_python(z); }));
        Ref hard(list_of(found.hard, [](std::vector<std::size_t>& group) {
            return list_of(group, [](std::size_t& i) { return PyLong_FromSize_t(i); });
        }));
        return Py_BuildValue("(OO)", values.get(), hard.get());
    });
}

PyObject* from_bytes_of(PyObject*, PyObject* args) {   // rows, columns, the real parts, the imaginary ones or None
    return guard([&]() -> PyObject* {
        Py_ssize_t n, m;
        PyObject *re, *im;
        if (!PyArg_ParseTuple(args, "nnOO", &n, &m, &re, &im)) return nullptr;
        need(n > 0 && m > 0);
        Floats f(0, 0);
        f.rows = (std::size_t)n, f.columns = (std::size_t)m;
        f.re = from_bytes(re);
        if (im != Py_None) f.im = from_bytes(im);
        need(f.re.size() / f.rows == f.columns && f.re.size() % f.rows == 0 && (f.im.empty() || f.im.size() == f.re.size()));
        return make(std::move(f));
    });
}

PyObject* to_bytes(PyObject* self, PyObject*) {
    return guard([&] {
        const Floats& f = floats_of(self);
        Ref re(bytes_of(f.re));
        if (f.is_real()) return Py_BuildValue("(OO)", re.get(), Py_None);
        Ref im(bytes_of(f.im));
        return Py_BuildValue("(OO)", re.get(), im.get());
    });
}

PyMethodDef methods[] = {
    {"from_bytes", from_bytes_of, METH_VARARGS | METH_STATIC, "From (rows, columns, real parts, imaginary parts or None)."},
    {"to_bytes", to_bytes, METH_NOARGS, "The real parts, and the imaginary ones or None, as bytes of floats."},
    {"rows", rows, METH_NOARGS, "The numbers, as a list of rows."},
    {"item", item, METH_VARARGS, "The number in row i, column j."},
    {"add", run_add<1>, METH_O, nullptr},
    {"subtract", run_add<-1>, METH_O, nullptr},
    {"scale", run_scale, METH_O, "Every number times a float or complex."},
    {"transpose", run_transpose<false>, METH_NOARGS, nullptr},
    {"conjugate_transpose", run_transpose<true>, METH_NOARGS, nullptr},
    {"multiply", run_multiply, METH_O, "The matrix product."},
    {"solve", run_solve, METH_O, "The X with self X = other."},
    {"det", run_det, METH_NOARGS, "(f, e) where the determinant is f * 2**e; 0 if singular."},
    {"eigenvalues", run_eigenvalues, METH_NOARGS,
     "(values, groups): some eigenvalues, and the rows of blocks that need more digits for theirs."},
    {nullptr, nullptr, 0, nullptr},
};

PyGetSetDef properties[] = {
    {"shape", shape, nullptr, "(rows, columns)", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyType_Slot slots[] = {
    {Py_tp_doc, (void*)"A matrix of 16-digit floats: Floats([[1.0, 2.0], [3.0, 4.0]])."},
    {Py_tp_new, slot(create)},
    {Py_tp_dealloc, slot(destroy)},
    {Py_tp_methods, methods},
    {Py_tp_getset, properties},
    {0, nullptr},
};

PyType_Spec spec = {"ashmath._native.Floats", sizeof(Object), 0, Py_TPFLAGS_DEFAULT, slots};

}  // namespace

bool add_floats(PyObject* module) { return add_type(module, "Floats", &spec, &floats_type); }

}  // namespace ash
