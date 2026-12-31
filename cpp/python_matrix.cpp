// Matrix work on lists of rows of Nums.

#include <cstdlib>

#include "dot.hpp"
#include "matrix.hpp"
#include "python.hpp"

namespace ash {
namespace {

Grid grid_from(PyObject* rows) {   // rows: a sequence of equally long sequences of Nums
    Ref all(PySequence_Tuple(rows));
    Grid g;
    g.rows = (std::size_t)PyTuple_Size(all.get());
    for (std::size_t i = 0; i < g.rows; i++) {
        Ref row(PySequence_Tuple(PyTuple_GetItem(all.get(), (Py_ssize_t)i)));
        std::size_t size = (std::size_t)PyTuple_Size(row.get());
        if (i == 0) {
            g.columns = size;
            g.v.reserve(g.rows * size);
        }
        if (size != g.columns) throw std::invalid_argument("rows must be the same length");
        for (std::size_t j = 0; j < size; j++)
            g.v.push_back(number(PyTuple_GetItem(row.get(), (Py_ssize_t)j)));
    }
    return g;
}

void need_square(const Grid& a) {
    if (a.rows != a.columns) throw std::invalid_argument("needs a square matrix");
}

PyObject* rows_of(Grid& g) {
    Ref list(PyList_New((Py_ssize_t)g.rows));
    for (std::size_t i = 0; i < g.rows; i++) {
        Ref row(PyList_New((Py_ssize_t)g.columns));
        for (std::size_t j = 0; j < g.columns; j++)
            PyList_SetItem(row.get(), (Py_ssize_t)j, wrap(std::move(g[i][j])));
        PyList_SetItem(list.get(), (Py_ssize_t)i, row.release());
    }
    return list.release();
}

PyObject* positions(std::vector<std::size_t>& list) {
    return list_of(list, [](std::size_t i) { return PyLong_FromSize_t(i); });
}

PyObject* run_multiply(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
        Grid x = grid_from(a), y = grid_from(b);
        if (x.columns != y.rows) throw std::invalid_argument("the shapes don't fit");
        Grid r = multiply(x, y, precision());
        return rows_of(r);
    });
}

PyObject* run_factor(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *smallest;
        if (!PyArg_ParseTuple(args, "OO", &a, &smallest)) return nullptr;
        Grid x = grid_from(a);
        need_square(x);
        Factors f = factor(std::move(x), number(smallest).re, precision());
        Ref lu(rows_of(f.lu)), order(positions(f.order)), sign(PyLong_FromLong(f.sign));
        return PyTuple_Pack(3, lu.get(), order.get(), sign.get());
    });
}

PyObject* run_solve(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *lu, *order, *b;
        if (!PyArg_ParseTuple(args, "OOO", &lu, &order, &b)) return nullptr;
        Factors f{grid_from(lu), {}, 1};
        need_square(f.lu);
        Ref places(PySequence_Tuple(order));
        for (Py_ssize_t i = 0; i < PyTuple_Size(places.get()); i++) {
            std::size_t place = PyLong_AsSize_t(PyTuple_GetItem(places.get(), i));
            if (PyErr_Occurred()) return nullptr;
            f.order.push_back(place);
        }
        Grid x = grid_from(b);
        bool fits = f.order.size() == f.lu.rows && x.rows == f.lu.rows;
        for (std::size_t place : f.order) fits = fits && place < x.rows;
        if (!fits) throw std::invalid_argument("the shapes don't fit");
        solve(f, x, precision());
        return rows_of(x);
    });
}

PyObject* run_reduce(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *tolerance;
        if (!PyArg_ParseTuple(args, "OO", &a, &tolerance)) return nullptr;
        Grid x = grid_from(a);
        std::vector<std::size_t> pivots = reduce(x, number(tolerance).re, precision());
        Ref rows(rows_of(x)), columns(positions(pivots));
        return PyTuple_Pack(2, rows.get(), columns.get());
    });
}

// (rows of a, rows of b or None for the determinant, is a known to have an inverse?). None if that has to be checked.
PyObject* run_solve_surely(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *a, *b;
        int checked;
        if (!PyArg_ParseTuple(args, "OOp", &a, &b, &checked)) return nullptr;
        Grid x = grid_from(a), y, answer;
        need_square(x);
        bool has_b = b != Py_None;
        if (has_b) y = grid_from(b);
        if (has_b && y.rows != x.rows) throw std::invalid_argument("the shapes don't fit");
        if (!solve_surely(x, has_b ? &y : nullptr, answer, checked != 0, precision())) Py_RETURN_NONE;
        return rows_of(answer);
    });
}

PyObject* run_is_singular(PyObject*, PyObject* a) {
    return guard([&]() -> PyObject* {
        Grid x = grid_from(a);
        need_square(x);
        try {
            return PyBool_FromLong(is_singular(x));
        } catch (const TooFar&) {
            Py_RETURN_NONE;
        }
    });
}

PyObject* run_qr(PyObject*, PyObject* a) {
    return guard([&]() -> PyObject* {
        Grid x = grid_from(a);
        if (x.v.empty()) throw std::invalid_argument("needs at least one row and column");
        try {
            Grid q = split_qr(x, precision());
            Ref first(rows_of(q)), second(rows_of(x));
            return PyTuple_Pack(2, first.get(), second.get());
        } catch (const TooFar&) {
            Py_RETURN_NONE;
        }
    });
}

PyObject* run_roots(PyObject*, PyObject* o) {
    return guard([&]() -> PyObject* {
        Ref all(PySequence_Tuple(o));
        std::vector<Complex> c;
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) c.push_back(number(PyTuple_GetItem(all.get(), i)));
        if (c.size() < 2 || c.front().is_zero() || c.back().is_zero())
            throw std::invalid_argument("the first and last coefficient can't be 0");
        for (const Complex& z : c)
            for (const Real* x : {&z.re, &z.im})
                if (std::abs(x->k.clamp()) > 1000000) Py_RETURN_NONE;
        std::vector<Complex> roots = separate_roots(c, precision());
        if (roots.empty()) Py_RETURN_NONE;
        return list_of(roots, [](Complex& z) { return wrap(std::move(z)); });
    });
}

PyMethodDef methods[] = {
    {"matrix_multiply", run_multiply, METH_VARARGS, "(rows, rows) -> rows"},
    {"matrix_factor", run_factor, METH_VARARGS, "(rows, smallest pivot) -> (lu, order, sign)"},
    {"matrix_solve", run_solve, METH_VARARGS, "(lu, order, rows of b) -> rows of x"},
    {"matrix_reduce", run_reduce, METH_VARARGS, "(rows, tolerance) -> (rows, pivot columns)"},
    {"matrix_solve_surely", run_solve_surely, METH_VARARGS,
     "(rows, rows of b or None, checked) -> rows of x, [[determinant]] or None"},
    {"matrix_is_singular", run_is_singular, METH_O, "(rows) -> bool, or None if it can't tell"},
    {"matrix_qr", run_qr, METH_O, "(rows) -> (rows of q, rows of r), or None"},
    {"separate_roots", run_roots, METH_O, "(coefficients, highest power first) -> roots, or None"},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_matrix(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
