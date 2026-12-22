// Matrix work on lists of rows of Nums.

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

PyMethodDef methods[] = {
    {"matrix_multiply", run_multiply, METH_VARARGS, "(rows, rows) -> rows"},
    {"matrix_factor", run_factor, METH_VARARGS, "(rows, smallest pivot) -> (lu, order, sign)"},
    {"matrix_solve", run_solve, METH_VARARGS, "(lu, order, rows of b) -> rows of x"},
    {"matrix_reduce", run_reduce, METH_VARARGS, "(rows, tolerance) -> (rows, pivot columns)"},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_matrix(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
