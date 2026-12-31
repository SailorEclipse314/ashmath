// Long lists of 16-digit floats, as Python bytes, and how many cores to use.
// ashmath/parallel_computing/arrays.py makes FloatArray from these.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "parallel.hpp"
#include "python.hpp"
#include "python_steps.hpp"

namespace ash {
namespace {

constexpr std::size_t PIECE = 4096;      // floats that one core does at a time

struct List {                            // the floats in a bytes object, which stays alive meanwhile
    const double* data;
    std::size_t size;
};

List list_in(PyObject* o) {
    char* data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(o, &data, &size)) throw PythonError();
    if ((std::size_t)size % sizeof(double)) throw std::invalid_argument("needs bytes of floats");
    return {reinterpret_cast<const double*>(data), (std::size_t)size / sizeof(double)};
}

// Bytes for count floats, which make(from, to, out) fills in pieces, on all cores.
template <class F>
PyObject* filled(std::size_t count, double nanoseconds, F make) {
    Ref made(PyBytes_FromStringAndSize(nullptr, (Py_ssize_t)(count * sizeof(double))));
    double* out = reinterpret_cast<double*>(PyBytes_AsString(made.get()));
    in_parallel((count + PIECE - 1) / PIECE, nanoseconds * (double)count, [&](std::size_t i) {
        std::size_t from = i * PIECE;
        make(from, std::min(count, from + PIECE), out + from);
    });
    return made.release();
}

// Adds up floats and keeps what is lost in rounding (Neumaier's method).
struct Sum {
    double total = 0, lost = 0;

    void add(double x) {
        double next = total + x;
        lost += std::fabs(total) >= std::fabs(x) ? (total - next) + x : (x - next) + total;
        total = next;
    }
    double value() const { return total + lost; }
};

template <class F>
PyObject* summed(std::size_t count, F term) {
    std::vector<Sum> sums((count + PIECE - 1) / PIECE);
    in_parallel(sums.size(), 2.0 * (double)count, [&](std::size_t i) {
        Sum s;
        std::size_t to = std::min(count, (i + 1) * PIECE);
        for (std::size_t k = i * PIECE; k < to; k++) s.add(term(k));
        sums[i] = s;
    });
    Sum all;
    for (const Sum& s : sums) all.add(s.total);
    for (const Sum& s : sums) all.add(s.lost);
    return PyFloat_FromDouble(all.value());
}

PyObject* run_apply(PyObject*, PyObject* args) {   // steps, which one is the answer, [bytes, ...]
    return guard([&]() -> PyObject* {
        PyObject *steps, *inputs;
        Py_ssize_t end;
        if (!PyArg_ParseTuple(args, "OnO", &steps, &end, &inputs)) return nullptr;
        Ref all(PySequence_Tuple(inputs));
        std::vector<List> in;
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) in.push_back(list_in(PyTuple_GetItem(all.get(), i)));
        if (in.empty()) throw std::invalid_argument("needs at least one array");
        for (const List& v : in)
            if (v.size != in[0].size) throw std::invalid_argument("the arrays have different lengths");
        std::size_t n = in.size();
        FloatFormula f(steps_from(steps), {(std::size_t)end}, n);
        if (!f.is_real()) throw std::invalid_argument("this formula has complex numbers");
        return filled(in[0].size, 2.0 * (double)f.steps(), [&](std::size_t from, std::size_t to, double* out) {
            constexpr std::size_t TOGETHER = FloatFormula::TOGETHER;
            thread_local std::vector<double> points;
            points.resize(TOGETHER * n);
            for (std::size_t k = from; k < to; k += TOGETHER, out += TOGETHER) {
                std::size_t count = std::min(TOGETHER, to - k);
                for (std::size_t j = 0; j < n; j++)
                    for (std::size_t i = 0; i < count; i++) points[i * n + j] = in[j].data[k + i];
                f.only_real(count, points.data(), out);
            }
        });
    });
}

PyObject* run_sum(PyObject*, PyObject* o) {
    return guard([&] {
        List a = list_in(o);
        return summed(a.size, [&](std::size_t i) { return a.data[i]; });
    });
}

PyObject* run_dot(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *x, *y;
        if (!PyArg_ParseTuple(args, "OO", &x, &y)) return nullptr;
        List a = list_in(x), b = list_in(y);
        if (a.size != b.size) throw std::invalid_argument("the arrays have different lengths");
        return summed(a.size, [&](std::size_t i) { return a.data[i] * b.data[i]; });
    });
}

PyObject* run_ends(PyObject*, PyObject* o) {   // (smallest, largest), both NaN if there is one
    return guard([&]() -> PyObject* {
        List a = list_in(o);
        if (!a.size) throw std::invalid_argument("the array is empty");
        std::vector<double> low((a.size + PIECE - 1) / PIECE), high(low.size());
        auto smaller = [](double x, double y) { return x < y || x != x ? x : y; };
        auto larger = [](double x, double y) { return x > y || x != x ? x : y; };
        in_parallel(low.size(), 1.0 * (double)a.size, [&](std::size_t i) {
            double least = a.data[i * PIECE], most = least;
            std::size_t to = std::min(a.size, (i + 1) * PIECE);
            for (std::size_t k = i * PIECE; k < to; k++) {
                least = smaller(a.data[k], least);
                most = larger(a.data[k], most);
            }
            low[i] = least, high[i] = most;
        });
        double least = low[0], most = high[0];
        for (std::size_t i = 1; i < low.size(); i++) least = smaller(low[i], least), most = larger(high[i], most);
        return Py_BuildValue("(dd)", least, most);
    });
}

// The numbers i = 0, 1, ... go through this to give random ones (SplitMix64). A graphics card
// does the same, see ashmath/parallel_computing/kernels.py.
std::uint64_t mixed(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

PyObject* run_random(PyObject*, PyObject* args) {   // start, count: between 0 and 1, never 0 or 1
    return guard([&]() -> PyObject* {
        unsigned long long start;
        Py_ssize_t count;
        if (!PyArg_ParseTuple(args, "Kn", &start, &count)) return nullptr;
        if (count < 0) throw std::invalid_argument("count must be 0 or more");
        return filled((std::size_t)count, 1.0, [&](std::size_t from, std::size_t to, double* out) {
            for (std::size_t i = from; i < to; i++)
                *out++ = ((double)(mixed(start + (i + 1) * 0x9E3779B97F4A7C15ull) >> 12) + 0.5) * 0x1p-52;
        });
    });
}

PyObject* run_places(PyObject*, PyObject* o) {   // 0, 1, 2, ..., count - 1
    return guard([&]() -> PyObject* {
        Py_ssize_t count = PyLong_AsSsize_t(o);
        if (PyErr_Occurred()) throw PythonError();
        if (count < 0) throw std::invalid_argument("count must be 0 or more");
        return filled((std::size_t)count, 0.5, [&](std::size_t from, std::size_t to, double* out) {
            for (std::size_t i = from; i < to; i++) *out++ = (double)i;
        });
    });
}

PyObject* run_cores(PyObject*, PyObject*) { return PyLong_FromSize_t(cores()); }

PyObject* run_set_cores(PyObject*, PyObject* o) {   // 0 for all
    return guard([&]() -> PyObject* {
        std::size_t count = PyLong_AsSize_t(o);
        if (PyErr_Occurred()) throw PythonError();
        set_cores(count);
        Py_RETURN_NONE;
    });
}

PyMethodDef methods[] = {
    {"array_apply", run_apply, METH_VARARGS, "A formula at every place of some arrays."},
    {"array_sum", run_sum, METH_O, nullptr},
    {"array_dot", run_dot, METH_VARARGS, "The sum of the products."},
    {"array_ends", run_ends, METH_O, "The smallest and the largest."},
    {"array_random", run_random, METH_VARARGS, "Random floats between 0 and 1."},
    {"array_places", run_places, METH_O, "0, 1, 2 and so on."},
    {"cores", run_cores, METH_NOARGS, "How many cores the C++ core uses."},
    {"set_cores", run_set_cores, METH_O, "Use this many cores, or 0 for all."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

bool add_arrays(PyObject* module) { return add_functions(module, methods); }

}  // namespace ash
