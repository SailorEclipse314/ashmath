// Waves of quantum mechanics on grids with any number of coordinates, as Python bytes of floats.
// ashmath/quantum_mechanics/many.py uses these, and has the same in Python.

#include <algorithm>
#include <cmath>
#include <complex>

#include "float_math.hpp"
#include "parallel.hpp"
#include "python.hpp"
#include "python_steps.hpp"

namespace ash {
namespace {

constexpr double PI = 3.141592653589793;
constexpr std::size_t CHUNK = 512;       // floats next to each other that one core does together

struct View {                            // the floats in a bytes object, which stays alive meanwhile
    const double* data;
    std::size_t size;
};

View view(PyObject* o) {
    char* data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(o, &data, &size)) throw PythonError();
    if ((std::size_t)size % sizeof(double)) throw std::invalid_argument("needs bytes of floats");
    return {reinterpret_cast<const double*>(data), (std::size_t)size / sizeof(double)};
}

struct Made {                            // new bytes, and the floats in them
    explicit Made(std::size_t count)
        : object(PyBytes_FromStringAndSize(nullptr, (Py_ssize_t)(count * sizeof(double)))),
          data(reinterpret_cast<double*>(PyBytes_AsString(object.get()))) {}
    Ref object;
    double* data;
};

PyObject* apply_complex(PyObject*, PyObject* args) {   // steps, which one is the answer, [bytes, ...]: (real parts, imaginary parts)
    return guard([&]() -> PyObject* {
        PyObject *steps, *inputs;
        Py_ssize_t end;
        if (!PyArg_ParseTuple(args, "OnO", &steps, &end, &inputs)) return nullptr;
        Ref all(PySequence_Tuple(inputs));
        std::vector<View> in;
        for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) in.push_back(view(PyTuple_GetItem(all.get(), i)));
        if (in.empty()) throw std::invalid_argument("needs at least one array");
        for (const View& v : in)
            if (v.size != in[0].size) throw std::invalid_argument("the arrays have different lengths");
        const std::size_t n = in.size(), size = in[0].size;
        const FloatFormula f(steps_from(steps), {(std::size_t)end}, n);
        Made re(size), im(size);
        in_parallel((size + CHUNK - 1) / CHUNK, 20.0 * (double)f.steps() * (double)size, [&](std::size_t job) {
            const std::size_t from = job * CHUNK, count = std::min(CHUNK, size - from);
            std::vector<std::complex<double>> points(count * n), out(count);
            for (std::size_t j = 0; j < n; j++)
                for (std::size_t i = 0; i < count; i++) points[i * n + j] = in[j].data[from + i];
            f.with_complex(count, points.data(), {}, out.data());
            for (std::size_t i = 0; i < count; i++) re.data[from + i] = out[i].real(), im.data[from + i] = out[i].imag();
        });
        return Py_BuildValue("(OO)", re.object.get(), im.object.get());
    });
}

// out[b][j][a] += the sum of matrix[j][i]*in[b][i][a] over i, where b, i, a go below before, n, after, and j below m.
void multiply_along(const double* in, std::size_t before, std::size_t n, std::size_t after, const double* matrix, std::size_t m, double* out) {
    const double work = 0.3 * (double)before * (double)n * (double)after * (double)m;
    if (after == 1) {
        constexpr std::size_t LINES = 16;
        in_parallel((before + LINES - 1) / LINES, 2 * work, [&](std::size_t job) {
            for (std::size_t b = job * LINES; b < std::min(before, (job + 1) * LINES); b++)
                for (std::size_t j = 0; j < m; j++) {
                    double sums[4] = {0, 0, 0, 0};
                    const double *x = in + b * n, *row = matrix + j * n;
                    std::size_t i = 0;
                    for (; i + 4 <= n; i += 4)
                        for (std::size_t k = 0; k < 4; k++) sums[k] += x[i + k] * row[i + k];
                    double total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                    for (; i < n; i++) total += x[i] * row[i];
                    out[b * m + j] += total;
                }
        });
        return;
    }
    const std::size_t pieces = (after + CHUNK - 1) / CHUNK;
    in_parallel(before * pieces, work, [&](std::size_t job) {
        const std::size_t b = job / pieces, from = job % pieces * CHUNK, count = std::min(CHUNK, after - from);
        for (std::size_t j = 0; j < m; j++) {
            double* to = out + (b * m + j) * after + from;
            for (std::size_t i = 0; i < n; i++) {
                const double c = matrix[j * n + i];
                const double* x = in + (b * n + i) * after + from;
                for (std::size_t a = 0; a < count; a++) to[a] += c * x[a];
            }
        }
    });
}

PyObject* run_along(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *data, *matrix;
        Py_ssize_t before, n, after;
        if (!PyArg_ParseTuple(args, "OnnnO", &data, &before, &n, &after, &matrix)) return nullptr;
        const View in = view(data), by = view(matrix);
        if (before < 1 || n < 1 || after < 1 || in.size != (std::size_t)before * (std::size_t)n * (std::size_t)after || by.size % (std::size_t)n)
            throw std::invalid_argument("the sizes don't fit");
        const std::size_t m = by.size / (std::size_t)n;
        Made out((std::size_t)before * m * (std::size_t)after);
        std::fill_n(out.data, (std::size_t)before * m * (std::size_t)after, 0.0);
        multiply_along(in.data, (std::size_t)before, (std::size_t)n, (std::size_t)after, by.data, m, out.data);
        return out.object.release();
    });
}

// The energy of motion along one axis: a symmetric matrix, or its numbers for the waves, for a length that is a power of 2.
class Motion {
public:
    Motion(View numbers, std::size_t n) : numbers_(numbers), n_(n), fast_(numbers.size == n && n > 1) {
        if (!fast_) {
            if (numbers.size != n * n) throw std::invalid_argument("the sizes don't fit");
            return;
        }
        if (n & (n - 1)) throw std::invalid_argument("this length must be a power of 2");
        for (std::size_t k = 0; k < n / 2; k++) turns_.emplace_back(flt::cos(2 * PI * (double)k / (double)n), -flt::sin(2 * PI * (double)k / (double)n));
        order_.assign(n, 0);
        for (std::size_t k = 1; k < n; k++) order_[k] = order_[k / 2] / 2 + (k % 2 ? n / 2 : 0);
    }

    void add(const double* in, std::size_t before, std::size_t after, double* out) const {
        if (!fast_) return multiply_along(in, before, n_, after, numbers_.data, n_, out);
        const std::size_t lines = before * after;
        in_parallel((lines + 1) / 2, 10.0 * (double)lines * (double)n_, [&](std::size_t job) {
            const std::size_t one = 2 * job, two = std::min(one + 1, lines - 1);      // two real lines are one complex one
            const std::size_t p = one / after * n_ * after + one % after, q = two / after * n_ * after + two % after;
            std::vector<std::complex<double>> x(n_);
            for (std::size_t k = 0; k < n_; k++) x[order_[k]] = {in[p + k * after], in[q + k * after]};
            transform(x);
            std::vector<std::complex<double>> y(n_);
            for (std::size_t k = 0; k < n_; k++) y[order_[k]] = std::conj(x[k] * numbers_.data[k]) / (double)n_;
            transform(y);
            for (std::size_t k = 0; k < n_; k++) {
                out[p + k * after] += y[k].real();
                if (two != one) out[q + k * after] -= y[k].imag();
            }
        });
    }

private:
    void transform(std::vector<std::complex<double>>& x) const {
        for (std::size_t half = 1; half < n_; half *= 2)
            for (std::size_t from = 0; from < n_; from += 2 * half)
                for (std::size_t k = 0; k < half; k++) {
                    const std::complex<double> w = turns_[k * (n_ / (2 * half))], b = x[from + half + k], a = x[from + k];
                    const std::complex<double> c(w.real() * b.real() - w.imag() * b.imag(), w.real() * b.imag() + w.imag() * b.real());
                    x[from + k] = a + c, x[from + half + k] = a - c;
                }
    }

    View numbers_;
    std::size_t n_;
    bool fast_;
    std::vector<std::complex<double>> turns_;
    std::vector<std::size_t> order_;
};

// (real parts, imaginary parts) of exp(-i*H*t)*wave, as a sum of Chebyshev polynomials of (H - center)/half with these numbers.
PyObject* run_evolve(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *real, *imaginary, *lengths, *motions, *energies, *factors;
        double center, half;
        if (!PyArg_ParseTuple(args, "OOOOOOdd", &real, &imaginary, &lengths, &motions, &energies, &factors, &center, &half)) return nullptr;
        const View parts[2] = {view(real), view(imaginary)}, potential = view(energies);
        const std::size_t size = potential.size;
        Ref each(PySequence_Tuple(lengths)), by(PySequence_Tuple(motions));
        std::vector<Motion> axes;
        std::vector<std::size_t> after;
        std::size_t left = size;
        for (Py_ssize_t k = 0; k < PyTuple_Size(each.get()); k++) {
            const std::size_t n = index(PyTuple_GetItem(each.get(), k));
            if (!n || left % n) throw std::invalid_argument("the sizes don't fit");
            axes.emplace_back(view(check(PyTuple_GetItem(by.get(), k))), n);
            after.push_back(left /= n);
        }
        if (left != 1 || parts[0].size != size || parts[1].size != size) throw std::invalid_argument("the sizes don't fit");
        const std::vector<double> numbers = doubles(factors);
        Made out_real(size), out_imaginary(size);
        double* out[2] = {out_real.data, out_imaginary.data};
        std::fill_n(out[0], size, 0.0);
        std::fill_n(out[1], size, 0.0);
        const std::size_t pieces = (size + CHUNK - 1) / CHUNK;
        const auto everywhere = [&](double work, auto one) {
            in_parallel(pieces, work * (double)size, [&](std::size_t job) {
                for (std::size_t k = job * CHUNK; k < std::min(size, (job + 1) * CHUNK); k++) one(k);
            });
        };
        std::vector<double> old(size), now(size), next(size);
        for (int part = 0; part < 2; part++) {
            std::copy_n(parts[part].data, size, now.begin());
            for (std::size_t n = 0; n < numbers.size(); n++) {
                // (-i)^n is 1, -i, -1, i. An odd one takes the real part to the imaginary one, and back with the other sign.
                const double c = (n ? 2 : 1) * numbers[n] * (n % 4 == 0 || n % 4 == 3 ? 1 : -1);
                double* to = out[n % 2 ? 1 - part : part];
                const double signed_c = n % 2 && part ? -c : c;
                if (c != 0) everywhere(0.5, [&](std::size_t k) { to[k] += signed_c * now[k]; });
                if (n + 1 == numbers.size()) break;
                check_interrupt();
                everywhere(0.5, [&](std::size_t k) { next[k] = (potential.data[k] - center) * now[k]; });
                std::size_t before = 1;
                for (std::size_t k = 0; k < axes.size(); k++) {
                    axes[k].add(now.data(), before, after[k], next.data());
                    before = size / after[k];
                }
                if (n)
                    everywhere(0.5, [&](std::size_t k) { next[k] = 2 / half * next[k] - old[k]; });
                else
                    everywhere(0.5, [&](std::size_t k) { next[k] /= half; });
                old.swap(now);
                now.swap(next);
            }
        }
        return Py_BuildValue("(OO)", out_real.object.get(), out_imaginary.object.get());
    });
}

PyMethodDef functions[] = {
    {"array_apply_complex", apply_complex, METH_VARARGS, "A formula at every place of some arrays: (real parts, imaginary parts)."},
    {"array_along", run_along, METH_VARARGS, "A matrix times one of the sides of a table with any number of sides."},
    {"array_evolve", run_evolve, METH_VARARGS, "A quantum wave some time later."},
    {nullptr, nullptr, 0, nullptr}};

}  // namespace

bool add_waves(PyObject* module) { return add_functions(module, functions); }

}  // namespace ash
