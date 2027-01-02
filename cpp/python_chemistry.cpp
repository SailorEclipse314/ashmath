// Electrons in molecules with Gaussian orbitals: the integrals, the forces, and densities at the points of a grid.
// ashmath/molecular_quantum_chemistry/integrals.py uses these, and has the same in Python.
//
// The product of two Gaussians is a sum of Hermite Gaussians around one place (McMurchie and Davidson, 1978),
// so each pair of shells is worked out once, and all integrals are sums over products of pairs.

#include <algorithm>
#include <array>
#include <cmath>

#include "float_math.hpp"
#include "parallel.hpp"
#include "python.hpp"

namespace ash {
namespace {

constexpr double PI = 3.141592653589793;
constexpr int TOP = 18;                  // the largest degree of Hermite Gaussians: four shells up to g, and a slope
constexpr int SHELL = 4;                 // the largest l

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

std::vector<View> views(PyObject* list, std::size_t size) {
    Ref all(PySequence_Tuple(list));
    std::vector<View> out;
    for (Py_ssize_t i = 0; i < PyTuple_Size(all.get()); i++) {
        out.push_back(view(PyTuple_GetItem(all.get(), i)));
        if (out.back().size != size) throw std::invalid_argument("the sizes don't fit");
    }
    return out;
}

PyObject* list_of_bytes(std::vector<std::vector<double>>& items) {
    return list_of(items, [](const std::vector<double>& x) { return bytes_of(x); });
}

// ----- Hermite Gaussians -----

constexpr std::size_t count_of(int degree) { return (std::size_t)((degree + 1) * (degree + 2) * (degree + 3) / 6); }

struct Hermites {                        // (t, u, v), sorted by t + u + v
    std::array<std::array<int, 3>, count_of(TOP)> powers;
    int place[TOP + 1][TOP + 1][TOP + 1];
    struct Step { int axis, one, two; double factor; };
    std::array<Step, count_of(TOP)> steps;       // how one comes from those of lower degree
    std::vector<int> sums;                       // the place of the sum of two, for degrees up to TOP/2
    static constexpr int HALF = TOP / 2;
    static constexpr std::size_t WIDE = count_of(HALF);

    Hermites() : sums(WIDE * WIDE) {
        std::size_t k = 0;
        for (int degree = 0; degree <= TOP; degree++)
            for (int t = degree; t >= 0; t--)
                for (int u = degree - t; u >= 0; u--) powers[k] = {t, u, degree - t - u}, place[t][u][degree - t - u] = (int)k++;
        for (k = 1; k < powers.size(); k++) {
            std::array<int, 3> p = powers[k];
            const int axis = p[0] ? 0 : p[1] ? 1 : 2;
            p[axis]--;
            Step& s = steps[k];
            s.axis = axis, s.one = at(p), s.factor = p[axis], s.two = 0;
            if (p[axis]) p[axis]--, s.two = at(p);
        }
        for (std::size_t i = 0; i < WIDE; i++)
            for (std::size_t j = 0; j < WIDE; j++)
                sums[i * WIDE + j] = place[powers[i][0] + powers[j][0]][powers[i][1] + powers[j][1]][powers[i][2] + powers[j][2]];
    }
    int at(const std::array<int, 3>& p) const { return place[p[0]][p[1]][p[2]]; }
};

const Hermites& hermites() {
    static const Hermites table;
    return table;
}

// The integral of x^(2m)*exp(-T*x^2) from 0 to 1, for all m up to some number.
class Boys {
public:
    Boys() : table_((std::size_t)ROWS * WIDTH) {
        for (int k = 0; k < ROWS; k++) {
            const double T = k * STEP, e = flt::exp(-T);
            for (int m = 0; m < WIDTH; m++) {
                double term = 1.0 / (2 * m + 1), sum = term;
                for (int i = 1; term > 1e-18 * sum; i++) term *= 2 * T / (2 * m + 2 * i + 1), sum += term;
                table_[(std::size_t)(k * WIDTH + m)] = e * sum;
            }
        }
    }
    void operator()(double T, int top, double* out) const {
        if (T < (ROWS - 1) * STEP) {
            const int k = (int)(T / STEP + 0.5);
            const double d = k * STEP - T, *row = &table_[(std::size_t)(k * WIDTH + top)];
            double sum = row[7];
            for (int i = 6; i >= 0; i--) sum = row[i] + d / (i + 1) * sum;
            out[top] = sum;
            if (!top) return;
            const double e = flt::exp(-T);
            for (int m = top - 1; m >= 0; m--) out[m] = (2 * T * out[m + 1] + e) / (2 * m + 1);
        } else {
            const double e = T < 700 ? flt::exp(-T) : 0;
            out[0] = 0.5 * std::sqrt(PI / T);
            for (int m = 0; m < top; m++) out[m + 1] = ((2 * m + 1) * out[m] - e) / (2 * T);
        }
    }

private:
    static constexpr int ROWS = 451, WIDTH = TOP + 8;
    static constexpr double STEP = 0.1;
    std::vector<double> table_;
};

const Boys& boys() {
    static const Boys table;
    return table;
}

// The slopes of all degrees up to top of factor*F_0(p*R^2), which are the integrals of Hermite Gaussians over 1/r.
void coulomb(int top, double p, const double* R, double factor, double* out) {
    const Hermites& h = hermites();
    double F[TOP + 1], other[count_of(TOP)];
    boys()(p * (R[0] * R[0] + R[1] * R[1] + R[2] * R[2]), top, F);
    double scale = factor;
    for (int n = 0; n <= top; n++) F[n] *= scale, scale *= -2 * p;
    double *now = top % 2 ? other : out, *next = top % 2 ? out : other;
    now[0] = F[top];
    for (int n = top - 1; n >= 0; n--) {
        next[0] = F[n];
        for (std::size_t k = 1; k < count_of(top - n); k++) {
            const Hermites::Step& s = h.steps[k];
            next[k] = R[s.axis] * now[s.one] + s.factor * now[s.two];
        }
        std::swap(now, next);
    }
}

// ----- shells -----

struct Shell {
    int l;
    std::size_t functions, powers, atom, first;
    double at[3];
    std::vector<double> a, c, mix;       // exponents, factors, and functions as sums of x^i*y^j*z^k
};

std::vector<Shell> read_shells(PyObject* o) {
    const View v = view(o);
    std::vector<Shell> out;
    std::size_t k = 0, first = 0;
    const auto take = [&](std::size_t n) {
        if (n > v.size - k) throw std::invalid_argument("the shells are cut off");
        const double* p = v.data + k;
        k += n;
        return p;
    };
    while (k < v.size) {
        const double* head = take(7);
        Shell s;
        if (!(head[0] >= 0 && head[0] <= SHELL && head[1] >= 1 && head[1] <= 15 && head[6] >= 1 && head[6] <= 1e6)) throw std::invalid_argument("not a shell");
        s.l = (int)head[0], s.functions = (std::size_t)head[1], s.atom = (std::size_t)head[2], s.first = first;
        s.powers = (std::size_t)((s.l + 1) * (s.l + 2) / 2);
        std::copy_n(head + 3, 3, s.at);
        const std::size_t n = (std::size_t)head[6];
        const double* p = take(n);
        s.a.assign(p, p + n);
        p = take(n);
        s.c.assign(p, p + n);
        p = take(s.functions * s.powers);
        s.mix.assign(p, p + s.functions * s.powers);
        first += s.functions;
        out.push_back(std::move(s));
    }
    if (out.empty()) throw std::invalid_argument("there are no shells");
    return out;
}

std::size_t functions_of(const std::vector<Shell>& shells) { return shells.back().first + shells.back().functions; }

struct Powers { int p[3]; };

const std::vector<Powers>& powers_of(int l) {
    static const std::vector<std::vector<Powers>> all = [] {
        std::vector<std::vector<Powers>> out;
        for (int d = 0; d <= SHELL; d++) {
            out.emplace_back();
            for (int x = d; x >= 0; x--)
                for (int y = d - x; y >= 0; y--) out.back().push_back({{x, y, d - x - y}});
        }
        return out;
    }();
    return all[(std::size_t)l];
}

// Products of two Gaussians along one axis as sums of Hermite Gaussians: E[i][j][t].
struct Axis {
    double E[SHELL + 3][SHELL + 4][2 * SHELL + 6];
    Axis(int la, int lb, double a, double b, double A, double B) {
        const double p = a + b, P = (a * A + b * B) / p;
        std::fill_n(&E[0][0][0], sizeof(E) / sizeof(double), 0.0);
        E[0][0][0] = flt::exp(-a * b / p * (A - B) * (A - B));
        const auto up = [&](const double* from, double* to, double shift, int degree) {
            for (int t = 0; t <= degree + 1; t++)
                to[t] = (t ? from[t - 1] / (2 * p) : 0) + shift * from[t] + (t + 1) * from[t + 1];
        };
        for (int i = 0; i < la; i++) up(E[i][0], E[i + 1][0], P - A, i);
        for (int i = 0; i <= la; i++)
            for (int j = 0; j < lb; j++) up(E[i][j], E[i][j + 1], P - B, i + j);
    }
};

// A pair of shells: for each pair of exponents its center, and the functions as sums of Hermite Gaussians. With slopes there are three sets of
// them, for moving the first shell along x, y and z.
struct Pair {
    std::size_t a, b, functions;
    int degree;
    bool slopes;
    struct Part { double p, at[3]; };
    std::vector<Part> parts;
    std::vector<double> numbers;         // [part][axis][function][Hermite]
    std::vector<double> turned;          // [part][Hermite][function], with the signs for the second pair
    double bound = 0;
    std::size_t sets() const { return slopes ? 3 : 1; }
    const double* of(std::size_t part) const { return &numbers[part * sets() * functions * count_of(degree)]; }
};

// matrix (rows of functions, by powers) times the middle side of in[before][powers][after], added to out
void mixed(const std::vector<double>& mix, std::size_t functions, std::size_t powers, std::size_t before, std::size_t after, const double* in, double* out) {
    for (std::size_t x = 0; x < before; x++)
        for (std::size_t f = 0; f < functions; f++)
            for (std::size_t c = 0; c < powers; c++)
                if (const double w = mix[f * powers + c]; w != 0)
                    for (std::size_t k = 0; k < after; k++) out[(x * functions + f) * after + k] += w * in[(x * powers + c) * after + k];
}

// x^i*exp(-a*x^2) moved along its axis: 2a*x^(i+1) - i*x^(i-1)
double moved(const Axis& x, int i, int j, int t, double a) { return 2 * a * x.E[i + 1][j][t] - (i ? i * x.E[i - 1][j][t] : 0); }

Pair make_pair(const std::vector<Shell>& shells, std::size_t ia, std::size_t ib, bool slopes) {
    const Shell &A = shells[ia], &B = shells[ib];
    const Hermites& h = hermites();
    Pair out;
    out.a = ia, out.b = ib, out.functions = A.functions * B.functions, out.degree = A.l + B.l + slopes, out.slopes = slopes;
    const std::size_t width = count_of(out.degree);
    const auto &pa = powers_of(A.l), &pb = powers_of(B.l);
    double apart = 0;
    for (int k = 0; k < 3; k++) apart += (A.at[k] - B.at[k]) * (A.at[k] - B.at[k]);
    std::vector<double> plain(pa.size() * pb.size() * width), half(A.functions * pb.size() * width);
    for (std::size_t i = 0; i < A.a.size(); i++)
        for (std::size_t j = 0; j < B.a.size(); j++) {
            const double a = A.a[i], b = B.a[j], p = a + b, c = A.c[i] * B.c[j];
            if (a * b / p * apart > 90 || std::fabs(c) * flt::exp(-a * b / p * apart) < 1e-18) continue;
            Pair::Part part{p, {}};
            for (int k = 0; k < 3; k++) part.at[k] = (a * A.at[k] + b * B.at[k]) / p;
            out.parts.push_back(part);
            const Axis x[3] = {{A.l + slopes, B.l, a, b, A.at[0], B.at[0]}, {A.l + slopes, B.l, a, b, A.at[1], B.at[1]}, {A.l + slopes, B.l, a, b, A.at[2], B.at[2]}};
            for (int move = 0; move < (slopes ? 3 : 1); move++) {
                std::fill(plain.begin(), plain.end(), 0.0);
                for (std::size_t m = 0; m < pa.size(); m++)
                    for (std::size_t n = 0; n < pb.size(); n++) {
                        double* to = &plain[(m * pb.size() + n) * width];
                        const int *u = pa[m].p, *v = pb[n].p;
                        double e[3][2 * SHELL + 3];
                        int top[3];
                        for (int k = 0; k < 3; k++) {
                            const bool here = slopes && move == k;
                            top[k] = u[k] + v[k] + here;
                            for (int t = 0; t <= top[k]; t++) e[k][t] = here ? moved(x[k], u[k], v[k], t, a) : x[k].E[u[k]][v[k]][t];
                        }
                        for (int t = 0; t <= top[0]; t++)
                            for (int s = 0; s <= top[1]; s++)
                                for (int r = 0; r <= top[2]; r++) to[h.place[t][s][r]] = c * e[0][t] * e[1][s] * e[2][r];
                    }
                const std::size_t from = out.numbers.size();
                out.numbers.resize(from + out.functions * width, 0.0);
                std::fill(half.begin(), half.end(), 0.0);
                mixed(A.mix, A.functions, A.powers, 1, pb.size() * width, plain.data(), half.data());
                mixed(B.mix, B.functions, B.powers, A.functions, width, half.data(), &out.numbers[from]);
            }
        }
    if (!slopes) {
        out.turned.resize(out.numbers.size());
        for (std::size_t q = 0; q < out.parts.size(); q++)
            for (std::size_t f = 0; f < out.functions; f++)
                for (std::size_t k = 0; k < width; k++) {
                    const auto& t = h.powers[k];
                    out.turned[(q * width + k) * out.functions + f] = ((t[0] + t[1] + t[2]) % 2 ? -1 : 1) * out.numbers[(q * out.functions + f) * width + k];
                }
    }
    return out;
}

// out[axis][first pair of functions][second pair of functions]
void repel(const Pair& ab, const Pair& cd, std::vector<double>& out) {
    const Hermites& h = hermites();
    const std::size_t left = count_of(ab.degree), right = count_of(cd.degree), n = cd.functions, many = ab.sets() * ab.functions;
    out.assign(many * n, 0.0);
    double R[count_of(TOP)];
    std::vector<double> half(left * n);
    for (std::size_t i = 0; i < ab.parts.size(); i++) {
        const Pair::Part& P = ab.parts[i];
        std::fill(half.begin(), half.end(), 0.0);
        for (std::size_t j = 0; j < cd.parts.size(); j++) {
            const Pair::Part& Q = cd.parts[j];
            const double way[3] = {P.at[0] - Q.at[0], P.at[1] - Q.at[1], P.at[2] - Q.at[2]};
            coulomb(ab.degree + cd.degree, P.p * Q.p / (P.p + Q.p), way, 34.986836655249725 / (P.p * Q.p * std::sqrt(P.p + Q.p)), R);      // 2*pi^(5/2)
            const double* from = &cd.turned[j * right * n];
            for (std::size_t k = 0; k < left; k++) {
                const int* sum = &h.sums[k * Hermites::WIDE];
                double* to = &half[k * n];
                for (std::size_t m = 0; m < right; m++) {
                    const double r = R[sum[m]];
                    for (std::size_t f = 0; f < n; f++) to[f] += r * from[m * n + f];
                }
            }
        }
        const double* numbers = ab.of(i);
        for (std::size_t f = 0; f < many; f++)
            for (std::size_t k = 0; k < left; k++)
                if (const double e = numbers[f * left + k]; e != 0)
                    for (std::size_t g = 0; g < n; g++) out[f * n + g] += e * half[k * n + g];
    }
}

double largest(const std::vector<double>& x) {
    double most = 0;
    for (double v : x) most = std::max(most, std::fabs(v));
    return most;
}

std::vector<Pair> all_pairs(const std::vector<Shell>& shells, bool bounds) {
    std::vector<std::pair<std::size_t, std::size_t>> names;
    for (std::size_t a = 0; a < shells.size(); a++)
        for (std::size_t b = 0; b <= a; b++) names.push_back({a, b});
    std::vector<Pair> out(names.size());
    in_parallel(names.size(), 2e4 * (double)names.size(), [&](std::size_t k) {
        out[k] = make_pair(shells, names[k].first, names[k].second, false);
        if (bounds) {
            std::vector<double> own;
            repel(out[k], out[k], own);
            out[k].bound = std::sqrt(largest(own));
        }
    });
    return out;
}

std::size_t triangle(std::size_t i, std::size_t j) { return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i; }

// ----- one electron -----

struct Charge { double at[3], size; };

std::vector<Charge> read_charges(PyObject* o) {
    const View v = view(o);
    if (v.size % 4) throw std::invalid_argument("a charge is (x, y, z, size)");
    std::vector<Charge> out(v.size / 4);
    for (std::size_t k = 0; k < out.size(); k++) out[k] = {{v.data[4 * k], v.data[4 * k + 1], v.data[4 * k + 2]}, v.data[4 * k + 3]};
    return out;
}

// Overlaps, motion, and x, y, z of two shells, and with slopes the first two for moving the first shell: [kind][function a][function b]
std::vector<double> simple(const Shell& A, const Shell& B, bool slopes) {
    const auto &pa = powers_of(A.l), &pb = powers_of(B.l);
    const std::size_t kinds = slopes ? 6 : 5, size = pa.size() * pb.size();
    std::vector<double> plain(kinds * size), half(kinds * A.functions * pb.size()), out(kinds * A.functions * B.functions);
    for (std::size_t i = 0; i < A.a.size(); i++)
        for (std::size_t j = 0; j < B.a.size(); j++) {
            const double a = A.a[i], b = B.a[j], p = a + b, c = A.c[i] * B.c[j] * (PI / p) * std::sqrt(PI / p);
            const Axis x[3] = {{A.l + 1, B.l + 2, a, b, A.at[0], B.at[0]}, {A.l + 1, B.l + 2, a, b, A.at[1], B.at[1]}, {A.l + 1, B.l + 2, a, b, A.at[2], B.at[2]}};
            const auto motion = [&](int k, int u, int v) {
                return -2 * b * b * x[k].E[u][v + 2][0] + b * (2 * v + 1) * x[k].E[u][v][0] - (v > 1 ? 0.5 * v * (v - 1) * x[k].E[u][v - 2][0] : 0);
            };
            for (std::size_t m = 0; m < pa.size(); m++)
                for (std::size_t n = 0; n < pb.size(); n++) {
                    const int *u = pa[m].p, *v = pb[n].p;
                    const auto put = [&](std::size_t kind, double value) { plain[(kind * pa.size() + m) * pb.size() + n] += c * value; };
                    double s[3], t[3];
                    for (int k = 0; k < 3; k++) s[k] = x[k].E[u[k]][v[k]][0], t[k] = motion(k, u[k], v[k]);
                    if (slopes) {
                        for (int k = 0; k < 3; k++) {
                            double S[3] = {s[0], s[1], s[2]}, T[3] = {t[0], t[1], t[2]};
                            S[k] = moved(x[k], u[k], v[k], 0, a);
                            T[k] = 2 * a * motion(k, u[k] + 1, v[k]) - (u[k] ? u[k] * motion(k, u[k] - 1, v[k]) : 0);
                            put((std::size_t)k, S[0] * S[1] * S[2]);
                            put((std::size_t)k + 3, T[0] * S[1] * S[2] + S[0] * T[1] * S[2] + S[0] * S[1] * T[2]);
                        }
                        continue;
                    }
                    put(0, s[0] * s[1] * s[2]);
                    put(1, t[0] * s[1] * s[2] + s[0] * t[1] * s[2] + s[0] * s[1] * t[2]);
                    for (int k = 0; k < 3; k++) {
                        const double P = (a * A.at[k] + b * B.at[k]) / p;
                        put((std::size_t)k + 2, (x[k].E[u[k]][v[k]][1] + P * s[k]) * s[(k + 1) % 3] * s[(k + 2) % 3]);
                    }
                }
        }
    mixed(A.mix, A.functions, A.powers, kinds, pb.size(), plain.data(), half.data());
    mixed(B.mix, B.functions, B.powers, kinds * A.functions, 1, half.data(), out.data());
    return out;
}

PyObject* run_one(PyObject*, PyObject* args) {   // shells, charges: [overlaps, motion, attraction, x, y, z]
    return guard([&]() -> PyObject* {
        PyObject *first, *second;
        if (!PyArg_ParseTuple(args, "OO", &first, &second)) return nullptr;
        const std::vector<Shell> shells = read_shells(first);
        const std::vector<Charge> charges = read_charges(second);
        const std::size_t n = functions_of(shells);
        std::vector<std::vector<double>> out(6, std::vector<double>(n * n));
        const std::vector<Pair> pairs = all_pairs(shells, false);
        in_parallel(pairs.size(), 2e4 * (double)(pairs.size() * (charges.size() + 1)), [&](std::size_t k) {
            const Pair& pair = pairs[k];
            const Shell &A = shells[pair.a], &B = shells[pair.b];
            const std::vector<double> plain = simple(A, B, false);
            const std::size_t width = count_of(pair.degree);
            std::vector<double> V(pair.functions);
            double R[count_of(TOP)];
            for (std::size_t q = 0; q < pair.parts.size(); q++) {
                const Pair::Part& P = pair.parts[q];
                const double* numbers = pair.of(q);
                for (const Charge& C : charges) {
                    const double way[3] = {P.at[0] - C.at[0], P.at[1] - C.at[1], P.at[2] - C.at[2]};
                    coulomb(pair.degree, P.p, way, -C.size * 2 * PI / P.p, R);
                    for (std::size_t f = 0; f < pair.functions; f++)
                        for (std::size_t t = 0; t < width; t++) V[f] += numbers[f * width + t] * R[t];
                }
            }
            for (std::size_t i = 0; i < A.functions; i++)
                for (std::size_t j = 0; j < B.functions; j++) {
                    const std::size_t f = i * B.functions + j, one = (A.first + i) * n + B.first + j, two = (B.first + j) * n + A.first + i;
                    for (std::size_t kind = 0; kind < 5; kind++) out[kind < 2 ? kind : kind + 1][one] = out[kind < 2 ? kind : kind + 1][two] = plain[kind * pair.functions + f];
                    out[2][one] = out[2][two] = V[f];
                }
        });
        return list_of_bytes(out);
    });
}

// ----- two electrons -----

PyObject* run_repulsion(PyObject*, PyObject* args) {   // shells: (ij|kl) for i >= j, k >= l and ij >= kl
    return guard([&]() -> PyObject* {
        PyObject* first;
        if (!PyArg_ParseTuple(args, "O", &first)) return nullptr;
        const std::vector<Shell> shells = read_shells(first);
        const std::size_t n = functions_of(shells), m = n * (n + 1) / 2;
        std::vector<Pair> pairs = all_pairs(shells, true);
        std::sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) { return x.bound > y.bound; });
        Ref made(PyBytes_FromStringAndSize(nullptr, (Py_ssize_t)(m * (m + 1) / 2 * sizeof(double))));
        double* out = reinterpret_cast<double*>(PyBytes_AsString(made.get()));
        std::fill_n(out, m * (m + 1) / 2, 0.0);
        const std::size_t count = pairs.size();
        in_parallel(count, 3e3 * (double)count * (double)count, [&](std::size_t job) {
            const std::size_t k = count - 1 - job;                                // the longest rows first
            const Pair& ab = pairs[k];
            const Shell &A = shells[ab.a], &B = shells[ab.b];
            std::vector<double> block;
            for (std::size_t other = 0; other <= k; other++) {
                const Pair& cd = pairs[other];
                if (ab.bound * cd.bound < 1e-13) break;
                if (other % 16 == 0) check_interrupt();
                repel(ab, cd, block);
                const Shell &C = shells[cd.a], &D = shells[cd.b];
                const double* value = block.data();
                for (std::size_t i = 0; i < A.functions; i++)
                    for (std::size_t j = 0; j < B.functions; j++) {
                        const std::size_t ij = triangle(A.first + i, B.first + j);
                        for (std::size_t p = 0; p < C.functions; p++)
                            for (std::size_t q = 0; q < D.functions; q++) out[triangle(ij, triangle(C.first + p, D.first + q))] = *value++;
                    }
            }
        });
        return made.release();
    });
}

PyObject* run_fields(PyObject*, PyObject* args) {   // integrals, n, [densities]: for each the repulsion J and the exchange K
    return guard([&]() -> PyObject* {
        PyObject *first, *second;
        Py_ssize_t given;
        if (!PyArg_ParseTuple(args, "OnO", &first, &given, &second)) return nullptr;
        const View V = view(first);
        const std::size_t n = (std::size_t)given, m = n * (n + 1) / 2;
        if (given < 1 || V.size != m * (m + 1) / 2) throw std::invalid_argument("the sizes don't fit");
        const std::vector<View> D = views(second, n * n);
        std::vector<std::vector<double>> out(2 * D.size(), std::vector<double>(n * n));
        std::vector<std::size_t> row(m);
        for (std::size_t i = 0, k = 0; i < n; i++)
            for (std::size_t j = 0; j <= i; j++) row[k++] = i;
        const std::size_t jobs = std::min(m, 2 * cores());
        std::vector<std::vector<double>> parts(jobs);
        in_parallel(jobs, 4.0 * (double)V.size * (double)D.size(), [&](std::size_t job) {
            std::vector<double>& part = parts[job];
            part.assign(D.size() * (m + n * n), 0.0);
            for (std::size_t ij = job; ij < m; ij += jobs) {
                const std::size_t i = row[ij], j = ij - i * (i + 1) / 2;
                const double* v = V.data + ij * (ij + 1) / 2;
                for (std::size_t d = 0; d < D.size(); d++) {
                    const double* P = D[d].data;
                    double *J = &part[d * (m + n * n)], *K = J + m, sum = 0;
                    const double here = P[i * n + j] * (i == j ? 1 : 2), half = i == j ? 0.5 : 1;
                    for (std::size_t k = 0, kl = 0; kl <= ij; k++)
                        for (std::size_t l = 0; l <= k && kl <= ij; l++, kl++) {
                            const double x = v[kl];
                            if (x == 0) continue;
                            sum += x * P[k * n + l] * (k == l ? 1 : 2);
                            if (kl != ij) J[kl] += x * here;
                            const double w = x * half * (k == l ? 0.5 : 1) * (kl == ij ? 0.5 : 1);
                            K[i * n + k] += w * P[j * n + l];
                            K[i * n + l] += w * P[j * n + k];
                            K[j * n + k] += w * P[i * n + l];
                            K[j * n + l] += w * P[i * n + k];
                        }
                    J[ij] += sum;
                }
            }
        });
        for (std::size_t d = 0; d < D.size(); d++)
            for (const std::vector<double>& part : parts) {
                const double *J = &part[d * (m + n * n)], *K = J + m;
                for (std::size_t i = 0; i < n; i++)
                    for (std::size_t j = 0; j < n; j++) out[2 * d][i * n + j] += J[triangle(i, j)], out[2 * d + 1][i * n + j] += K[i * n + j] + K[j * n + i];
            }
        return list_of_bytes(out);
    });
}

// out[i][j] = the sum of left[i][k]*V[k][l]*right[j][l] for i >= j if they are the same, as a list
PyObject* run_orbital(PyObject*, PyObject* args) {   // integrals, n, orbitals, orbitals: (pq|rs) for p >= q of the first and r >= s of the second
    return guard([&]() -> PyObject* {
        PyObject *first, *second, *third;
        Py_ssize_t given;
        if (!PyArg_ParseTuple(args, "OnOO", &first, &given, &second, &third)) return nullptr;
        const View V = view(first), L = view(second), R = view(third);
        const std::size_t n = (std::size_t)given, m = n * (n + 1) / 2;
        if (given < 1 || V.size != m * (m + 1) / 2 || L.size % n || R.size % n) throw std::invalid_argument("the sizes don't fit");
        const std::size_t a = L.size / n, b = R.size / n, pa = a * (a + 1) / 2, pb = b * (b + 1) / 2;
        const auto turn = [n](const double* square, const View& C, std::size_t count, std::vector<double>& work, double* to, std::size_t step) {
            work.assign(count * n, 0.0);
            for (std::size_t i = 0; i < count; i++)
                for (std::size_t k = 0; k < n; k++)
                    if (const double c = C.data[i * n + k]; c != 0)
                        for (std::size_t l = 0; l < n; l++) work[i * n + l] += c * square[k * n + l];
            for (std::size_t i = 0, k = 0; i < count; i++)
                for (std::size_t j = 0; j <= i; j++, k++) {
                    double sum = 0;
                    for (std::size_t l = 0; l < n; l++) sum += work[i * n + l] * C.data[j * n + l];
                    to[k * step] = sum;
                }
        };
        std::vector<double> half(pb * m);                                       // [rs][ij]
        in_parallel(m, 1.0 * (double)(m * n * n * b), [&](std::size_t ij) {
            std::vector<double> square(n * n), work;
            for (std::size_t k = 0; k < n; k++)
                for (std::size_t l = 0; l <= k; l++) square[k * n + l] = square[l * n + k] = V.data[triangle(ij, triangle(k, l))];
            turn(square.data(), R, b, work, &half[ij], m);
        });
        std::vector<double> out(pa * pb);
        in_parallel(pb, 1.0 * (double)(pb * n * n * a), [&](std::size_t rs) {
            std::vector<double> square(n * n), work;
            for (std::size_t k = 0; k < n; k++)
                for (std::size_t l = 0; l <= k; l++) square[k * n + l] = square[l * n + k] = half[rs * m + triangle(k, l)];
            turn(square.data(), L, a, work, &out[rs], pb);
        });
        return bytes_of(out);
    });
}

// ----- forces -----

// shells, charges, density, weighted density, [densities of each spin], part of the exchange: the slopes of the energy for each atom
PyObject* run_slopes(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *first, *second, *third, *fourth, *fifth;
        double exchange;
        if (!PyArg_ParseTuple(args, "OOOOOd", &first, &second, &third, &fourth, &fifth, &exchange)) return nullptr;
        const std::vector<Shell> shells = read_shells(first);
        const std::vector<Charge> charges = read_charges(second);
        const std::size_t n = functions_of(shells), atoms = charges.size();
        const View D = view(third), W = view(fourth);
        if (D.size != n * n || W.size != n * n) throw std::invalid_argument("the sizes don't fit");
        for (const Shell& s : shells)
            if (s.atom >= atoms) throw std::invalid_argument("a shell has no atom");
        const std::vector<View> spins = views(fifth, n * n);
        const std::vector<Pair> pairs = all_pairs(shells, true);
        const std::size_t count = shells.size();
        double most = 0;
        for (std::size_t k = 0; k < n * n; k++) most = std::max(most, std::fabs(D.data[k]));
        for (const View& s : spins)
            for (std::size_t k = 0; k < n * n; k++) most = std::max(most, std::fabs(s.data[k]));
        std::vector<std::vector<double>> parts(count * count);
        in_parallel(count * count, 2e4 * (double)(count * count) * (double)pairs.size(), [&](std::size_t job) {
            const std::size_t a = job / count, b = job % count;
            const Shell &A = shells[a], &B = shells[b];
            std::vector<double>& out = parts[job];
            out.assign(3 * atoms, 0.0);
            const Pair ab = make_pair(shells, a, b, true);
            const double bound = pairs[triangle(a, b)].bound;
            const std::vector<double> plain = simple(A, B, true);
            const std::size_t width = count_of(ab.degree);
            for (std::size_t k = 0; k < 3; k++)
                for (std::size_t i = 0; i < A.functions; i++)
                    for (std::size_t j = 0; j < B.functions; j++) {
                        const std::size_t f = i * B.functions + j, at = (A.first + i) * n + B.first + j;
                        out[3 * A.atom + k] += 2 * (D.data[at] * plain[(k + 3) * ab.functions + f] - W.data[at] * plain[k * ab.functions + f]);
                    }
            double R[count_of(TOP)];
            for (std::size_t q = 0; q < ab.parts.size(); q++) {
                const Pair::Part& P = ab.parts[q];
                std::vector<double> total(3 * width);                          // the density as a sum of Hermite Gaussians
                const double* numbers = ab.of(q);
                for (std::size_t k = 0; k < 3; k++)
                    for (std::size_t i = 0; i < A.functions; i++)
                        for (std::size_t j = 0; j < B.functions; j++)
                            for (std::size_t t = 0; t < width; t++)
                                total[k * width + t] += 2 * D.data[(A.first + i) * n + B.first + j] * numbers[((k * A.functions + i) * B.functions + j) * width + t];
                for (std::size_t c = 0; c < atoms; c++) {
                    const Charge& C = charges[c];
                    const double way[3] = {P.at[0] - C.at[0], P.at[1] - C.at[1], P.at[2] - C.at[2]};
                    coulomb(ab.degree, P.p, way, -C.size * 2 * PI / P.p, R);
                    for (std::size_t k = 0; k < 3; k++) {
                        double sum = 0;
                        for (std::size_t t = 0; t < width; t++) sum += total[k * width + t] * R[t];
                        out[3 * A.atom + k] += sum, out[3 * c + k] -= sum;
                    }
                }
            }
            std::vector<double> block, both(ab.functions);
            for (const Pair& cd : pairs) {
                if (bound * cd.bound * most * most < 1e-12) continue;
                check_interrupt();
                repel(ab, cd, block);
                const Shell &C = shells[cd.a], &E = shells[cd.b];
                const double twice = cd.a == cd.b ? 2 : 4;
                for (std::size_t i = 0; i < A.functions; i++)
                    for (std::size_t j = 0; j < B.functions; j++)
                        for (std::size_t p = 0; p < C.functions; p++)
                            for (std::size_t q = 0; q < E.functions; q++) {
                                const std::size_t ai = A.first + i, bj = B.first + j, cp = C.first + p, eq = E.first + q;
                                double w = D.data[ai * n + bj] * D.data[cp * n + eq];
                                for (const View& s : spins)
                                    w -= exchange / 2 * (s.data[ai * n + cp] * s.data[bj * n + eq] + s.data[ai * n + eq] * s.data[bj * n + cp]);
                                w *= twice;
                                for (std::size_t k = 0; k < 3; k++)
                                    out[3 * A.atom + k] += w * block[((k * A.functions + i) * B.functions + j) * cd.functions + p * E.functions + q];
                            }
            }
        });
        std::vector<double> out(3 * atoms);
        for (const std::vector<double>& part : parts)
            for (std::size_t k = 0; k < out.size(); k++) out[k] += part[k];
        return bytes_of(out);
    });
}

// ----- grids -----

constexpr std::size_t TOGETHER = 128;    // points next to each other that one core does together

// The functions at some points, and with order 1 and 2 their slopes along x, y, z and xx, xy, xz, yy, yz, zz: [kind][function][point]
struct Values {
    std::vector<std::size_t> active;     // the functions that aren't 0 here
    std::vector<double> numbers;
    std::size_t count = 0;
    const double* of(std::size_t kind, std::size_t k) const { return &numbers[(kind * active.size() + k) * count]; }
};

void evaluate(const std::vector<Shell>& shells, const double* points, std::size_t count, int order, Values& out) {
    const std::size_t kinds = order == 0 ? 1 : order == 1 ? 4 : 10;
    out.active.clear();
    out.count = count;
    std::vector<std::pair<const Shell*, std::size_t>> near;
    for (const Shell& s : shells) {
        double size = 0;
        for (std::size_t k = 0; k < count && size < 1e-13; k++) {
            double r2 = 0;
            for (int i = 0; i < 3; i++) r2 += (points[3 * k + i] - s.at[i]) * (points[3 * k + i] - s.at[i]);
            const double grow = s.l == 0 ? 1 : flt::exp(0.5 * s.l * flt::log(r2 + 1));
            for (std::size_t i = 0; i < s.a.size(); i++)
                if (s.a[i] * r2 < 45) size = std::max(size, std::fabs(s.c[i]) * grow * flt::exp(-s.a[i] * r2));
        }
        if (size < 1e-13) continue;
        near.push_back({&s, out.active.size()});
        for (std::size_t f = 0; f < s.functions; f++) out.active.push_back(s.first + f);
    }
    const std::size_t n = out.active.size();
    out.numbers.assign(kinds * n * count, 0.0);
    for (const auto& item : near) {
        const Shell& s = *item.first;
        const auto& powers = powers_of(s.l);
        for (std::size_t k = 0; k < count; k++) {
            double x[3], r2 = 0, g[3] = {0, 0, 0}, up[3][SHELL + 1];
            for (int i = 0; i < 3; i++) {
                x[i] = points[3 * k + i] - s.at[i], r2 += x[i] * x[i];
                up[i][0] = 1;
                for (int p = 0; p < s.l; p++) up[i][p + 1] = up[i][p] * x[i];
            }
            for (std::size_t i = 0; i < s.a.size(); i++) {
                if (s.a[i] * r2 > 700) continue;
                const double e = s.c[i] * flt::exp(-s.a[i] * r2);
                g[0] += e, g[1] -= 2 * s.a[i] * e, g[2] += 4 * s.a[i] * s.a[i] * e;
            }
            for (std::size_t c = 0; c < powers.size(); c++) {
                const int* p = powers[c].p;
                double value[10], P[3], one[3] = {0, 0, 0};
                for (int i = 0; i < 3; i++) P[i] = up[i][p[i]];
                const double all = P[0] * P[1] * P[2];
                value[0] = all * g[0];
                if (order) {
                    for (int i = 0; i < 3; i++) {
                        one[i] = p[i] ? p[i] * up[i][p[i] - 1] * P[(i + 1) % 3] * P[(i + 2) % 3] : 0;
                        value[1 + i] = one[i] * g[0] + all * x[i] * g[1];
                    }
                }
                if (order > 1) {
                    int kind = 4;
                    for (int i = 0; i < 3; i++)
                        for (int j = i; j < 3; j++) {
                            double two;
                            if (i == j)
                                two = p[i] > 1 ? p[i] * (p[i] - 1) * up[i][p[i] - 2] * P[(i + 1) % 3] * P[(i + 2) % 3] : 0;
                            else
                                two = p[i] && p[j] ? p[i] * up[i][p[i] - 1] * p[j] * up[j][p[j] - 1] * P[3 - i - j] : 0;
                            value[kind++] = two * g[0] + (one[i] * x[j] + one[j] * x[i] + (i == j ? all : 0)) * g[1] + all * x[i] * x[j] * g[2];
                        }
                }
                for (std::size_t f = 0; f < s.functions; f++)
                    if (const double w = s.mix[f * powers.size() + c]; w != 0)
                        for (std::size_t kind = 0; kind < kinds; kind++) out.numbers[(kind * n + item.second + f) * count + k] += w * value[kind];
            }
        }
    }
}

// out[i][point] = the sum of M[active i][active j]*values[j][point]
void times(const View& M, std::size_t n, const Values& v, std::size_t kind, std::vector<double>& out) {
    const std::size_t m = v.active.size();
    out.assign(m * v.count, 0.0);
    for (std::size_t i = 0; i < m; i++)
        for (std::size_t j = 0; j < m; j++) {
            const double w = M.data[v.active[i] * n + v.active[j]], *from = v.of(kind, j);
            double* to = &out[i * v.count];
            for (std::size_t k = 0; k < v.count; k++) to[k] += w * from[k];
        }
}

PyObject* run_values(PyObject*, PyObject* args) {   // shells, points: all functions at each point
    return guard([&]() -> PyObject* {
        PyObject *first, *second;
        if (!PyArg_ParseTuple(args, "OO", &first, &second)) return nullptr;
        const std::vector<Shell> shells = read_shells(first);
        const View points = view(second);
        const std::size_t n = functions_of(shells), count = points.size / 3, jobs = (count + TOGETHER - 1) / TOGETHER;
        std::vector<double> out(n * count);
        in_parallel(jobs, 50.0 * (double)(n * count), [&](std::size_t job) {
            const std::size_t from = job * TOGETHER, here = std::min(TOGETHER, count - from);
            Values v;
            evaluate(shells, points.data + 3 * from, here, 0, v);
            for (std::size_t i = 0; i < v.active.size(); i++)
                for (std::size_t k = 0; k < here; k++) out[(from + k) * n + v.active[i]] = v.of(0, i)[k];
        });
        return bytes_of(out);
    });
}

PyObject* run_density(PyObject*, PyObject* args) {   // shells, points, [densities], slopes too?: for each [density, and its slopes]
    return guard([&]() -> PyObject* {
        PyObject *first, *second, *third;
        int slopes;
        if (!PyArg_ParseTuple(args, "OOOp", &first, &second, &third, &slopes)) return nullptr;
        const std::vector<Shell> shells = read_shells(first);
        const View points = view(second);
        const std::size_t n = functions_of(shells), count = points.size / 3, jobs = (count + TOGETHER - 1) / TOGETHER, kinds = slopes ? 4 : 1;
        const std::vector<View> D = views(third, n * n);
        std::vector<std::vector<double>> out(D.size() * kinds, std::vector<double>(count));
        in_parallel(jobs, 2.0 * (double)(n * n) * (double)(count * D.size()), [&](std::size_t job) {
            const std::size_t from = job * TOGETHER, here = std::min(TOGETHER, count - from);
            Values v;
            std::vector<double> half;
            evaluate(shells, points.data + 3 * from, here, slopes ? 1 : 0, v);
            for (std::size_t d = 0; d < D.size(); d++) {
                times(D[d], n, v, 0, half);
                for (std::size_t kind = 0; kind < kinds; kind++)
                    for (std::size_t i = 0; i < v.active.size(); i++)
                        for (std::size_t k = 0; k < here; k++) out[d * kinds + kind][from + k] += (kind ? 2 : 1) * half[i * here + k] * v.of(kind, i)[k];
            }
        });
        return list_of_bytes(out);
    });
}

// shells, points, [v] or [v, vx, vy, vz]: the integrals of v*f*g + (vx, vy, vz)*(the slope of f*g), where the weights are in v
PyObject* run_potential(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *first, *second, *third;
        if (!PyArg_ParseTuple(args, "OOO", &first, &second, &third)) return nullptr;
        const std::vector<Shell> shells = read_shells(first);
        const View points = view(second);
        const std::size_t n = functions_of(shells), count = points.size / 3, jobs = (count + TOGETHER - 1) / TOGETHER;
        const std::vector<View> V = views(third, count);
        if (V.size() != 1 && V.size() != 4) throw std::invalid_argument("needs 1 or 4 lists");
        const std::size_t groups = std::max<std::size_t>(1, std::min(jobs, 2 * cores()));
        std::vector<std::vector<double>> parts(groups);
        in_parallel(groups, 2.0 * (double)(n * n) * (double)count, [&](std::size_t group) {
            std::vector<double>& part = parts[group];
            part.assign(n * n, 0.0);
            Values v;
            std::vector<double> half;
            for (std::size_t job = group; job < jobs; job += groups) {
                const std::size_t from = job * TOGETHER, here = std::min(TOGETHER, count - from);
                evaluate(shells, points.data + 3 * from, here, V.size() == 4 ? 1 : 0, v);
                const std::size_t m = v.active.size();
                half.assign(m * here, 0.0);
                for (std::size_t kind = 0; kind < V.size(); kind++)
                    for (std::size_t i = 0; i < m; i++)
                        for (std::size_t k = 0; k < here; k++) half[i * here + k] += (kind ? 1 : 0.5) * V[kind].data[from + k] * v.of(kind, i)[k];
                for (std::size_t i = 0; i < m; i++)
                    for (std::size_t j = 0; j < m; j++) {
                        double sums[4] = {0, 0, 0, 0};
                        const double *x = v.of(0, i), *y = &half[j * here];
                        std::size_t k = 0;
                        for (; k + 4 <= here; k += 4)
                            for (std::size_t q = 0; q < 4; q++) sums[q] += x[k + q] * y[k + q];
                        for (; k < here; k++) sums[0] += x[k] * y[k];
                        part[v.active[i] * n + v.active[j]] += (sums[0] + sums[1]) + (sums[2] + sums[3]);
                    }
            }
        });
        std::vector<double> out(n * n);
        for (const std::vector<double>& part : parts)
            if (!part.empty())
                for (std::size_t i = 0; i < n; i++)
                    for (std::size_t j = 0; j < n; j++) out[i * n + j] += part[i * n + j] + part[j * n + i];
        return bytes_of(out);
    });
}

// The same, a density and the number of atoms: the slopes of that energy for each atom
PyObject* run_grid_slopes(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *first, *second, *third, *fourth;
        Py_ssize_t given;
        if (!PyArg_ParseTuple(args, "OOOOn", &first, &second, &third, &fourth, &given)) return nullptr;
        const std::vector<Shell> shells = read_shells(first);
        const View points = view(second), D = view(fourth);
        const std::size_t n = functions_of(shells), count = points.size / 3, jobs = (count + TOGETHER - 1) / TOGETHER, atoms = (std::size_t)given;
        const std::vector<View> V = views(third, count);
        if ((V.size() != 1 && V.size() != 4) || D.size != n * n) throw std::invalid_argument("the sizes don't fit");
        std::vector<std::size_t> owner;
        for (const Shell& s : shells) {
            if (s.atom >= atoms) throw std::invalid_argument("a shell has no atom");
            owner.insert(owner.end(), s.functions, s.atom);
        }
        std::vector<std::vector<double>> parts(jobs);
        in_parallel(jobs, 4.0 * (double)(n * n) * (double)count, [&](std::size_t job) {
            const std::size_t from = job * TOGETHER, here = std::min(TOGETHER, count - from);
            static constexpr int second_kind[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
            std::vector<double>& part = parts[job];
            part.assign(3 * atoms, 0.0);
            Values v;
            std::vector<double> half, other;
            evaluate(shells, points.data + 3 * from, here, V.size() == 4 ? 2 : 1, v);
            times(D, n, v, 0, half);
            for (std::size_t i = 0; i < v.active.size(); i++)
                for (std::size_t a = 0; a < 3; a++) {
                    double sum = 0;
                    for (std::size_t k = 0; k < here; k++) sum += V[0].data[from + k] * v.of(1 + a, i)[k] * half[i * here + k];
                    for (std::size_t b = 0; b + 1 < V.size(); b++)
                        for (std::size_t k = 0; k < here; k++)
                            sum += V[1 + b].data[from + k] * v.of((std::size_t)second_kind[a][b], i)[k] * half[i * here + k];
                    part[3 * owner[v.active[i]] + a] -= 2 * sum;
                }
            for (std::size_t b = 0; b + 1 < V.size(); b++) {
                times(D, n, v, 1 + b, other);
                for (std::size_t i = 0; i < v.active.size(); i++)
                    for (std::size_t a = 0; a < 3; a++) {
                        double sum = 0;
                        for (std::size_t k = 0; k < here; k++) sum += V[1 + b].data[from + k] * v.of(1 + a, i)[k] * other[i * here + k];
                        part[3 * owner[v.active[i]] + a] -= 2 * sum;
                    }
            }
        });
        std::vector<double> out(3 * atoms);
        for (const std::vector<double>& part : parts)
            for (std::size_t k = 0; k < out.size(); k++) out[k] += part[k];
        return bytes_of(out);
    });
}

// Becke's way to share the space between atoms: points, atoms, how the border between two is moved, the atom of each point
PyObject* run_shares(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject *first, *second, *third, *fourth;
        if (!PyArg_ParseTuple(args, "OOOO", &first, &second, &third, &fourth)) return nullptr;
        const View points = view(first), atoms = view(second), moves = view(third), owner = view(fourth);
        const std::size_t count = points.size / 3, n = atoms.size / 3;
        if (moves.size != n * n || owner.size != count) throw std::invalid_argument("the sizes don't fit");
        std::vector<double> out(count), apart(n * n);
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t j = 0; j < n; j++) {
                double r2 = 0;
                for (std::size_t k = 0; k < 3; k++) r2 += (atoms.data[3 * i + k] - atoms.data[3 * j + k]) * (atoms.data[3 * i + k] - atoms.data[3 * j + k]);
                apart[i * n + j] = std::sqrt(r2);
            }
        in_parallel((count + TOGETHER - 1) / TOGETHER, 10.0 * (double)(count * n * n), [&](std::size_t job) {
            std::vector<double> r(n), share(n);
            for (std::size_t p = job * TOGETHER; p < std::min(count, (job + 1) * TOGETHER); p++) {
                for (std::size_t i = 0; i < n; i++) {
                    double r2 = 0;
                    for (std::size_t k = 0; k < 3; k++) r2 += (points.data[3 * p + k] - atoms.data[3 * i + k]) * (points.data[3 * p + k] - atoms.data[3 * i + k]);
                    r[i] = std::sqrt(r2), share[i] = 1;
                }
                for (std::size_t i = 0; i < n; i++)
                    for (std::size_t j = 0; j < i; j++) {
                        double m = (r[i] - r[j]) / apart[i * n + j];
                        m += moves.data[i * n + j] * (1 - m * m);
                        for (int k = 0; k < 3; k++) m = 1.5 * m - 0.5 * m * m * m;
                        share[i] *= 0.5 * (1 - m), share[j] *= 0.5 * (1 + m);
                    }
                double sum = 0;
                for (double s : share) sum += s;
                const double who = owner.data[p];
                if (!(who >= 0 && who < (double)n)) throw std::invalid_argument("a point has no atom");
                out[p] = sum > 0 ? share[(std::size_t)who] / sum : 0;
            }
        });
        return bytes_of(out);
    });
}

// ----- eigenvectors -----

// A symmetric matrix: its eigenvalues, the smallest first, and its eigenvectors as rows. Householder's mirrors and the QL method.
PyObject* run_symmetric(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* first;
        Py_ssize_t given;
        if (!PyArg_ParseTuple(args, "On", &first, &given)) return nullptr;
        const View A = view(first);
        const std::size_t n = (std::size_t)given;
        if (given < 1 || A.size != n * n) throw std::invalid_argument("the sizes don't fit");
        std::vector<double> M(A.data, A.data + n * n), Q(n * n), d(n), e(n), u(n), w(n);
        for (std::size_t i = 0; i < n; i++) Q[i * n + i] = 1;
        for (std::size_t k = 0; k + 2 < n; k++) {                               // Q holds the product of the mirrors, by rows
            double size = 0;
            for (std::size_t i = k + 1; i < n; i++) size += M[i * n + k] * M[i * n + k];
            size = std::sqrt(size);
            if (size == 0) continue;
            const double alpha = M[(k + 1) * n + k] > 0 ? -size : size;
            std::fill(u.begin(), u.end(), 0.0);
            for (std::size_t i = k + 1; i < n; i++) u[i] = M[i * n + k];
            u[k + 1] -= alpha;
            double norm = 0;
            for (std::size_t i = k + 1; i < n; i++) norm += u[i] * u[i];
            if (norm == 0) continue;
            double half = 0;
            for (std::size_t i = k; i < n; i++) {
                double sum = 0;
                for (std::size_t j = k + 1; j < n; j++) sum += M[i * n + j] * u[j];
                w[i] = 2 / norm * sum;
                half += w[i] * u[i];
            }
            for (std::size_t i = k; i < n; i++) w[i] -= half / norm * u[i];
            for (std::size_t i = k; i < n; i++)
                for (std::size_t j = k; j < n; j++) M[i * n + j] -= u[i] * w[j] + w[i] * u[j];
            for (std::size_t j = 0; j < n; j++) w[j] = 0;
            for (std::size_t i = k + 1; i < n; i++)
                for (std::size_t j = 0; j < n; j++) w[j] += u[i] * Q[i * n + j];
            for (std::size_t i = k + 1; i < n; i++)
                for (std::size_t j = 0; j < n; j++) Q[i * n + j] -= 2 / norm * u[i] * w[j];
        }
        for (std::size_t i = 0; i < n; i++) d[i] = M[i * n + i], e[i] = i + 1 < n ? M[(i + 1) * n + i] : 0;
        for (std::size_t l = 0; l < n; l++)
            for (int step = 0;; step++) {
                std::size_t m = l;
                while (m + 1 < n && std::fabs(e[m]) > 1e-16 * (std::fabs(d[m]) + std::fabs(d[m + 1]))) m++;
                if (m == l) break;
                if (step == 100) throw std::range_error("the eigenvalues didn't settle down");
                double g = (d[l + 1] - d[l]) / (2 * e[l]), r = std::sqrt(g * g + 1);
                g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r));
                double s = 1, c = 1, p = 0;
                bool split = false;
                for (std::size_t i = m; i-- > l;) {
                    const double f = s * e[i], b = c * e[i];
                    r = std::sqrt(f * f + g * g);
                    e[i + 1] = r;
                    if (r == 0) {
                        d[i + 1] -= p, e[m] = 0, split = true;
                        break;
                    }
                    s = f / r, c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2 * c * b;
                    p = s * r, d[i + 1] = g + p, g = c * r - b;
                    double *one = &Q[i * n], *two = &Q[(i + 1) * n];
                    for (std::size_t k = 0; k < n; k++) {
                        const double x = two[k];
                        two[k] = s * one[k] + c * x, one[k] = c * one[k] - s * x;
                    }
                }
                if (!split) d[l] -= p, e[l] = g, e[m] = 0;
            }
        std::vector<std::size_t> order(n);
        for (std::size_t i = 0; i < n; i++) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return d[x] < d[y]; });
        std::vector<std::vector<double>> out(2);
        for (std::size_t i : order) out[0].push_back(d[i]), out[1].insert(out[1].end(), &Q[i * n], &Q[i * n] + n);
        return list_of_bytes(out);
    });
}

PyMethodDef functions[] = {
    {"chemistry_one", run_one, METH_VARARGS, "Integrals over one electron."},
    {"chemistry_repulsion", run_repulsion, METH_VARARGS, "All integrals over two electrons."},
    {"chemistry_fields", run_fields, METH_VARARGS, "The repulsion and the exchange from densities."},
    {"chemistry_orbital", run_orbital, METH_VARARGS, "Integrals over two electrons between other orbitals."},
    {"chemistry_slopes", run_slopes, METH_VARARGS, "How the energy changes when the atoms move."},
    {"chemistry_values", run_values, METH_VARARGS, "The functions at some points."},
    {"chemistry_density", run_density, METH_VARARGS, "Densities at some points."},
    {"chemistry_potential", run_potential, METH_VARARGS, "A potential on a grid as a matrix."},
    {"chemistry_grid_slopes", run_grid_slopes, METH_VARARGS, "How an energy on a grid changes when the atoms move."},
    {"chemistry_shares", run_shares, METH_VARARGS, "How much of each point belongs to its atom."},
    {"chemistry_symmetric", run_symmetric, METH_VARARGS, "The eigenvalues and eigenvectors of a symmetric matrix."},
    {nullptr, nullptr, 0, nullptr}};

}  // namespace

bool add_chemistry(PyObject* module) { return add_functions(module, functions); }

}  // namespace ash
