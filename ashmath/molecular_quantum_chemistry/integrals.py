"""Integrals of Gaussian orbitals with plain floats. The C++ core does them if it's there, and else the same steps in Python.

Lists of numbers are bytes of floats, and a matrix is the bytes of its rows. A product of two Gaussians is a sum of Hermite Gaussians around
one place (McMurchie and Davidson, 1978), so each pair of shells is worked out once.
"""

from array import array
from functools import lru_cache
from operator import mul

from ..core import float_functions as floats

try:
    from .. import _native
except ImportError:            # not built
    _native = None

__all__ = []

PI = floats.pi


# ----- matrices as bytes -----

def to_bytes(rows):
    return array("d", [c for row in rows for c in row]).tobytes()


def to_rows(data, width):
    x = array("d", data).tolist()
    return [x[k:k + width] for k in range(0, len(x), width)]


def product(*matrices):
    """The product of matrices as lists of rows."""
    from ..quantum_mechanics.many import along
    out = matrices[-1]
    for A in reversed(matrices[:-1]):
        width = len(out[0])
        out = to_rows(along(to_bytes(out), 1, len(out), width, to_bytes(A)), width)
    return out


def turned(A):
    return [list(c) for c in zip(*A)]


def dot(x, y):
    return sum(map(mul, x, y))


def trace(A, B):
    """The sum of A[i][j]*B[i][j]."""
    return sum([dot(a, b) for a, b in zip(A, B)])


def eigen(A):
    """(eigenvalues, the smallest first, eigenvectors as rows) of a symmetric matrix."""
    n = len(A)
    if _native:
        values, vectors = _native.chemistry_symmetric(to_bytes(A), n)
        return array("d", values).tolist(), to_rows(vectors, n)
    M, Q, off = [list(row) for row in A], [[float(i == j) for j in range(n)] for i in range(n)], []
    for k in range(n - 2):                                                     # Householder's mirrors
        x = [row[k] for row in M[k + 1:]]
        size = floats.sqrt(dot(x, x))
        alpha = -size if x[0] > 0 else size
        x[0] -= alpha
        norm = dot(x, x)
        if not norm:
            continue
        rest = [row[k + 1:] for row in M[k + 1:]]
        p = [2 / norm * dot(row, x) for row in rest]
        half = dot(p, x) / norm
        w = [a - half * b for a, b in zip(p, x)]
        M[k][k + 1:] = [alpha] + [0.0] * (n - k - 2)
        for i, row in enumerate(rest):
            a, b = x[i], w[i]
            M[k + 1 + i][k:] = [alpha if i == 0 else 0.0] + [c - a * f - b * e for c, e, f in zip(row, x, w)]
        total = [0.0] * n
        for c, row in zip(x, Q[k + 1:]):
            total = [t + c * v for t, v in zip(total, row)]
        for i, c in enumerate(x):
            f = 2 / norm * c
            Q[k + 1 + i] = [a - f * b for a, b in zip(Q[k + 1 + i], total)]
    d, e = [M[i][i] for i in range(n)], [M[i + 1][i] for i in range(n - 1)] + [0.0]
    for l in range(n):                                                         # the QL method with shifts
        for _ in range(100):
            m = l
            while m < n - 1 and abs(e[m]) > 1e-16 * (abs(d[m]) + abs(d[m + 1])):
                m += 1
            if m == l:
                break
            g = (d[l + 1] - d[l]) / (2 * e[l])
            r = floats.sqrt(g * g + 1)
            g = d[m] - d[l] + e[l] / (g + (r if g >= 0 else -r))
            s, c, p = 1.0, 1.0, 0.0
            for i in range(m - 1, l - 1, -1):
                f, b = s * e[i], c * e[i]
                r = floats.sqrt(f * f + g * g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s, c = f / r, g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                one, two = Q[i], Q[i + 1]
                Q[i + 1], Q[i] = [s * a + c * b for a, b in zip(one, two)], [c * a - s * b for a, b in zip(one, two)]
            else:
                d[l] -= p
                e[l] = g
                e[m] = 0.0
    order = sorted(range(n), key=lambda k: d[k])
    return [d[k] for k in order], [Q[k] for k in order]


# ----- Hermite Gaussians -----

@lru_cache(maxsize=None)
def _hermites(top):
    """([(t, u, v)] sorted by t + u + v, {(t, u, v): place}, [(axis, place one lower, place two lower, factor)])"""
    powers = [(t, u, d - t - u) for d in range(top + 1) for t in range(d, -1, -1) for u in range(d - t, -1, -1)]
    place, steps = {p: k for k, p in enumerate(powers)}, [None]
    for p in powers[1:]:
        axis = next(k for k in range(3) if p[k])
        one = [c - (k == axis) for k, c in enumerate(p)]
        two = [c - (k == axis) for k, c in enumerate(one)]
        steps.append((axis, place[tuple(one)], place[tuple(two)] if one[axis] else 0, one[axis]))
    return powers, place, steps


def _count(degree):
    return (degree + 1) * (degree + 2) * (degree + 3) // 6


@lru_cache(maxsize=None)
def _sums(left, right):
    powers, place, _ = _hermites(left + right)
    return [[place[a + d, b + e, c + f] for d, e, f in powers[:_count(right)]] for a, b, c in powers[:_count(left)]]


def boys(T, top):
    """The integrals of x^(2m)*exp(-T*x^2) from 0 to 1 for m = 0 ... top."""
    if T > 45:
        e = floats.exp(-T)
        out = [floats.sqrt(PI / T) / 2]
        for m in range(top):
            out.append(((2 * m + 1) * out[m] - e) / (2 * T))
        return out
    e, term = floats.exp(-T), 1 / (2 * top + 1)
    total, i = term, 2 * top + 1
    while term > 1e-17 * total:
        i += 2
        term *= 2 * T / i
        total += term
    out = [e * total]
    for m in range(top - 1, -1, -1):
        out.append((2 * T * out[-1] + e) / (2 * m + 1))
    return out[::-1]


def _coulomb(top, p, x, y, z, factor):
    """Slopes of factor*F_0(p*r^2) of all degrees up to top."""
    F = boys(p * (x * x + y * y + z * z), top)
    for n in range(top + 1):
        F[n] *= factor
        factor *= -2 * p
    R, steps, now = (x, y, z), _hermites(top)[2], [F[top]]
    for n in range(top - 1, -1, -1):
        now = [F[n]] + [R[axis] * now[one] + (f * now[two] if f else 0.0) for axis, one, two, f in steps[1:_count(top - n)]]
    return now


# ----- shells -----

@lru_cache(maxsize=None)
def powers_of(l):
    return [(x, y, l - x - y) for x in range(l, -1, -1) for y in range(l - x, -1, -1)]


class Shell:
    """Functions around one atom that only differ in their angles: l, atom, place, exponents, factors, and each function as a sum of x^i*y^j*z^k."""

    def __init__(self, l, atom, at, a, c, mix):
        self.l, self.atom, self.at, self.a, self.c, self.mix = l, atom, at, a, c, mix
        self.functions, self.first = len(mix), 0


def packed(shells):
    out = []
    for s in shells:
        out += [s.l, s.functions, s.atom, *s.at, len(s.a), *s.a, *s.c]
        for row in s.mix:
            out += row
    return array("d", out).tobytes()


def _axis(la, lb, a, b, A, B):
    """E[i][j] = the product x^i*x^j of two Gaussians as a list of factors of Hermite Gaussians."""
    p = a + b
    P, half = (a * A + b * B) / p, 1 / (2 * p)

    def up(row, shift):
        row = row + [0.0, 0.0]
        return [(half * row[t - 1] if t else 0.0) + shift * row[t] + (t + 1) * row[t + 1] for t in range(len(row) - 1)]
    E = [[[floats.exp(-a * b / p * (A - B) ** 2)]]]
    for i in range(la):
        E.append([up(E[i][0], P - A)])
    for row in E:
        for j in range(lb):
            row.append(up(row[j], P - B))
    return E


def _moved(E, i, j, a):
    """The same for x^i*exp(-a*x^2) moved along its axis."""
    out = [2 * a * c for c in E[i + 1][j]]
    if i:
        for t, c in enumerate(E[i - 1][j]):
            out[t] -= i * c
    return out


def _mixed(A, B, plain):
    """Functions from powers: plain[m][n] is a dict, and so is the answer for each pair of functions, in one list."""
    out = []
    for row in A.mix:
        for other in B.mix:
            total = {}
            for x, line in zip(row, plain):
                for y, item in zip(other, line):
                    if x and y:
                        for k, v in item.items():
                            total[k] = total.get(k, 0.0) + x * y * v
            out.append(total)
    return out


class _Pair:
    def __init__(self, A, B, slopes=False):
        self.a, self.b, self.degree = A, B, A.l + B.l + slopes
        place, self.parts = _hermites(self.degree)[1], []
        apart = sum((x - y) ** 2 for x, y in zip(A.at, B.at))
        for a, ca in zip(A.a, A.c):
            for b, cb in zip(B.a, B.c):
                p, c = a + b, ca * cb
                if abs(c) * floats.exp(-a * b / p * apart) < 1e-18:
                    continue
                E = [_axis(A.l + slopes, B.l, a, b, x, y) for x, y in zip(A.at, B.at)]
                sets = []
                for move in range(3 if slopes else 1):
                    plain = []
                    for u in powers_of(A.l):
                        line = []
                        for v in powers_of(B.l):
                            e = [_moved(E[k], u[k], v[k], a) if slopes and move == k else E[k][u[k]][v[k]] for k in range(3)]
                            line.append({place[t, s, r]: c * x * y * z for t, x in enumerate(e[0]) for s, y in enumerate(e[1]) for r, z in enumerate(e[2]) if x and y and z})
                        plain.append(line)
                    sets += [list(d.items()) for d in _mixed(A, B, plain)]
                self.parts.append((p, [(a * x + b * y) / p for x, y in zip(A.at, B.at)], sets))
        self.functions = A.functions * B.functions
        powers = _hermites(self.degree)[0]
        self.turned = None if slopes else [(p, P, [[(k, -v if sum(powers[k]) % 2 else v) for k, v in f] for f in sets]) for p, P, sets in self.parts]


def _repel(ab, cd):
    """The repulsion of each product of the first pair, for each way to move it, and each product of the second."""
    sums, top = _sums(ab.degree, cd.degree), ab.degree + cd.degree
    out = [[0.0] * cd.functions for _ in range(len(ab.parts[0][2]) if ab.parts else 0)]
    for p, P, sets in ab.parts:
        half = [[0.0] * cd.functions for _ in sums]
        for q, Q, others in cd.turned:
            R = _coulomb(top, p * q / (p + q), P[0] - Q[0], P[1] - Q[1], P[2] - Q[2], 2 * PI ** 2.5 / (p * q * floats.sqrt(p + q)))
            for place, line in zip(sums, half):
                for g, f in enumerate(others):
                    line[g] += sum([v * R[place[k]] for k, v in f])
        for f, row in zip(sets, out):
            for k, v in f:
                for g, x in enumerate(half[k]):
                    row[g] += v * x
    return out


def _all_pairs(shells):
    return [_Pair(A, B) for i, A in enumerate(shells) for B in shells[:i + 1]]


def size_of(shells):
    return shells[-1].first + shells[-1].functions


def _triangle(i, j):
    return i * (i + 1) // 2 + j if i >= j else j * (j + 1) // 2 + i


# ----- one electron -----

def _simple(A, B, slopes=False):
    """Overlaps, motion and x, y, z; with slopes the first two for moving the first shell: [kind][pair of functions]"""
    kinds = 6 if slopes else 5
    out = [[0.0] * (A.functions * B.functions) for _ in range(kinds)]
    for a, ca in zip(A.a, A.c):
        for b, cb in zip(B.a, B.c):
            p = a + b
            c = ca * cb * (PI / p) ** 1.5
            E = [_axis(A.l + 1, B.l + 2, a, b, x, y) for x, y in zip(A.at, B.at)]
            P = [(a * x + b * y) / p for x, y in zip(A.at, B.at)]

            def motion(k, u, v):
                return -2 * b * b * E[k][u][v + 2][0] + b * (2 * v + 1) * E[k][u][v][0] - (v * (v - 1) / 2 * E[k][u][v - 2][0] if v > 1 else 0.0)
            plain = []
            for u in powers_of(A.l):
                line = []
                for v in powers_of(B.l):
                    s, t = [E[k][u[k]][v[k]][0] for k in range(3)], [motion(k, u[k], v[k]) for k in range(3)]
                    item = {}
                    if slopes:
                        for k in range(3):
                            S, T = list(s), list(t)
                            S[k] = _moved(E[k], u[k], v[k], a)[0]
                            T[k] = 2 * a * motion(k, u[k] + 1, v[k]) - (u[k] * motion(k, u[k] - 1, v[k]) if u[k] else 0.0)
                            item[k] = c * S[0] * S[1] * S[2]
                            item[k + 3] = c * (T[0] * S[1] * S[2] + S[0] * T[1] * S[2] + S[0] * S[1] * T[2])
                    else:
                        item[0] = c * s[0] * s[1] * s[2]
                        item[1] = c * (t[0] * s[1] * s[2] + s[0] * t[1] * s[2] + s[0] * s[1] * t[2])
                        for k in range(3):
                            e = E[k][u[k]][v[k]]
                            item[k + 2] = c * ((e[1] if len(e) > 1 else 0.0) + P[k] * s[k]) * s[(k + 1) % 3] * s[(k + 2) % 3]
                    line.append(item)
                plain.append(line)
            for f, item in enumerate(_mixed(A, B, plain)):
                for kind, v in item.items():
                    out[kind][f] += v
    return out


def one_electron(shells, charges):
    """[overlaps, motion, attraction by the charges, x, y, z] as matrices. A charge is (x, y, z, size)."""
    n = size_of(shells)
    if _native:
        return [to_rows(x, n) for x in _native.chemistry_one(packed(shells), to_bytes(charges))]
    out = [[[0.0] * n for _ in range(n)] for _ in range(6)]
    for pair in _all_pairs(shells):
        A, B = pair.a, pair.b
        V = [0.0] * pair.functions
        for p, P, sets in pair.parts:
            for x, y, z, size in charges:
                R = _coulomb(pair.degree, p, P[0] - x, P[1] - y, P[2] - z, -size * 2 * PI / p)
                V = [v + sum([c * R[k] for k, c in f]) for v, f in zip(V, sets)]
        plain = _simple(A, B)
        plain.insert(2, V)
        for M, values in zip(out, plain):
            for f, v in enumerate(values):
                i, j = A.first + f // B.functions, B.first + f % B.functions
                M[i][j] = M[j][i] = v
    return out


# ----- two electrons -----

def repulsion(shells):
    """All (ij|kl) with i >= j, k >= l and ij >= kl, as bytes."""
    if _native:
        return _native.chemistry_repulsion(packed(shells))
    pairs, n = _all_pairs(shells), size_of(shells)
    m = n * (n + 1) // 2
    out = array("d", bytes(8 * (m * (m + 1) // 2)))
    bounds = [floats.sqrt(max([abs(v) for row in _repel(pair, pair) for v in row], default=0.0)) for pair in pairs]
    for x, ab in enumerate(pairs):
        for y, cd in enumerate(pairs[:x + 1]):
            if bounds[x] * bounds[y] < 1e-13:
                continue
            for f, row in enumerate(_repel(ab, cd)):
                ij = _triangle(ab.a.first + f // ab.b.functions, ab.b.first + f % ab.b.functions)
                for g, v in enumerate(row):
                    out[_triangle(ij, _triangle(cd.a.first + g // cd.b.functions, cd.b.first + g % cd.b.functions))] = v
    return out.tobytes()


def fields(integrals, densities):
    """[(the repulsion by it, the exchange with it)] for each density."""
    n = len(densities[0])
    if _native:
        found = [to_rows(x, n) for x in _native.chemistry_fields(integrals, n, [to_bytes(D) for D in densities])]
        return list(zip(found[::2], found[1::2]))
    V, pairs = array("d", integrals), [(i, j) for i in range(n) for j in range(i + 1)]
    out = []
    for D in densities:
        J, K = [[0.0] * n for _ in range(n)], [[0.0] * n for _ in range(n)]
        place = 0
        for ij, (i, j) in enumerate(pairs):
            total, here, one = 0.0, D[i][j] * (1 if i == j else 2), 0.5 if i == j else 1.0
            Di, Dj, Ki, Kj = D[i], D[j], K[i], K[j]
            for kl, (k, l) in enumerate(pairs[:ij + 1]):
                v = V[place]
                place += 1
                if not v:
                    continue
                total += v * D[k][l] * (1 if k == l else 2)
                if kl != ij:
                    J[k][l] += v * here
                w = v * one * (0.5 if k == l else 1.0) * (0.5 if kl == ij else 1.0)
                Ki[k] += w * Dj[l]
                Ki[l] += w * Dj[k]
                Kj[k] += w * Di[l]
                Kj[l] += w * Di[k]
            J[i][j] += total
        out.append(([[J[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)], [[K[i][j] + K[j][i] for j in range(n)] for i in range(n)]))
    return out


def orbital_integrals(integrals, first, second):
    """(pq|rs) between orbitals, which are rows, for p >= q of the first and r >= s of the second ones, as rows for each pq."""
    n, a, b = len(first[0]), len(first), len(second)
    pa, pb = a * (a + 1) // 2, b * (b + 1) // 2
    if _native:
        return _native.chemistry_orbital(integrals, n, to_bytes(first), to_bytes(second))
    V, m = array("d", integrals), n * (n + 1) // 2

    def between(square, C):
        half = [[sum([c * v for c, v in zip(row, column)]) for column in square] for row in C]
        return [sum([x * y for x, y in zip(half[i], C[j])]) for i in range(len(C)) for j in range(i + 1)]
    half = [between([[V[_triangle(ij, _triangle(k, l))] for l in range(n)] for k in range(n)], second) for ij in range(m)]
    columns = [between([[half[_triangle(k, l)][rs] for l in range(n)] for k in range(n)], first) for rs in range(pb)]
    return array("d", [columns[rs][pq] for pq in range(pa) for rs in range(pb)]).tobytes()


# ----- forces -----

def slopes(shells, charges, D, W, spins, exchange):
    """How the energy changes with x, y and z of each atom, without the repulsion of the nuclei. W is the density with the energies of the orbitals."""
    if _native:
        return to_rows(_native.chemistry_slopes(packed(shells), to_bytes(charges), to_bytes(D), to_bytes(W), [to_bytes(s) for s in spins], float(exchange)), 3)
    out = [[0.0] * 3 for _ in charges]
    pairs = _all_pairs(shells)
    for A in shells:
        for B in shells:
            ab, plain, own = _Pair(A, B, True), _simple(A, B, True), out[A.atom]
            places = [(i, j) for i in range(A.first, A.first + A.functions) for j in range(B.first, B.first + B.functions)]
            for k in range(3):
                own[k] += 2 * sum([D[i][j] * t - W[i][j] * s for (i, j), s, t in zip(places, plain[k], plain[k + 3])])
            n = len(places)
            for p, P, sets in ab.parts:
                total = []
                for k in range(3):
                    here = {}
                    for (i, j), f in zip(places, sets[k * n:(k + 1) * n]):
                        for t, v in f:
                            here[t] = here.get(t, 0.0) + 2 * D[i][j] * v
                    total.append(here)
                for (x, y, z, size), other in zip(charges, out):
                    R = _coulomb(ab.degree, p, P[0] - x, P[1] - y, P[2] - z, -size * 2 * PI / p)
                    for k in range(3):
                        v = sum([c * R[t] for t, c in total[k].items()])
                        own[k] += v
                        other[k] -= v
            if not ab.parts:
                continue
            for cd in pairs:
                C, E = cd.a, cd.b
                others = [(i, j) for i in range(C.first, C.first + C.functions) for j in range(E.first, E.first + E.functions)]
                weights = []
                for i, j in places:
                    row = []
                    for c, e in others:
                        w = D[i][j] * D[c][e]
                        if exchange:
                            w -= exchange / 2 * sum([s[i][c] * s[j][e] + s[i][e] * s[j][c] for s in spins])
                        row.append(w * (2 if C is E else 4))
                    weights.append(row)
                if max(max(map(abs, row)) for row in weights) < 1e-13:
                    continue
                found = _repel(ab, cd)
                for k in range(3):
                    own[k] += sum([dot(w, v) for w, v in zip(weights, found[k * n:(k + 1) * n])])
    return out


# ----- at points -----

def _values(shells, point, order):
    """[values, slopes along x, y, z, and xx, xy, xz, yy, yz, zz] of all functions at a point."""
    out = [[] for _ in range((1, 4, 10)[order])]
    for s in shells:
        x = [p - q for p, q in zip(point, s.at)]
        r2 = dot(x, x)
        g0 = g1 = g2 = 0.0
        for a, c in zip(s.a, s.c):
            e = c * floats.exp(-a * r2)
            g0 += e
            g1 -= 2 * a * e
            g2 += 4 * a * a * e
        rows = []
        for p in powers_of(s.l):
            P = [x[k] ** p[k] for k in range(3)]
            whole = P[0] * P[1] * P[2]
            row = [whole * g0]
            if order:
                D = [p[k] * x[k] ** (p[k] - 1) if p[k] else 0.0 for k in range(3)]
                one = [D[k] * P[(k + 1) % 3] * P[(k + 2) % 3] for k in range(3)]
                row += [one[k] * g0 + whole * x[k] * g1 for k in range(3)]
            if order > 1:
                for i in range(3):
                    for j in range(i, 3):
                        if i == j:
                            two = p[i] * (p[i] - 1) * x[i] ** (p[i] - 2) * P[(i + 1) % 3] * P[(i + 2) % 3] if p[i] > 1 else 0.0
                        else:
                            two = D[i] * D[j] * P[3 - i - j]
                        row.append(two * g0 + (one[i] * x[j] + one[j] * x[i] + (whole if i == j else 0.0)) * g1 + whole * x[i] * x[j] * g2)
            rows.append(row)
        for mix in s.mix:
            for kind, list_ in enumerate(out):
                list_.append(sum([c * row[kind] for c, row in zip(mix, rows) if c]))
    return out


_KEPT = []                                       # the last shells, points, order, and what _values_of gave
_MOST = 10_000_000                               # floats to keep, 80 MB


def _values_of(shells, points, order):
    """_values at each point, for points as bytes. Each step of a calculation needs the same ones twice, so the last are kept if they aren't too many."""
    if _KEPT and _KEPT[0] is shells and _KEPT[1] == points and _KEPT[2] == order:
        return _KEPT[3]
    found = (_values(shells, p, order) for p in to_rows(points, 3))
    if len(points) // 24 * size_of(shells) * (1, 4, 10)[order] > _MOST:
        return found
    found = [[array("d", x) for x in v] for v in found]
    _KEPT[:] = [shells, points, order, found]
    return found


def values_at(shells, points):
    """The values of all functions at each point, as rows."""
    if _native:
        return to_rows(_native.chemistry_values(packed(shells), to_bytes(points)), size_of(shells))
    return [_values(shells, p, 0)[0] for p in points]


def density_at(shells, points, densities, gradient):
    """[[density, its slopes along x, y and z], ...] for each density matrix, as bytes for all points. points are bytes too."""
    kinds = 4 if gradient else 1
    if _native:
        found = _native.chemistry_density(packed(shells), points, [to_bytes(D) for D in densities], gradient)
        return [found[k:k + kinds] for k in range(0, len(found), kinds)]
    out = [[array("d") for _ in range(kinds)] for _ in densities]
    for v in _values_of(shells, points, int(gradient)):
        for D, lists in zip(densities, out):
            half = [dot(row, v[0]) for row in D]
            for kind, x in enumerate(lists):
                x.append((2 if kind else 1) * dot(half, v[kind]))
    return [[x.tobytes() for x in lists] for lists in out]


def potential_matrix(shells, points, parts):
    """The matrix of v*f*g + (vx, vy, vz)*(slope of f*g) from values that have the weights of the points in them."""
    n = size_of(shells)
    if _native:
        return to_rows(_native.chemistry_potential(packed(shells), points, parts), n)
    out, lists = [[0.0] * n for _ in range(n)], [array("d", x) for x in parts]
    for v, *w in zip(_values_of(shells, points, 1 if len(parts) > 1 else 0), *lists):
        if not any(w):
            continue
        half = [w[0] / 2 * c for c in v[0]]
        for weight, slope in zip(w[1:], v[1:]):
            half = [a + weight * b for a, b in zip(half, slope)]
        for i, x in enumerate(v[0]):
            y, row = half[i], out[i]
            for j in range(i + 1):
                row[j] += x * half[j] + y * v[0][j]
    return [[out[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)]


def grid_slopes(shells, points, parts, D, atoms):
    """How the energy of such a potential changes when the functions move with their atoms."""
    if _native:
        return to_rows(_native.chemistry_grid_slopes(packed(shells), points, parts, to_bytes(D), atoms), 3)
    owner = [s.atom for s in shells for _ in range(s.functions)]
    out, lists = [[0.0] * 3 for _ in range(atoms)], [array("d", x) for x in parts]
    second = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
    for p, *w in zip(to_rows(points, 3), *lists):
        if not any(w):
            continue
        v = _values(shells, p, 2 if len(w) > 1 else 1)
        halves = [[dot(row, x) for row in D] for x in v[:len(w)]]
        for i, atom in enumerate(owner):
            for a in range(3):
                total = w[0] * v[1 + a][i] * halves[0][i]
                for b in range(len(w) - 1):
                    total += w[1 + b] * (v[second[a][b]][i] * halves[0][i] + v[1 + a][i] * halves[1 + b][i])
                out[atom][a] -= 2 * total
    return out


def shares(points, atoms, moves, owner):
    """How much of each point belongs to its atom (Becke, 1988). moves says how the border between two atoms is shifted."""
    if _native:
        return _native.chemistry_shares(points, to_bytes(atoms), to_bytes(moves), array("d", owner).tobytes())
    n, out = len(atoms), array("d")
    apart = [[floats.dist(a, b) for b in atoms] for a in atoms]
    for p, who in zip(to_rows(points, 3), owner):
        r, share = [floats.dist(p, a) for a in atoms], [1.0] * n
        for i in range(n):
            for j in range(i):
                m = (r[i] - r[j]) / apart[i][j]
                m += moves[i][j] * (1 - m * m)
                for _ in range(3):
                    m = 1.5 * m - 0.5 * m * m * m
                share[i] *= (1 - m) / 2
                share[j] *= (1 + m) / 2
        total = sum(share)
        out.append(share[who] / total if total else 0.0)
    return out.tobytes()
