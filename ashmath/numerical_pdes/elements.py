"""What finite elements need in each triangle: places, slopes, matrices, and how wrong a solution is there."""

from ..calculus.float_code import _solved
from ..core.float_functions import hypot
from .numbers import _flat, _Given, _real

__all__ = []


# ---------------------------------------------------------------------------
# A place in a triangle has three weights w0, w1, w2 with sum 1. With degree 1, u is
# w0*u0 + w1*u1 + w2*u2. With degree 2 there are also the middles of the edges, 3
# between corners 0 and 1, 4 between 1 and 2, 5 between 2 and 0, and u is the
# quadratic polynomial through all six. Where the shape has a curved edge, places are
# quadratic in the weights too (isoparametric elements), so that the triangle bends.
#
# Integrals over triangles use 7 places, which is exact up to degree 5, and those over
# edges use Gauss' 3 places, which is exact for the same.
# ---------------------------------------------------------------------------

_ROOT = 15 ** 0.5
_A, _B = (6 - _ROOT) / 21, (6 + _ROOT) / 21
_PLACES = [((1 / 3, 1 / 3, 1 / 3), 9 / 40)] + \
    [(w, (155 - _ROOT) / 1200) for w in ((_A, _A, 1 - 2 * _A), (_A, 1 - 2 * _A, _A), (1 - 2 * _A, _A, _A))] + \
    [(w, (155 + _ROOT) / 1200) for w in ((_B, _B, 1 - 2 * _B), (_B, 1 - 2 * _B, _B), (1 - 2 * _B, _B, _B))]
_ON_EDGE = [(0.5 - 0.6 ** 0.5 / 2, 5 / 18), (0.5, 4 / 9), (0.5 + 0.6 ** 0.5 / 2, 5 / 18)]
_EDGES = (0, 1), (1, 2), (2, 0)


def _shape(w, degree):
    """The value at w of the function that is 1 in one node and 0 in the others, for each node."""
    if degree == 1:
        return list(w)
    p, q, r = w
    return [p * (2 * p - 1), q * (2 * q - 1), r * (2 * r - 1), 4 * p * q, 4 * q * r, 4 * r * p]


def _shape_slopes(w, degree):
    """Their derivatives by the three weights."""
    if degree == 1:
        return [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    p, q, r = w
    return [(4 * p - 1, 0.0, 0.0), (0.0, 4 * q - 1, 0.0), (0.0, 0.0, 4 * r - 1), (4 * q, 4 * p, 0.0), (0.0, 4 * r, 4 * q), (4 * r, 0.0, 4 * p)]


def _bubbles(w, degree):
    """Functions of one degree more that are 0 in all nodes, and their derivatives by the weights. The first three belong to the edges."""
    p, q, r = w
    if degree == 1:
        return [p * q, q * r, r * p], [(q, p, 0.0), (0.0, r, q), (r, 0.0, p)]
    return [p * q * (p - q), q * r * (q - r), r * p * (r - p), p * q * r], \
        [(q * (2 * p - q), p * (p - 2 * q), 0.0), (0.0, r * (2 * q - r), q * (q - 2 * r)), (r * (r - 2 * p), 0.0, p * (2 * r - p)), (q * r, p * r, p * q)]


class _Table:
    """The values of all these functions at the places in a triangle."""

    def __init__(self, degree):
        self.at = [(w, k, _shape(w, degree), _shape_slopes(w, degree)) for w, k in _PLACES]
        self.bubbles = [_bubbles(w, degree) for w, _ in _PLACES]


_TABLES = {1: _Table(1), 2: _Table(2)}


def _weights_slopes(corners, bends, w):
    """(twice the area here, the slopes (d/dx, d/dy) of the three weights)."""
    (a, b), (c, d), (e, f) = corners
    x1, y1, x2, y2 = c - a, d - b, e - a, f - b                # how the place moves with w1 and w2
    for i, dx, dy in bends:
        j = (i + 1) % 3
        u = [0.0, 0.0, 0.0]
        u[i], u[j] = 4 * w[j], 4 * w[i]
        x1, y1, x2, y2 = x1 + (u[1] - u[0]) * dx, y1 + (u[1] - u[0]) * dy, x2 + (u[2] - u[0]) * dx, y2 + (u[2] - u[0]) * dy
    twice = x1 * y2 - x2 * y1
    q, r = (y2 / twice, -x2 / twice), (-y1 / twice, x1 / twice)
    return twice, ((-q[0] - r[0], -q[1] - r[1]), q, r)


def _place(corners, bends, w):
    x = w[0] * corners[0][0] + w[1] * corners[1][0] + w[2] * corners[2][0]
    y = w[0] * corners[0][1] + w[1] * corners[1][1] + w[2] * corners[2][1]
    for i, dx, dy in bends:
        k = 4 * w[i] * w[(i + 1) % 3]
        x, y = x + k * dx, y + k * dy
    return x, y


def _on_edge(i, s):
    """The weights at the part s of the way along edge i."""
    w = [0.0, 0.0, 0.0]
    w[_EDGES[i][0]], w[_EDGES[i][1]] = 1 - s, s
    return w


class _Coefficients:
    """What stands in -div(a grad u) + b . grad u + c u."""

    def __init__(self, conduct, flow, absorb):
        self.a = _Given(conduct, ("x", "y"), "conduct", (1, 4))
        self.b = None if flow is None else _Given(flow, ("x", "y"), "flow", (2,))
        if self.b is not None and self.b.constant is not None and not any(self.b.constant):
            self.b = None
        self.c = _Given(absorb, ("x", "y"), "absorb")
        self._a_slopes = self.a.slopes()
        if self.a.constant is not None:
            self.matrix(0.0, 0.0)

    def matrix(self, x, y):
        a = self.a(x, y)
        if isinstance(a, float):
            a = a, 0.0, 0.0, a
        if not (a[0] > 0 and a[0] * a[3] > ((a[1] + a[2]) / 2) ** 2):
            raise ValueError("conduct must be above 0 everywhere, or a matrix with only positive eigenvalues")
        return a

    def matrix_slope(self, x, y):
        """The divergence of each column of a, which multiplies the slopes of u."""
        rows = self._a_slopes(x, y)
        if len(rows) == 1:
            return rows[0][0], rows[0][1]
        return rows[0][0] + rows[2][1], rows[1][0] + rows[3][1]

    @property
    def symmetric(self):
        a = self.a.constant
        if self.b is not None:
            return False
        return isinstance(a, float) or (a is None and self.a.trees is not None and len(self.a.trees) == 1) or a is not None and a[1] == a[2]


def _element(corners, bends, table, coefficients, source, more_absorb, degree):
    """(matrix, right side) of one triangle. source(k, x, y) and more_absorb(k) are for place k of the seven."""
    n = 3 if degree == 1 else 6
    A, F = [[0.0] * n for _ in range(n)], [0.0] * n
    b, c = coefficients.b, coefficients.c
    slopes = None if bends else _weights_slopes(corners, (), None)
    for k, (w, part, values, by_weight) in enumerate(table.at):
        twice, g = slopes or _weights_slopes(corners, bends, w)
        x, y = _place(corners, bends, w)
        dV = part * twice / 2
        a0, a1, a2, a3 = coefficients.matrix(x, y)
        (g0, h0), (g1, h1), (g2, h2) = g
        grads = [(p * g0 + q * g1 + r * g2, p * h0 + q * h1 + r * h2) for p, q, r in by_weight]
        flux = [(dV * (a0 * u + a1 * v), dV * (a2 * u + a3 * v)) for u, v in grads]
        f = source(k, x, y) * dV
        absorb = (c(x, y) + more_absorb(k)) * dV
        tests = values
        if b is not None:
            b0, b1 = b(x, y)
            along = [b0 * u + b1 * v for u, v in grads]
            tau = _upwind(b0, b1, a0 + a3, along, degree)
            if tau:
                # Streamline diffusion: test functions lean against the flow. The whole equation is tested with them, so no exactness gets lost.
                d0, d1 = coefficients.matrix_slope(x, y)
                bend = _second(g, a0, a1 + a2, a3, degree)
                rest = [dV * (s + absorb / dV * v - e - d0 * u0 - d1 * u1) for s, v, e, (u0, u1) in zip(along, values, bend, grads)]
                for i, s in enumerate(along):
                    row, s = A[i], tau * s
                    F[i] += f * s
                    for j in range(n):
                        row[j] += s * rest[j]
            for i in range(n):
                row, v = A[i], values[i] * dV
                for j in range(n):
                    row[j] += v * along[j]
        for i in range(n):
            row, (u, v), t = A[i], grads[i], tests[i]
            F[i] += f * t
            t *= absorb
            for j in range(n):
                p, q = flux[j]
                row[j] += u * p + v * q + t * values[j]
    return A, F


def _second(g, a0, a1, a3, degree):
    """a0 u_xx + a1 u_xy + a3 u_yy for the function of each node."""
    if degree == 1:
        return [0.0] * 3
    pair = lambda i, j: a0 * g[i][0] * g[j][0] + a1 * (g[i][0] * g[j][1] + g[i][1] * g[j][0]) / 2 + a3 * g[i][1] * g[j][1]
    return [4 * pair(0, 0), 4 * pair(1, 1), 4 * pair(2, 2), 8 * pair(0, 1), 8 * pair(1, 2), 8 * pair(2, 0)]


def _upwind(b0, b1, a, along, degree):
    """How much to lean against the flow, a time: 0 if the triangle is so small that friction wins."""
    speed = hypot(b0, b1)
    total = sum(map(abs, along[:3]))                             # 2*speed/(length of the triangle along the flow)
    if not speed or not total:
        return 0.0
    length = 2 * speed / total if degree == 1 else 2 * speed / total / 2
    peclet = speed * length / a                                  # a is a trace, so it is twice as large
    return 0.0 if peclet <= 1 else length / (2 * speed) * (1 - 1 / peclet)


def _errors(mesh, bends, nodes, U, degree, coefficients, source, edge_flux):
    """The squared error of each triangle, by the method of Bank and Weiser: solve for the error in a few functions of one degree more.

    source(x, y, u) is the right side. edge_flux(edge, x, y, u) is a*du/dn on the edge of the shape, or None where u is given."""
    table, points = _TABLES[degree], mesh.points
    inside = {}                                                  # what flows out through each side of each triangle
    for k, t in enumerate(mesh.triangles):
        corners, bent, values = [points[i] for i in t], bends.get(k, ()), [U[i] for i in nodes[k]]
        middle = [sum(c) / 3 for c in zip(*corners)]
        for i, (p, q) in enumerate(_EDGES):
            out = []
            for s, part in _ON_EDGE:
                w = _on_edge(i, s)
                x, y = _place(corners, bent, w)
                twice, g = _weights_slopes(corners, bent, w)
                dx, dy = _along(corners, bent, i, s)
                by = [sum(u * d[m] for u, d in zip(values, _shape_slopes(w, degree))) for m in range(3)]
                u0, u1 = [sum(b * g[m][e] for m, b in enumerate(by)) for e in (0, 1)]
                # just inside, so that a material that ends at this edge counts on its own side only
                a0, a1, a2, a3 = coefficients.matrix(x + 1e-7 * (middle[0] - x), y + 1e-7 * (middle[1] - y))
                out.append((part * ((a0 * u0 + a1 * u1) * dy - (a2 * u0 + a3 * u1) * dx), x, y, part * hypot(dx, dy)))
            inside[t[p], t[q]] = out
    found = []
    for k, t in enumerate(mesh.triangles):
        corners, bent, values = [points[i] for i in t], bends.get(k, ()), [U[i] for i in nodes[k]]
        n = 3 if degree == 1 else 4
        A, F = [[0.0] * n for _ in range(n)], [0.0] * n
        for (w, part, shape, by_weight), (bubble, by) in zip(table.at, table.bubbles):
            twice, g = _weights_slopes(corners, bent, w)
            x, y = _place(corners, bent, w)
            dV = part * twice / 2
            a0, a1, a2, a3 = coefficients.matrix(x, y)
            d0, d1 = coefficients.matrix_slope(x, y)
            slopes = [sum(u * d[m] for u, d in zip(values, by_weight)) for m in range(3)]
            u0, u1 = [sum(b * g[m][e] for m, b in enumerate(slopes)) for e in (0, 1)]
            u = sum(a * b for a, b in zip(values, shape))
            rest = source(x, y, u) - coefficients.c(x, y) * u + d0 * u0 + d1 * u1 + sum(a * b for a, b in zip(values, _second(g, a0, a1 + a2, a3, degree)))
            if coefficients.b is not None:
                b0, b1 = coefficients.b(x, y)
                rest -= b0 * u0 + b1 * u1
            grads = [(p * g[0][0] + q * g[1][0] + r * g[2][0], p * g[0][1] + q * g[1][1] + r * g[2][1]) for p, q, r in by]
            for i in range(n):
                F[i] += dV * rest * bubble[i]
                p, q = grads[i]
                for j in range(n):
                    A[i][j] += dV * (p * (a0 * grads[j][0] + a1 * grads[j][1]) + q * (a2 * grads[j][0] + a3 * grads[j][1]))
        for i, (p, q) in enumerate(_EDGES):
            edge = t[p], t[q]
            other = inside.get((edge[1], edge[0]))
            for m, (s, _) in enumerate(_ON_EDGE):
                own, x, y, ds = inside[edge][m]
                if other is not None:
                    jump = (-other[2 - m][0] - own) / 2
                else:
                    u = sum(a * b for a, b in zip(values, _shape(_on_edge(i, s), degree)))
                    given = edge_flux(edge, x, y, u)
                    if given is None:                            # u is known here
                        for j in range(n):
                            A[i][j] = A[j][i] = 0.0
                        A[i][i], F[i] = 1.0, 0.0
                        break
                    jump = given * ds - own
                F[i] += jump * _bubbles(_on_edge(i, s), degree)[0][i]
        e = _solved(A, F)
        found.append(max(0.0, sum(a * b for a, b in zip(e, F))) if e else 0.0)
    return found


def _along(corners, bends, i, s):
    """How the place moves with s along edge i."""
    (a, b), (c, d) = corners[_EDGES[i][0]], corners[_EDGES[i][1]]
    x, y = c - a, d - b
    for j, dx, dy in bends:
        if j == i:
            x, y = x + 4 * (1 - 2 * s) * dx, y + 4 * (1 - 2 * s) * dy
    return x, y
