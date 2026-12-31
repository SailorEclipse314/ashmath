"""Discrete exterior calculus: differential forms on a mesh of points, edges and triangles."""

from collections import namedtuple

from ..core.num import Num
from ..core.expressions import _arity
from ..core.matrix import Matrix, solve
from ..core.vector import _is_function, Vector
from ..calculus.integrals import integral
from ..calculus.vector_calculus import VectorField
from ..linear_algebra.row_reduction import _guarded, _null_basis, _round_all, _rref_raw
from ..tensors.tensor import _orders, _sorted_sign
from .forms import DifferentialForm

__all__ = ["Mesh", "DiscreteForm"]

HodgeDecomposition = namedtuple("HodgeDecomposition", "exact coexact harmonic")


# ---------------------------------------------------------------------------
# A discrete form of degree k has a number for every piece of dimension k: the
# integral of a form over it. The derivative of w on a piece is the sum of w over
# its sides, so the theorem of Stokes holds exactly.
#
# Lengths come in with the Hodge star. Each piece of dimension k has a dual one, of
# dimension n - k, between the circumcenters of the pieces around it: for an edge
# of a flat triangle mesh, the line between the centers of the circles through the
# corners of both triangles. The star multiplies by (size of the dual)/(size).
# It is worked out from the top down. From a piece to the next one with corner v
# more, the center moves by (height of v) * (barycentric coordinate for v of the
# center), which is negative if the center lies beyond the piece.
# ---------------------------------------------------------------------------

class Mesh:
    """A curve, surface or solid made of straight pieces.

    Parameters
    ----------
    points : list
        The points, each a list of coordinates.
    pieces : list
        The corners of each edge, triangle or tetrahedron, as numbers of points counted from 0.
        They must all be the same kind.

    Raises
    ------
    ValueError
        If the points or pieces don't fit together, or a piece is flat.

    See Also
    --------
    DiscreteForm : Forms on a mesh.
    SimplicialComplex : Only the way the pieces are joined.
    TriangleMesh : Fills any shape in the plane with triangles, for finite elements.

    Notes
    -----
    mesh.sample(w) turns a DifferentialForm or a function into a DiscreteForm, with a number for
    each piece. Then you can take derivatives and Laplacians of it as numbers. .points, .dimension
    and .complex are the points, the dimension and the SimplicialComplex.

    decompose, harmonic_forms and the Laplacian for degree 1 and up need triangles that aren't too
    wide: for each inner edge, the two angles across it must add up to less than 180 degrees.
    Mesh.rectangle makes such triangles.

    It works with whole matrices, so a few hundred pieces are quick and thousands aren't.

    Examples
    --------
    >>> square = Mesh([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]])
    >>> square.simplices(1)
    [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)]
    >>> square.volumes(2)
    [0.5, 0.5]
    >>> w = square.sample(DifferentialForm(lambda x, y: [-y, x]))
    >>> w.d().values
    [1, 1]
    """

    def __init__(self, points, pieces):
        from ..topology.complexes import SimplicialComplex
        self.points = [p if isinstance(p, Vector) else Vector(p) for p in points]
        if not self.points or any(len(p) != len(self.points[0]) for p in self.points):
            raise ValueError("the points need the same number of coordinates")
        pieces = [tuple(p) for p in pieces]
        count = len(self.points)
        for p in pieces:
            if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count for i in p):
                raise ValueError(f"the corners of a piece must be numbers from 0 to {count - 1}")
        if not pieces or len({len(p) for p in pieces}) > 1 or len(pieces[0]) < 2:
            raise ValueError("a mesh needs pieces of the same kind: edges, triangles or tetrahedra")
        self.complex = SimplicialComplex(pieces)
        if len(self.complex.points()) != count:
            raise ValueError("every point must be a corner of a piece")
        self.dimension = self.complex.dimension
        self._known = {}
        if not all(self.volumes(self.dimension)):
            raise ValueError("a piece of this mesh is flat: its corners lie on one line or plane")

    @staticmethod
    def rectangle(width=1, height=1, columns=4, rows=4):
        """The rectangle from (0, 0) to (width, height), cut into triangles. Each
        second row of points is shifted by half a step."""
        for n in (columns, rows):
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise ValueError("columns and rows must be whole numbers, 1 or more")
        width, height = Num(width), Num(height)
        points, lines = [], []
        for r in range(rows + 1):
            places = [Num(c) for c in range(columns + 1)] if r % 2 == 0 else \
                [Num(0)] + [Num(2 * c + 1) / 2 for c in range(columns)] + [Num(columns)]
            lines.append(range(len(points), len(points) + len(places)))
            points += [[x * width / columns, r * height / rows] for x in places]
        pieces = []
        for below, above in zip(lines, lines[1:]):
            short, long = sorted((below, above), key=len)
            pieces += [(short[c], long[c], long[c + 1]) for c in range(columns + 1)]
            pieces += [(short[c], short[c + 1], long[c + 1]) for c in range(columns)]
        return Mesh(points, pieces)

    def refine(self, onto=None):
        """The mesh with a new point in the middle of each edge: each edge is cut in 2
        and each triangle in 4. onto moves the new points, for instance to a sphere:

            mesh.refine(onto=lambda x, y, z: Vector(x, y, z) / norm(Vector(x, y, z)))
        """
        if self.dimension > 2:
            raise ValueError("refine is for edges and triangles")
        points, middle = list(self.points), {}
        for a, b in self.simplices(1):
            p = (self.points[a] + self.points[b]) / 2
            middle[a, b] = len(points)
            p = p if onto is None else onto(*p)
            points.append(p if isinstance(p, Vector) else Vector(p))
        pieces = []
        for s in self.simplices(self.dimension):
            if len(s) == 2:
                m = middle[s]
                pieces += [(s[0], m), (m, s[1])]
            else:
                a, b, c = s
                ab, ac, bc = middle[a, b], middle[a, c], middle[b, c]
                pieces += [(a, ab, ac), (b, ab, bc), (c, ac, bc), (ab, ac, bc)]
        return Mesh(points, pieces)

    def __repr__(self):
        return repr(self.complex).replace("SimplicialComplex", "Mesh", 1)

    # ---- its pieces ----

    def _degree(self, k, least=0):
        if isinstance(k, bool) or not isinstance(k, int) or not least <= k <= self.dimension:
            raise ValueError(f"the degree must be a whole number from {least} to {self.dimension}")
        return k

    def simplices(self, k):
        """The pieces of dimension k, by the numbers of their corners in order:
        0 for points, 1 for edges, 2 for triangles."""
        return self.complex.simplices(self._degree(k))

    def _remember(self, name, make):
        if name not in self._known:
            self._known[name] = make()
        return self._known[name]

    def _place(self, k):
        """{piece: its number among those of dimension k}"""
        return self._remember(("place", k), lambda: {s: i for i, s in enumerate(self.simplices(k))})

    def volumes(self, k):
        """The size of each of simplices(k): lengths for 1, areas for 2, and 1 for points."""
        k = self._degree(k)
        return list(self._remember(("volumes", k), lambda: _with_more(
            lambda: [self._volume(s) for s in self.simplices(k)])))

    def _steps(self, s):
        return [self.points[i] - self.points[s[0]] for i in s[1:]]

    def _volume(self, s):
        steps, out = self._steps(s), Num(1)
        for k, v in enumerate(steps):                      # base * height / dimension
            for u in steps[:k]:
                if any(u):
                    v = v - u * (v.dot(u) / u.dot(u))
            steps[k] = v
            size = v.dot(v)
            if size < Num(10) ** (15 - 2 * Num.precision) * max(c * c for p in self.points for c in p):
                return Num(0)
            out = out * size.sqrt() / (k + 1)
        return out

    def _center(self, s):
        """The barycentric coordinates of the circumcenter of a piece."""
        steps = self._steps(s)
        if not steps:
            return [Num(1)]
        gram = Matrix([[2 * u.dot(v) for v in steps] for u in steps])
        rest = list(solve(gram, Vector([u.dot(u) for u in steps])))
        return [1 - sum(rest)] + rest

    def dual_volumes(self, k):
        """The size of the dual of each of simplices(k), which joins the circumcenters
        around it. For a point of a triangle mesh it is the area closest to that point."""
        k = self._degree(k)
        return list(self._remember(("dual", k), lambda: _with_more(lambda: self._dual(k))))

    def _dual(self, k):
        n, total = self.dimension, {s: Num(1) for s in self.simplices(self.dimension)}
        for j in range(n, k, -1):
            smaller = dict.fromkeys(self.simplices(j - 1), Num(0))
            sizes = {s: self._volume(s) for s in smaller}
            for s in self.simplices(j):
                volume, center = self._volume(s), self._center(s)
                for i, c in enumerate(center):
                    side = s[:i] + s[i + 1:]
                    height = j * volume / sizes[side]
                    smaller[side] = smaller[side] + c * height * total[s] / (n - j + 1)
            total = smaller
        largest = max(map(abs, total.values()))
        return [Num(0) if abs(v) < largest * Num(10) ** (15 - Num.precision) else v for v in total.values()]

    def hodge_star(self, k):
        """What the Hodge star multiplies each value of a form of degree k by, to give the
        value on the dual piece: dual_volumes(k) divided by volumes(k)."""
        return [a / b for a, b in zip(self.dual_volumes(k), self.volumes(k))]

    def _weights(self, k, positive=False):
        """hodge_star(k). To divide by them, or for a true size, they must be positive."""
        star = self._remember(("star", k), lambda: self.hodge_star(k))
        if positive and any(c <= 0 for c in star):
            raise ValueError("this mesh has pieces that are too wide, so that some dual ones have no size. Across "
                             "each inner edge, the two opposite angles must add up to less than 180 degrees")
        return star

    # ---- forms on it ----

    def form(self, degree, values):
        """The DiscreteForm with these values, one for each of simplices(degree)."""
        return DiscreteForm(self, degree, values)

    def sample(self, w, constants=(), precision=15):
        """A DifferentialForm or a function, integrated over each piece of its degree.
        A function is just taken at the points. If w has constants, give their values."""
        n = len(self.points[0])
        if not isinstance(w, DifferentialForm):
            if isinstance(w, VectorField) or not _is_function(w):
                raise TypeError("sample needs a DifferentialForm or a function")
            extra = _arity(w) - n
            values = _given(constants, extra)
            return DiscreteForm(self, 0, [w(*p, *values) for p in self.points])
        if w.dimension != n:
            raise ValueError(f"the form has {w.dimension} coordinates, but the points have {n}")
        k = self._degree(w.degree)
        values = _given(constants, len(w.constants))
        on_piece = _piece_formula(w, k, n)
        out = []
        for s in self.simplices(k):
            corners = [c for i in s for c in self.points[i]]

            def g(*t):
                return on_piece(*t, *corners, *values)
            if on_piece.text == "0":
                out.append(Num(0))
            elif k == 1:
                out.append(integral(0, 1, lambda t: g(t), precision=precision))
            else:
                g._names = [f"t{i}" for i in range(k)]
                out.append(integral([0] * k, [1] * k, g, n=k, precision=precision))
        return DiscreteForm(self, k, out)

    def _d(self, k):
        """The derivative of forms of degree k, as {column: sign} for each row."""
        return self._remember(("d", k), lambda: self.complex._boundary(k + 1))

    def laplacian_matrix(self, k=0):
        """The matrix of laplacian() for forms of degree k. For functions on a flat triangle
        mesh it is the cotangent formula, and it is minus the usual Laplace operator."""
        k = self._degree(k)
        count = len(self.simplices(k))
        total = [[Num(0)] * count for _ in range(count)]
        if k < self.dimension:                             # star**-1 * d^T * star * d
            here, above = self._weights(k, True), self._weights(k + 1)
            for row, c in zip(self._d(k), above):
                for i, a in row.items():
                    for j, b in row.items():
                        total[i][j] = total[i][j] + a * b * c / here[i]
        if k:                                              # d * star**-1 * d^T * star
            here, below = self._weights(k), self._weights(k - 1, True)
            touching = {}
            for i, row in enumerate(self._d(k - 1)):
                for p, a in row.items():
                    touching.setdefault(p, []).append((i, a))
            for p, pieces in touching.items():
                for i, a in pieces:
                    for j, b in pieces:
                        total[i][j] = total[i][j] + a * b * here[j] / below[p]
        return Matrix(total)

    def harmonic_forms(self, k):
        """Forms of degree k whose derivative and codifferential are both 0, as a list.
        There are as many as holes of dimension k, complex.betti_numbers()[k]. They have
        size 1 and are at right angles for inner()."""
        k = self._degree(k)
        return [DiscreteForm(self, k, v) for v in
                self._remember(("harmonic", k), lambda: _guarded()(lambda: self._harmonic(k))())]

    def _harmonic(self, k):
        count, rows, star = len(self.simplices(k)), [], self._weights(k, True)
        if k < self.dimension:
            rows += [[Num(row.get(i, 0)) for i in range(count)] for row in self._d(k)]
        if k:
            turned = [[Num(0)] * count for _ in self.simplices(k - 1)]
            for i, row in enumerate(self._d(k - 1)):
                for p, a in row.items():
                    turned[p][i] = a * star[i]
            rows += turned
        out = []
        for v in _null_basis(Matrix(rows)):
            for u in out:
                v = v - u * _weighted(u, v, star)
            out.append(v / _weighted(v, v, star).sqrt())
        return out


def _with_more(work):
    """The list that work() gives, worked out with extra digits."""
    old = Num.precision
    Num.precision = old + 20
    try:
        out = work()
    finally:
        Num.precision = old
    return [c + 0 for c in out]


def _weighted(u, v, star):
    return sum((a * b * c for a, b, c in zip(u, v, star)), Num(0))


def _given(constants, count):
    if isinstance(constants, dict):
        constants = list(constants.values())
    values = list(constants) if isinstance(constants, (list, tuple, Vector)) else [constants]
    if len(values) != count:
        raise ValueError(f"this has {max(count, 0)} constant{'' if count == 1 else 's'}, but {len(values)} "
                         f"value{' is' if len(values) == 1 else 's are'} given")
    return [Num(c) for c in values]


def _piece_formula(w, k, n):
    """What to integrate over the unit box to get w over a piece, as a function of the k
    variables of the box, the corners of the piece, and the constants of w."""
    names = [f"t{i}" for i in range(k)] + [f"p{i}_{j}" for i in range(k + 1) for j in range(n)]

    def point(*x):
        t, corners = x[:k], [x[k + i * n:k + (i + 1) * n] for i in range(k + 1)]
        at, left = list(corners[0]), 1                     # box to simplex: t0, t0*t1, ...
        for i in range(k):
            left = left * t[i]
            at = [a + left * (q - p) for a, p, q in zip(at, corners[i], corners[i + 1])]
        return at
    point._names = names
    return w.pullback(point, k)._field[tuple(range(k))]


class DiscreteForm:
    """A differential form on a mesh, with a number for each piece.

    Parameters
    ----------
    mesh : Mesh
        The mesh.
    degree : int
        0 for a number at each point, 1 for each edge, 2 for each triangle.
    values : list of number
        The integral of the form over each piece, in the order of mesh.simplices(degree).

    Raises
    ------
    ValueError
        If the number of values isn't right.

    See Also
    --------
    Mesh : Mesh.sample and Mesh.form are the usual ways to make one.
    DifferentialForm : Forms as formulas.

    Notes
    -----
    ``w[0, 1]`` is the value from point 0 to point 1, and ``w[1, 0]`` is minus that. You can add
    forms on the same mesh, and ``v * w`` is the wedge product. laplacian() has the sign of
    hodge_laplacian, so for functions it is minus the usual one.

    Examples
    --------
    >>> square = Mesh([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]])
    >>> f = square.sample(lambda x, y: x + 2*y)
    >>> f.values
    [0, 1, 3, 2]
    >>> f.d()[0, 1], f.d()[1, 0]
    (1, -1)
    >>> f.d().is_closed()
    True
    """

    def __init__(self, mesh, degree, values):
        self.mesh, self.degree = mesh, mesh._degree(degree)
        self.values = [Num(c) for c in values]
        count = len(mesh.simplices(degree))
        if len(self.values) != count:
            raise ValueError(f"a form of degree {degree} on this mesh needs {count} values, not {len(self.values)}")

    def __getitem__(self, piece):
        piece = piece if isinstance(piece, tuple) else (piece,)
        key, sign = _sorted_sign(piece)
        place = self.mesh._place(self.degree)
        if key not in place:
            raise IndexError(f"{piece} isn't a piece of dimension {self.degree} of this mesh")
        return self.values[place[key]] * sign

    def __repr__(self):
        return f"<DiscreteForm of degree {self.degree} on {len(self.values)} pieces>"

    def _like(self, values):
        return DiscreteForm(self.mesh, self.degree, values)

    def _same_mesh(self, other):
        if other.mesh is not self.mesh:
            raise ValueError("these forms are on different meshes")

    def _with(self, other, sign):
        if not isinstance(other, DiscreteForm):
            return NotImplemented
        self._same_mesh(other)
        if other.degree != self.degree:
            raise ValueError(f"can't add forms of degree {self.degree} and {other.degree}")
        return self._like([a + sign * b for a, b in zip(self.values, other.values)])

    def __add__(self, other):
        return self._with(other, 1)

    def __sub__(self, other):
        return self._with(other, -1)

    def __neg__(self):
        return self._like([-c for c in self.values])

    def __pos__(self):
        return self

    def __eq__(self, other):
        if not isinstance(other, DiscreteForm):
            return NotImplemented
        return self.mesh is other.mesh and self.degree == other.degree and self.values == other.values

    __hash__ = None

    def __mul__(self, other):
        if isinstance(other, DiscreteForm):
            return self._wedge(other)
        if not isinstance(other, (int, float, complex, str, Num)):
            return NotImplemented
        return self._like([c * Num(other) for c in self.values])

    __rmul__ = __mul__

    def __truediv__(self, k):
        if not isinstance(k, (int, float, complex, str, Num)):
            return NotImplemented
        return self._like([c / Num(k) for c in self.values])

    def _wedge(self, other):
        """The first corners of each piece for one form and the last for the other, averaged
        over every order of the corners."""
        self._same_mesh(other)
        p, q, mesh = self.degree, other.degree, self.mesh
        if p + q > mesh.dimension:
            raise ValueError(f"the product has degree {p + q}, but the mesh only has dimension {mesh.dimension}")
        orders = _orders(tuple(range(p + q + 1)))
        out = []
        for s in mesh.simplices(p + q):
            total = Num(0)
            for order, sign in orders:
                s_ = tuple(s[i] for i in order)
                total = total + self[s_[:p + 1]] * other[s_[p:]] * sign
            out.append(total / len(orders))
        return DiscreteForm(mesh, p + q, out)

    # ---- calculus ----

    def integral(self, pieces):
        """The sum over these pieces. The order of the corners says which way to go."""
        return sum((self[tuple(p) if isinstance(p, (list, tuple)) else p] for p in pieces), Num(0))

    def d(self):
        """The exterior derivative: for each piece, the sum over its sides."""
        if self.degree == self.mesh.dimension:
            raise ValueError("the derivative has a higher degree than the mesh has dimensions, so it is 0")
        return DiscreteForm(self.mesh, self.degree + 1, [
            sum((self.values[i] * sign for i, sign in row.items()), Num(0)) for row in self.mesh._d(self.degree)])

    def _turned_back(self):
        """d^T * star * w, one for each piece of one dimension less."""
        out = [Num(0)] * len(self.mesh.simplices(self.degree - 1))
        for c, value, row in zip(self.mesh._weights(self.degree), self.values, self.mesh._d(self.degree - 1)):
            for i, sign in row.items():
                out[i] = out[i] + c * value * sign
        return out

    def codifferential(self):
        """The form of one degree less for which (d v).inner(w) is v.inner(it), for all v."""
        if not self.degree:
            raise ValueError("a form of degree 0 has no codifferential: it is 0")
        return DiscreteForm(self.mesh, self.degree - 1, [
            c / star for c, star in zip(self._turned_back(), self.mesh._weights(self.degree - 1, True))])

    def laplacian(self):
        """The Hodge Laplacian: d of the codifferential plus the codifferential of d."""
        out = self * 0
        if self.degree < self.mesh.dimension:
            out = out + self.d().codifferential()
        if self.degree:
            out = out + self.codifferential().d()
        return out

    def _is_zero(self, values):
        size = max([abs(c) for c in self.values] + [Num(0)])
        return all(abs(c) <= size * Num(10) ** -12 for c in values)

    def is_closed(self):
        """Is the derivative 0? Sampled forms have 15 digits, so this looks at 12."""
        return self.degree == self.mesh.dimension or self._is_zero(self.d().values)

    def is_coclosed(self):
        """Is the codifferential 0, to 12 digits?"""
        return not self.degree or self._is_zero(self._turned_back())

    def inner(self, other):
        """The inner product: the integral of this times the Hodge star of the other."""
        self._same_mesh(other)
        if other.degree != self.degree:
            raise ValueError("inner needs forms of the same degree")
        return _weighted(self.values, [c.conjugate() for c in other.values], self.mesh._weights(self.degree))

    def norm(self):
        """The root of the inner product with itself."""
        return self.inner(self).real.sqrt()

    def decompose(self):
        """The Hodge decomposition, as (exact, coexact, harmonic). They add up to the form and
        are at right angles for inner(). The first is the derivative of a form, the
        second a codifferential, and the third is both closed and coclosed.
        """
        mesh, k = self.mesh, self.degree
        star = mesh._weights(k, True)
        harmonic = self * 0
        for h in mesh.harmonic_forms(k):
            harmonic = harmonic + h * self.inner(h)
        if not k:
            return HodgeDecomposition(self * 0, self - harmonic, harmonic)
        if k == mesh.dimension:
            return HodgeDecomposition(self - harmonic, self * 0, harmonic)
        old = Num.precision
        Num.precision = old + 20
        try:                                               # d^T * star * d * v = d^T * star * w
            goal = self._turned_back()
            rows = [[Num(0)] * len(goal) + [c] for c in goal]
            for c, row in zip(star, mesh._d(k - 1)):
                for i, a in row.items():
                    for j, b in row.items():
                        rows[i][j] = rows[i][j] + a * b * c
            pivots = _rref_raw(rows)
            v = [Num(0)] * len(goal)
            for row, j in zip(rows, pivots):
                if j < len(goal):
                    v[j] = row[-1]
            exact = DiscreteForm(mesh, k - 1, v).d()
        finally:
            Num.precision = old
        exact = self._like(_round_all(Vector(exact.values)))
        return HodgeDecomposition(exact, self - exact - harmonic, harmonic)
