"""Modules over polynomial rings: sums of vectors whose numbers are polynomials.

A vector (f1, ..., fn) is stored as the polynomial f1 e1 + ... + fn en with n new variables. If all products ei ej are put in the ideal, a
Groebner basis of these polynomials is one of the module, and the fast method for ideals does all the work. The order looks at the e first, so the elements whose first
parts are 0 have a Groebner basis of their own. That gives syzygies.
"""

from ..abstract_algebra.ideals import Ideal
from ..abstract_algebra.many_variables import groebner, ManyVariables
from ..abstract_algebra.polynomial_rings import PolynomialRing
from ..abstract_algebra.rings import RingElement
from ..core.precision import _whole_number
from .hilbert import _add, HilbertSeries, monomial_numerator

__all__ = ["Submodule", "syzygies", "algebraic_relations"]


def _check_ring(R):
    if not isinstance(R, ManyVariables) or not R.base.is_field():
        raise TypeError('this needs polynomials in several variables over a field, like PolynomialRing(QQ, "x", "y")')


class _Vectors:
    """Vectors of length n over a ring as polynomials with n more variables."""

    def __init__(self, R, n):
        self.R, self.n = R, n
        names = tuple(f"_{i}" for i in range(n))
        self.S = ManyVariables(R.base, names + R.names, f"block {n}")
        zero, one = (0,) * R._n, R.base._one
        self.products = [((tuple((k == i) + (k == j) for k in range(n)) + zero, one),) for i in range(n) for j in range(i, n)]

    def pack(self, v):
        """From a list of values of R."""
        return self.S._make({tuple(int(k == i) for k in range(self.n)) + m: c for i, f in enumerate(v) for m, c in f})

    def unpack(self, a):
        parts = [{} for _ in range(self.n)]
        for m, c in a:
            parts[m.index(1)][m[self.n:]] = c
        return [self.R._make(p) for p in parts]

    def basis(self, vectors):
        """The reduced Groebner basis, as packed vectors."""
        found = groebner(self.S, [v for v in map(self.pack, vectors) if v] + self.products)
        return [a for a in found if sum(a[0][0][:self.n]) == 1]

    def reduce(self, v, basis):
        """The remainder of a list of values."""
        a = RingElement(self.S, self.pack(v))
        return self.unpack(a.reduce([RingElement(self.S, b) for b in basis]).value if a else a.value)


def _syzygies(R, vectors, n):
    """Generators (a Groebner basis) of the lists of values c with the sum of c_j * vector j = 0, where the vectors have length n."""
    k = len(vectors)
    if not k:
        return []
    work, zero, one = _Vectors(R, n + k), R._zero, R._one
    longer = [list(v) + [one if i == j else zero for i in range(k)] for j, v in enumerate(vectors)]
    return [work.unpack(a)[n:] for a in work.basis(longer) if not any(a[0][0][:n])]


def _combination(R, c, vectors, n):
    out = [R._zero] * n
    for f, v in zip(c, vectors):
        if f:
            out = [R._add(x, R._mul(f, y)) if y else x for x, y in zip(out, v)]
    return out


def _vector_degree(v, shifts):
    """The degree of a homogeneous vector, or None if it isn't one."""
    found = {sum(m) + s for f, s in zip(v, shifts) for m, _ in f}
    return found.pop() if len(found) == 1 else None


def _minimal(R, vectors, shifts):
    """As few of these homogeneous vectors as possible with the same span, and their degrees. Those of low degree come first."""
    n = len(shifts)
    work = _Vectors(R, n)
    by_degree = {}
    for v in vectors:
        if any(v):
            by_degree.setdefault(_vector_degree(v, shifts), []).append(v)
    kept, degrees, basis, K = [], [], [], R.base
    for d in sorted(by_degree):
        # in one degree, only numbers can stand in front of the new ones: linear algebra
        rows, new = {}, []
        for v in by_degree[d]:
            rest = dict(work.pack(work.reduce(v, basis) if basis else v))
            while rest:
                m = max(rest)
                if m not in rows:
                    break
                c = rest[m]
                for k, x in rows[m].items():
                    y = K._sub(rest.get(k, K._zero), K._mul(c, x))
                    if y == K._zero:
                        rest.pop(k, None)
                    else:
                        rest[k] = y
            if rest:
                m = max(rest)
                back = K._inverse(rest[m])
                rows[m] = {k: K._mul(back, x) for k, x in rest.items()}
                new.append(v)
        if new:
            kept += new
            degrees += [d] * len(new)
            if d != max(by_degree):
                basis = work.basis(kept)
    return kept, degrees


class Submodule:
    """A submodule of R^n for a ring R of polynomials: all sums of multiples of some vectors.

    Parameters
    ----------
    ring : Ring
        Polynomials in several variables over a field.
    *vectors : list
        The vectors, as lists of polynomials of the same length n.
    rank : int, optional
        The n. You only need it if there are no vectors.
    degrees : list of int, optional
        The degrees of the n unit vectors, for Hilbert series and resolutions. Without it they are 0.

    Raises
    ------
    TypeError
        If it is another ring.
    ValueError
        If the vectors have different lengths.

    See Also
    --------
    Ideal : The case n = 1.
    syzygies : Submodules of relations.
    free_resolution : All relations between relations.

    Notes
    -----
    ``v in M`` says if a vector is in it. ``M + N``, ``M & N`` and ``M == N`` work, and .generators and .rank are what they say. Every finitely generated module is R^n modulo such an M. So, as for
    ideals, hilbert_series(), dimension() and annihilator() are about this quotient.

    Examples
    --------
    >>> R = PolynomialRing(QQ, "x", "y")
    >>> x, y = R.variables
    >>> M = Submodule(R, [x, y], [y, x])
    >>> [x + y, x + y] in M, [1, 1] in M
    (True, False)
    >>> M.groebner_basis()
    [[x, y], [y, x], [0, x**2 - y**2]]
    >>> M.annihilator(), M.dimension()
    ((x**2 - y**2), 1)
    """

    def __init__(self, ring, *vectors, rank=None, degrees=None):
        _check_ring(ring)
        self.ring = ring
        vectors = [[ring(c) for c in v] for v in vectors]
        lengths = {len(v) for v in vectors} | ({_whole_number(rank, "rank")} if rank is not None else set())
        if len(lengths) != 1 or min(lengths) < 1:
            raise ValueError("this needs vectors of the same length" if lengths else "without vectors it needs a rank")
        self.rank = lengths.pop()
        self.generators = [v for v in vectors if any(v)]
        self.degrees = [int(d) for d in degrees] if degrees is not None else [0] * self.rank
        if len(self.degrees) != self.rank:
            raise ValueError(f"this needs {self.rank} degrees")
        self._basis = None

    @classmethod
    def _of(cls, ring, vectors, rank, degrees=None):
        """From lists of values."""
        return cls(ring, *[[RingElement(ring, f) for f in v] for v in vectors], rank=rank, degrees=degrees)

    def _values(self):
        return [[c.value for c in v] for v in self.generators]

    def _packed(self):
        if self._basis is None:
            work = _Vectors(self.ring, self.rank)
            self._basis = work, work.basis(self._values())
        return self._basis

    def __repr__(self):
        return f"<submodule of ({self.ring})^{self.rank} from {', '.join(map(repr, self.generators)) or '0'}>"

    def groebner_basis(self):
        """The reduced Groebner basis, where a term further left comes first, and in one place "grevlex" decides."""
        work, basis = self._packed()
        return [[RingElement(self.ring, f) for f in work.unpack(a)] for a in basis]

    def reduce(self, v):
        """The remainder of a vector: the same for all that differ by an element of the module."""
        v = [self.ring(c).value for c in v]
        if len(v) != self.rank:
            raise ValueError(f"this needs a vector of length {self.rank}")
        work, basis = self._packed()
        return [RingElement(self.ring, f) for f in (work.reduce(v, basis) if basis else v)]

    def __contains__(self, v):
        return not any(self.reduce(v))

    def contains(self, other):
        """Is the other submodule inside this one?"""
        self._same(other)
        return all(v in self for v in other.generators)

    def _same(self, other):
        if not isinstance(other, Submodule) or other.ring != self.ring or other.rank != self.rank:
            raise ValueError("this needs two submodules of the same R^n")

    def __eq__(self, other):
        return isinstance(other, Submodule) and other.ring == self.ring and other.rank == self.rank \
            and self.contains(other) and other.contains(self)

    def __hash__(self):
        return hash((self.ring, self.rank))

    def is_zero(self):
        """Does it only have 0 in it?"""
        return not self.generators

    def is_everything(self):
        """Is it all of R^n?"""
        return all([int(i == j) for i in range(self.rank)] in self for j in range(self.rank))

    def __add__(self, other):
        if not isinstance(other, Submodule):
            return NotImplemented
        self._same(other)
        return Submodule(self.ring, *self.generators, *other.generators, rank=self.rank, degrees=self.degrees)

    def __and__(self, other):
        return self.intersection(other) if isinstance(other, Submodule) else NotImplemented

    def intersection(self, other):
        """What is in both. Also written M & N."""
        self._same(other)
        mine, k = self._values(), len(self.generators)
        found = _syzygies(self.ring, mine + other._values(), self.rank)
        return Submodule._of(self.ring, [_combination(self.ring, c[:k], mine, self.rank) for c in found], self.rank, self.degrees)

    def syzygies(self):
        """The relations between the generators: all lists c with c[0]*generators[0] + c[1]*generators[1] + ... = 0, as a Submodule."""
        found = _syzygies(self.ring, self._values(), self.rank)
        return Submodule._of(self.ring, found, max(len(self.generators), 1))

    def annihilator(self):
        """The ideal of all f such that f v is in the module for every vector v of R^n."""
        out, R, n = Ideal(self.ring, 1), self.ring, self.rank
        for j in range(n):                                   # f with f e_j in M: the first part of the relations between e_j and the generators
            e = [R._one if i == j else R._zero for i in range(n)]
            found = _syzygies(R, [e] + self._values(), n)
            out = out & Ideal(R, *[RingElement(R, c[0]) for c in found])
        return out

    def is_homogeneous(self):
        """Has each generator only terms of one degree, where the degrees of the unit vectors count too?"""
        return all(_vector_degree(v, self.degrees) is not None for v in self._values())

    def hilbert_series(self):
        """The Hilbert series of R^n modulo this, for homogeneous generators."""
        if not self.is_homogeneous():
            raise ValueError("this needs homogeneous generators")
        n, total = self.rank, {}
        leads = [a[0][0] for a in self._packed()[1]]
        for i, d in enumerate(self.degrees):
            total = _add(total, monomial_numerator([m[n:] for m in leads if m[i]]), 1, d)
        return HilbertSeries(total, self.ring._n)

    def dimension(self):
        """The dimension of the set where R^n modulo this isn't 0, or -1 if it is 0 everywhere."""
        return self.annihilator().dimension()

    def minimal_generators(self):
        """As few generators as possible, for a homogeneous module."""
        if not self.is_homogeneous():
            raise ValueError("this needs homogeneous generators")
        return [[RingElement(self.ring, f) for f in v] for v in _minimal(self.ring, self._values(), self.degrees)[0]]

    def fitting_ideal(self, k=0):
        """The ideal of the determinants of size n - k from the generators. It depends only on R^n modulo this, and where all of them are 0, more than k elements are needed to generate that."""
        from itertools import combinations
        from ..abstract_algebra.rings import MatrixRing
        size = self.rank - _whole_number(k, "k")
        if size <= 0:
            return Ideal(self.ring, 1)
        M = MatrixRing(self.ring, size)
        return Ideal(self.ring, *[M([[v[i] for i in places] for v in some]).det()
                                  for some in combinations(self.generators, size) for places in combinations(range(self.rank), size)])


def syzygies(*elements):
    """All relations between some polynomials, or between vectors of them.

    Parameters
    ----------
    *elements : RingElement or list
        Polynomials f1, ..., fk of one ring, or lists of them that have the same length.

    Returns
    -------
    Submodule
        The lists c1, ..., ck of polynomials with c1 f1 + ... + ck fk = 0.

    Raises
    ------
    TypeError
        If they aren't polynomials in several variables over a field.

    See Also
    --------
    free_resolution : The relations between these relations, and so on.
    algebraic_relations : Relations with products of the f too.

    Notes
    -----
    A syzygy is what a linear relation is called when numbers are polynomials. With polynomials there are always some, like f2 f1 - f1 f2 = 0.

    Examples
    --------
    >>> R = PolynomialRing(QQ, "x", "y", "z")
    >>> x, y, z = R.variables
    >>> syzygies(x*y, y*z, z*x).generators
    [[z, 0, -y], [0, x, -y]]
    """
    if len(elements) == 1 and isinstance(elements[0], (list, tuple)) and elements[0] and not isinstance(elements[0][0], RingElement):
        elements = tuple(elements[0])
    first = next((c for e in elements for c in (e if isinstance(e, (list, tuple)) else [e]) if isinstance(c, RingElement)), None)
    if first is None:
        raise TypeError("this needs polynomials")
    R = first.ring
    _check_ring(R)
    vectors = [[R(c).value for c in (e if isinstance(e, (list, tuple)) else [e])] for e in elements]
    if len({len(v) for v in vectors}) > 1:
        raise ValueError("this needs vectors of the same length")
    return Submodule._of(R, _syzygies(R, vectors, len(vectors[0])), len(vectors))


def algebraic_relations(*polynomials, names=None):
    """All polynomial relations between some polynomials.

    Parameters
    ----------
    *polynomials : RingElement
        Polynomials f1, ..., fk of one ring, in several variables over a field.
    names : str or list of str, optional
        What to call them in the result. Without it that is f1, f2, ...

    Returns
    -------
    Ideal
        The ideal of all polynomials P in k variables with P(f1, ..., fk) = 0. It is 0 if they are independent.

    Raises
    ------
    TypeError
        If they aren't polynomials in several variables over a field.
    ValueError
        If the names don't fit.

    See Also
    --------
    Ideal.eliminate : How it works.
    syzygies : Relations of degree 1, with polynomials in front.

    Notes
    -----
    The points (f1, ..., fk) for all values of the variables fill a curve or surface, and these are its equations.

    Examples
    --------
    >>> R = PolynomialRing(QQ, "s", "t")
    >>> s, t = R.variables
    >>> algebraic_relations(s**2, s*t, t**2, names="x y z")
    (y**2 - x*z)
    """
    if len(polynomials) < 2 or not all(isinstance(f, RingElement) for f in polynomials):
        raise TypeError("this needs at least two polynomials")
    R = polynomials[0].ring
    _check_ring(R)
    names = [f"f{i + 1}" for i in range(len(polynomials))] if names is None \
        else names.replace(",", " ").split() if isinstance(names, str) else list(names)
    if len(names) != len(polynomials):
        raise ValueError(f"this needs {len(polynomials)} names")
    T = PolynomialRing(R.base, *names)
    inner = tuple(f"_{i}" for i in range(R._n))              # the names can be the same as those of the variables
    S = ManyVariables(R.base, inner + T.names, f"block {R._n}")
    zero = (0,) * len(names)
    parts = [S._sub(S._read(S.variables[R._n + i]), S._make({m + zero: c for m, c in R(f).value})) for i, f in enumerate(polynomials)]
    return Ideal(T, *[RingElement(T, T._make({m[R._n:]: c for m, c in a})) for a in groebner(S, parts) if not any(a[0][0][:R._n])])
