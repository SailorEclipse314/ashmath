"""Free resolutions: relations, relations between relations, and so on."""

from ..abstract_algebra.ideals import Ideal
from ..abstract_algebra.many_variables import ManyVariables
from ..abstract_algebra.rings import RingElement
from .modules import _check_ring, _minimal, _syzygies, Submodule

__all__ = ["FreeResolution", "free_resolution"]


class FreeResolution:
    """The generators of a module, the relations between them, the relations between those, and so on.

    Parameters
    ----------
    ring : Ring
        The polynomials.
    matrices : list
        The matrices as lists of rows. The product of each with the next is 0.
    degrees : list of list of int
        The degrees of the unit vectors, starting with those of R^n.
    graded : bool, optional
        Is it a smallest one, of a homogeneous module?

    See Also
    --------
    free_resolution : Makes one.

    Notes
    -----
    Every relation between polynomials in n variables comes to an end after n steps at most (Hilbert's syzygy theorem). For homogeneous ideals and modules it is the smallest one, which is unique up to a change of
    bases. Its sizes, the Betti numbers, then say much about the module.

    .ranks are the sizes and .length is the number of steps. ``print(F.betti_table())`` counts the elements of each degree: the number in row j and column i is for degree i + j.

    Examples
    --------
    >>> R = PolynomialRing(QQ, "a", "b", "c", "d")
    >>> a, b, c, d = R.variables
    >>> F = R.ideal(a*c - b**2, b*d - c**2, a*d - b*c).free_resolution()
    >>> F
    <free resolution with ranks 1, 3, 2>
    >>> print(F.betti_table())
           0 1 2
    total: 1 3 2
        0: 1 . .
        1: . 3 2
    >>> F.regularity(), F.depth()
    (1, 2)
    """

    def __init__(self, ring, matrices, degrees, graded=True):
        self.ring, self.matrices, self.degrees, self.graded = ring, matrices, degrees, graded
        self.ranks = [len(d) for d in degrees]

    @property
    def length(self):
        """The number of matrices. For a homogeneous module this is the projective dimension."""
        return len(self.matrices)

    def __repr__(self):
        return f"<free resolution with ranks {', '.join(map(str, self.ranks))}>"

    def _need(self):
        if not self.graded:
            raise ValueError("this needs a homogeneous module, as others have no smallest resolution")

    def betti_numbers(self):
        """{(i, d): how many elements of degree d there are in step i}"""
        self._need()
        out = {}
        for i, degrees in enumerate(self.degrees):
            for d in degrees:
                out[i, d] = out.get((i, d), 0) + 1
        return out

    def betti_table(self):
        """The Betti numbers as a table to print, in the usual form."""
        found = self.betti_numbers()
        rows = range(min(d - i for i, d in found), max(d - i for i, d in found) + 1) if found else []
        lines = [[""] + [str(i) for i in range(len(self.ranks))], ["total:"] + [str(n) for n in self.ranks]]
        lines += [[f"{j}:"] + [str(found.get((i, i + j), ".")) for i in range(len(self.ranks))] for j in rows]
        widths = [max(len(line[k]) for line in lines) for k in range(len(lines[0]))]
        return "\n".join(" ".join(x.rjust(w) for x, w in zip(line, widths)) for line in lines)

    def regularity(self):
        """Castelnuovo and Mumford's regularity: the largest d - i for the elements of degree d in step i."""
        return max((d - i for i, d in self.betti_numbers()), default=0)

    def depth(self):
        """How many homogeneous elements in a row can be divided out, each of them no zero divisor: the number of variables minus the length (Auslander and Buchsbaum's formula)."""
        self._need()
        return self.ring._n - self.length

    def hilbert_series(self):
        """The Hilbert series, from the degrees."""
        from .hilbert import HilbertSeries
        self._need()
        parts = {}
        for i, degrees in enumerate(self.degrees):
            for d in degrees:
                parts[d] = parts.get(d, 0) + (-1) ** i
        return HilbertSeries(parts, self.ring._n)

    def is_cohen_macaulay(self):
        """Is the depth as large as the dimension? Then the set has no parts of different dimension, and cutting it behaves well."""
        return self.depth() == self.hilbert_series().dimension


def _without_numbers(R, vectors, shifts):
    """Leave out unit vectors that are made of the others modulo these vectors: those with a number as coefficient."""
    vectors, shifts = [list(v) for v in vectors], list(shifts)
    while True:
        found = next(((j, i) for j, v in enumerate(vectors) for i, f in enumerate(v) if len(f) == 1 and not any(f[0][0])), None)
        if found is None:
            return vectors, shifts
        j, i = found
        v = vectors.pop(j)
        back = R._inverse(v[i])
        for w in vectors:
            if w[i]:
                c = R._neg(R._mul(w[i], back))
                w[:] = [R._add(x, R._mul(c, y)) for x, y in zip(w, v)]
        for w in vectors:
            w.pop(i)
        shifts.pop(i)
        vectors = [w for w in vectors if any(w)]


def free_resolution(module):
    """A free resolution of a ring modulo an ideal, or of R^n modulo a submodule.

    Parameters
    ----------
    module : Ideal or Submodule
        The ideal, in a ring of polynomials in several variables over a field, or the submodule, which must be homogeneous.

    Returns
    -------
    FreeResolution
        The matrices. The columns of the first are the generators, and those of each other one generate all relations between the columns of the one before. For a
        homogeneous module, none of them is needless.

    Raises
    ------
    TypeError
        If it is something else.
    ValueError
        If a submodule isn't homogeneous.

    See Also
    --------
    Ideal.free_resolution : The same thing.
    syzygies : Only the first step.
    FreeResolution : What you can do with it.

    Examples
    --------
    >>> R = PolynomialRing(QQ, "x", "y")
    >>> x, y = R.variables
    >>> F = free_resolution(R.ideal(x**2, x*y, y**3))
    >>> for M in F.matrices:
    ...     print(M)
    [[x**2, x*y, y**3]]
    [[y, 0], [-x, y**2], [0, -x]]
    """
    if isinstance(module, Ideal):
        _check_ring(module.ring)
        if not all(g.is_homogeneous() for g in module.generators):
            return _not_homogeneous(module)
        module = Submodule(module.ring, *[[g] for g in module.generators], rank=1)
    if not isinstance(module, Submodule):
        raise TypeError("this needs an Ideal or a Submodule")
    if not module.is_homogeneous():
        raise ValueError("this needs homogeneous generators. You can give the degrees of the unit vectors: Submodule(..., degrees=[...])")
    R = module.ring
    vectors, shifts = _without_numbers(R, _minimal(R, module._values(), module.degrees)[0], module.degrees)
    matrices, degrees = [], [shifts]
    while vectors and shifts:
        vectors, new = _minimal(R, vectors, shifts)
        matrices.append([[RingElement(R, v[i]) for v in vectors] for i in range(len(shifts))])
        degrees.append(new)
        vectors, shifts = _syzygies(R, vectors, len(shifts)), new
    return FreeResolution(R, matrices, degrees)


def _not_homogeneous(I):
    """Fill up the terms with powers of a new variable h, and put in 1 for h at the end."""
    R = I.ring
    name = "h"
    while name in R.names:
        name += "_"
    S = ManyVariables(R.base, R.names + (name,), "grevlex")
    filled = []
    for g in I.groebner_basis("grevlex"):                    # for this order, the filled-up basis has the ideal of the filled-up polynomials
        d = g.degree()
        filled.append(RingElement(S, S._make({m + (d - sum(m),): c for m, c in g.value})))
    F = free_resolution(Ideal(S, *filled))

    def back(f):
        out = {}
        for m, c in f.value:
            out[m[:-1]] = R.base._add(out[m[:-1]], c) if m[:-1] in out else c
        return RingElement(R, R._make(out))
    return FreeResolution(R, [[[back(f) for f in row] for row in M] for M in F.matrices], F.degrees, graded=False)
