"""What all normed spaces can do, and what spaces with an inner product can do on top of that."""

from ..calculus.series import _infinite, inf
from ..core.expressions import _Formula, _simplify, _trace
from ..core.functions import acos, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import I, Num
from ..core.vector import Vector
from ..measure_theory.integrating import _is_unbounded, _real

__all__ = ["NormedSpace", "InnerProductSpace"]


def _exponent(p):
    """p as a Num, or inf."""
    if _infinite(p) > 0:
        return inf
    p = _real(p, "p")
    if p <= 0:
        raise ValueError("p must be above 0")
    return p


def _conjugate_exponent(p):
    """The q with 1/p + 1/q = 1."""
    if p is inf:
        return Num(1)
    if p < 1:
        raise ValueError("this needs p of 1 or more")
    return inf if p == 1 else p / (p - 1)


def _tidy(f):
    """A function as a printable formula, if it can be written as one."""
    tree, var = _trace(f)
    return f if tree is None else _Formula(_simplify(tree), var)


def _value(f, x):
    return Num(f(x)) if callable(f) else Num(f)


class NormedSpace:
    """What all spaces with a norm can do. Use one of its kinds, or make your own from a norm.

    Parameters
    ----------
    norm : function
        ``norm(x)`` gives the size of an element, which can be inf for what isn't in the space.
    name : str, optional
        The name to print.

    See Also
    --------
    InnerProductSpace : If the norm comes from an inner product.
    SequenceSpace, LebesgueSpace, ContinuousFunctions, SobolevSpace, HolderSpace : Spaces of sequences and functions.
    FiniteNormedSpace : R^n with any norm.

    Notes
    -----
    ``x in X`` says if the norm of x is finite. Elements are whatever the norm takes: functions, sequences, Vectors or
    matrices. For functions and sequences given as functions, and for all that has ``+`` and ``*``, distance and combine
    work too.

    Examples
    --------
    >>> X = NormedSpace(lambda v: max(abs(v[0]), abs(v[0] + v[1])), "my norm")
    >>> X.norm(Vector(1, 2)), X.distance(Vector(1, 2), Vector(0, 2))
    (Num('3'), Num('1'))
    >>> X.parallelogram_gap(Vector(1, 0), Vector(0, 1))       # not 0, so no inner product gives this norm
    Num('1')
    """

    is_hilbert = False
    is_reflexive = None
    is_separable = None
    is_banach = True

    def __init__(self, norm, name="a normed space"):
        self._norm, self.name = norm, name

    def __repr__(self):
        return f"<{self.name}>"

    def norm(self, x):
        """The size of x. It's inf if x isn't in the space."""
        return Num(self._norm(x))

    def __contains__(self, x):
        return not _is_unbounded(self.norm(x))

    def combine(self, numbers, elements):
        """The sum of each number times its element. For functions this is a new function."""
        elements, numbers = list(elements), [Num(c) for c in numbers]
        if len(numbers) != len(elements):
            raise ValueError("this needs one number for each element")
        if any(callable(x) for x in elements):
            return _tidy(lambda x: sum((c * (f(x) if callable(f) else f) for c, f in zip(numbers, elements)), Num(0)))
        if any(isinstance(x, (list, tuple)) for x in elements):
            n = max(len(x) for x in elements)
            return [sum((c * x[k] for c, x in zip(numbers, elements) if k < len(x)), Num(0)) for k in range(n)]
        total = elements[0] * numbers[0]
        for c, x in zip(numbers[1:], elements[1:]):
            total = total + x * c
        return total

    def distance(self, x, y):
        """The norm of x - y."""
        return self.norm(self.combine([1, -1], [x, y]))

    def unit(self, x):
        """x, divided by its norm."""
        size = self.norm(x)
        if _is_unbounded(size) or not size:
            raise ValueError("this needs an element that isn't 0, with a finite norm")
        return self.combine([1 / size], [x])

    def parallelogram_gap(self, x, y):
        """``|x + y|**2 + |x - y|**2 - 2*|x|**2 - 2*|y|**2``. The norm comes from an inner product exactly if this is 0 for
        all x and y (Jordan and von Neumann)."""
        plus, minus = self.combine([1, 1], [x, y]), self.combine([1, -1], [x, y])
        return self.norm(plus) ** 2 + self.norm(minus) ** 2 - 2 * self.norm(x) ** 2 - 2 * self.norm(y) ** 2

    def dual(self):
        """The space of all bounded linear functions on this one: a space, or the name of what it is."""
        raise ValueError("the dual of this space isn't known here")

    def properties(self):
        """What is known about the space, as a dict: is it complete (Banach), Hilbert, reflexive, and separable?"""
        return {"banach": self.is_banach, "hilbert": self.is_hilbert, "reflexive": self.is_reflexive,
                "separable": self.is_separable}


class InnerProductSpace(NormedSpace):
    """A space with an inner product, such as a Hilbert space.

    Parameters
    ----------
    inner : function
        ``inner(x, y)`` gives the inner product, linear in y and conjugate linear in x.
    name : str, optional
        The name to print.

    See Also
    --------
    LebesgueSpace, SequenceSpace, SobolevSpace : Have all of this too if p = 2.
    HardySpace, BergmanSpace, FockSpace, ReproducingKernelSpace : Hilbert spaces where the value at a point is an inner
        product.
    inner, gram_schmidt, project : For Vectors.

    Notes
    -----
    Physicists write <x|y> for this inner product. Many books on mathematics write (y, x).

    Examples
    --------
    >>> H = InnerProductSpace(lambda f, g: integral(0, 1, lambda x: f(x)*g(x)), "polynomials on [0, 1]")
    >>> H.inner(lambda x: x, lambda x: x**2)
    Num('0.25')
    >>> H.gram_schmidt([lambda x: 1, lambda x: x], normalize=False)
    [lambda x: 1, lambda x: x - Num(1)/2]

    The closest parabola to exp:

    >>> p = H.project(exp, [lambda x: 1, lambda x: x, lambda x: x**2])
    >>> round(p(0), 6), round(H.distance(exp, p), 6)
    (Num('1.012991'), Num('0.005276'))
    """

    is_hilbert = True
    is_reflexive = True

    def __init__(self, inner, name="a space with an inner product"):
        self._inner, self.name = inner, name

    def inner(self, x, y):
        """The inner product, linear in y."""
        return Num(self._inner(x, y))

    def norm(self, x):
        """The square root of inner(x, x). It's inf if x isn't in the space."""
        size = self.inner(x, x)
        return size if _is_unbounded(size) else sqrt(abs(size.real))

    def angle(self, x, y):
        """The angle between x and y, from 0 to pi."""
        size = self.norm(x) * self.norm(y)
        if not size:
            raise ValueError("0 has no direction")
        return acos(max(min(self.inner(x, y).real / size, Num(1)), Num(-1)))

    def polarization(self, x, y):
        """The inner product again, from norms only: the polarization identity."""
        def square(c):
            return self.norm(self.combine([1, c], [x, y])) ** 2
        return (square(1) - square(-1) - I * square(I) + I * square(-I)) / 4

    def gram_matrix(self, elements):
        """The inner products of all pairs, as a Matrix."""
        elements = list(elements)
        n = len(elements)
        rows = [[None] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                rows[i][j] = self.inner(elements[i], elements[j])
                rows[j][i] = rows[i][j].conjugate()
        return Matrix(rows)

    def gram_schmidt(self, elements, normalize=True):
        """Elements with the same span, all perpendicular to each other, and with norm 1 unless normalize is False."""
        elements = list(elements)
        n, out = len(elements), []
        G = self.gram_matrix(elements)
        rows = []                                         # the coefficients of each new one
        for k in range(n):
            c = [Num(int(i == k)) for i in range(n)]
            for d, size in rows:
                part = sum((d[i].conjugate() * G[i, k] for i in range(n) if d[i]), Num(0)) / size
                c = [a - part * b for a, b in zip(c, d)]
            size = sum((c[i].conjugate() * G[i, j] * c[j] for i in range(n) for j in range(n) if c[i] and c[j]), Num(0)).real
            if size <= Num("1e-11") * abs(G[k, k]):
                continue                                  # made of those before it
            rows.append((c, size))
            scale = 1 / sqrt(size) if normalize else Num(1)
            out.append(self.combine([_clean(a * scale) for a in c[:k + 1]], elements[:k + 1]))
        return out

    def coefficients(self, x, basis):
        """The inner products of the basis elements with x. For an orthonormal basis these are the Fourier
        coefficients."""
        return [self.inner(e, x) for e in basis]

    def bessel_gap(self, x, orthonormal):
        """``|x|**2`` minus the sum of the squares of its Fourier coefficients. It's never below 0 (Bessel's inequality),
        and 0 if x is in the closed span (Parseval's equation)."""
        return self.norm(x) ** 2 - sum((abs(c) ** 2 for c in self.coefficients(x, orthonormal)), Num(0))

    def project(self, x, onto):
        """The closest point to x in the span of a list of elements."""
        onto = list(onto)
        c = solve(self.gram_matrix(onto), Vector(self.coefficients(x, onto)))
        return self.combine([_clean(a) for a in c], onto)

    def riesz_representer(self, functional, basis):
        """The y with functional(x) = inner(y, x), for all x in the span of a basis (Riesz's theorem)."""
        basis = list(basis)
        values = [Num(functional(e)).conjugate() for e in basis]
        c = solve(self.gram_matrix(basis), Vector(values))
        return self.combine([_clean(a) for a in c], basis)

    def dual(self):
        """The space itself, by Riesz's theorem."""
        return self


def _clean(c, places=14):
    """c without the rounding errors of integrals, which have about 15 digits."""
    return Num(round(c.real, places), round(c.imag, places)) if abs(c) < 10 else c
