"""Three ways to solve equations in Banach and Hilbert spaces: fixed points, Lax and Milgram, and frames."""

from ..core.functions import sqrt
from ..core.matrix import inverse, Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from .spaces import _clean, _tidy

__all__ = ["fixed_point", "lax_milgram", "Frame"]


def fixed_point(f, start, precision=None, steps=10000):
    """The fixed point of a map that brings points closer together, by the theorem of Banach.

    Parameters
    ----------
    f : function
        The map. It takes and gives a number, or a Vector or Matrix.
    start : number, Vector, list or Matrix
        Where to begin.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.
    steps : int, optional
        When to give up.

    Returns
    -------
    Num, Vector or Matrix
        The x with f(x) = x.

    Raises
    ------
    ArithmeticError
        If the steps don't get smaller, so f isn't a contraction near there.

    See Also
    --------
    find_root : Much faster, if f has a derivative.
    solve_ode : Its solutions exist by this theorem too (Picard and Lindelof).

    Examples
    --------
    >>> fixed_point(cos, 1)
    Num('0.73908513321516064165531208767387340401341175890076')
    >>> fixed_point(lambda v: Vector(v[1]/2 + 1, v[0]/3), [0, 0])
    Vector(1.2, 0.4)
    """
    old = Num.precision
    p = old if precision is None else precision
    if not isinstance(p, int) or p < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    Num.precision = p + 10
    try:
        x = Vector(start) if isinstance(start, (list, tuple)) else start if isinstance(start, (Vector, Matrix)) else Num(start)
        gaps = []
        for _ in range(steps):
            y = f(x)
            y = Vector(y) if isinstance(y, (list, tuple)) else y if isinstance(y, (Vector, Matrix)) else Num(y)
            gaps.append(_size(y - x))
            x = y
            if len(gaps) > 1:
                # What is left is at most gap*q/(1 - q), if each step is q times as long as the one before.
                q = min(gaps[-1] / gaps[-2], Num("0.9999")) if gaps[-2] else Num(0)
                if gaps[-1] * q / (1 - q) <= Num(10) ** -(p + 3) * max(_size(x), Num(10) ** -p) and gaps[-1] <= gaps[0]:
                    break
            if len(gaps) > 60 and gaps[-1] > gaps[-40] or gaps[-1] > Num(10) ** 50:
                raise ArithmeticError("the steps don't get smaller, so this map isn't a contraction here")
        else:
            raise ArithmeticError(f"this didn't settle in {steps} steps")
    finally:
        Num.precision = old
    Num.precision = p
    try:
        size = _size(x)
        return _rounded_parts(x, size)
    finally:
        Num.precision = old


def _size(x):
    return max(abs(c) for r in x.entries for c in r) if isinstance(x, Matrix) else abs(x)


def _rounded_parts(x, size):
    from ..core.precision import _round_to
    if isinstance(x, Num):
        return _round_to(x, size, Num.precision)
    if isinstance(x, Vector):
        return Vector([_round_to(c, size, Num.precision) for c in x])
    return Matrix([[_round_to(c, size, Num.precision) for c in r] for r in x.entries])


def lax_milgram(form, load, basis):
    """Solve a(v, u) = L(v) for all v, by the theorem of Lax and Milgram, in the span of a basis (Galerkin's method).

    Parameters
    ----------
    form : function
        ``form(v, u)`` is a(v, u). It must be linear in both, and a(u, u) at least some number times ``|u|**2``.
    load : function
        ``load(v)`` is L(v), linear in v.
    basis : list
        Functions or other elements that span where to look.

    Returns
    -------
    function
        The solution u, as a formula if there is one. If the basis has no exact solution, it is the closest one up to a
        factor (Cea's lemma).

    Raises
    ------
    ZeroDivisionError
        If the equations have no single solution.

    See Also
    --------
    SobolevSpace : The space where such equations live.
    solve_bvp : Solves differential equations directly.
    InnerProductSpace.riesz_representer : If a is an inner product.

    Examples
    --------
    ``-u'' = 1`` with u(0) = u(1) = 0, where a(v, u) is the integral of ``v'*u'``:

    >>> a = lambda v, u: integral(0, 1, lambda x: derivative(v)(x)*derivative(u)(x))
    >>> L = lambda v: integral(0, 1, v)
    >>> lax_milgram(a, L, [lambda x: x*(1 - x), lambda x: x**2*(1 - x)])
    lambda x: (x - x**2)/2
    """
    basis = list(basis)
    A = Matrix([[form(v, u) for u in basis] for v in basis])
    c = [_clean(x, 11) for x in solve(A, Vector([load(v) for v in basis]))]
    parts = [(k, u) for k, u in zip(c, basis) if k]
    if not all(callable(u) for u in basis):
        total = basis[0] * c[0]
        for k, u in zip(c[1:], basis[1:]):
            total = total + u * k
        return total
    return _tidy(lambda x: sum((k * u(x) for k, u in parts), Num(0)))


class Frame:
    """Vectors that span a space, maybe more of them than needed, so that every vector can be put together from its inner
    products with them.

    Parameters
    ----------
    vectors : list
        The vectors, real or complex.

    Raises
    ------
    ValueError
        If they don't span the space.

    See Also
    --------
    gram_schmidt : Makes an orthonormal basis.
    pinv : What is behind this.

    Examples
    --------
    Three directions like the star of Mercedes:

    >>> star = Frame([Vector(0, 1), Vector(-sqrt(3)/2, -0.5), Vector(sqrt(3)/2, -0.5)])
    >>> [round(b, 40) for b in star.bounds()], star.is_tight()
    ([Num('1.5'), Num('1.5')], True)
    >>> f = Frame([(1, 0), (1, 1), (0, 1)])
    >>> f.bounds()
    (Num('1'), Num('3'))
    >>> numbers = f.analyze((2, 5))
    >>> numbers, f.synthesize(numbers)
    ([Num('2'), Num('7'), Num('5')], Vector(2, 5))
    """

    def __init__(self, vectors):
        self.vectors = [v if isinstance(v, Vector) else Vector(v) for v in vectors]
        if not self.vectors or len({len(v) for v in self.vectors}) != 1:
            raise ValueError("this needs vectors of the same size")
        self.n = len(self.vectors[0])
        self._S = Matrix([[sum((v[i] * v[j].conjugate() for v in self.vectors), Num(0)) for j in range(self.n)]
                          for i in range(self.n)])
        if not self._S.is_invertible():
            raise ValueError("these vectors don't span the space")

    def __repr__(self):
        return f"<frame of {len(self.vectors)} vectors in dimension {self.n}>"

    def operator(self):
        """The frame operator, as a Matrix: the sum of ``v v^H`` over all vectors."""
        return self._S

    def bounds(self):
        """(A, B): the sum of the squares of all ``|<v, x>|`` is always from ``A*|x|**2`` to ``B*|x|**2``."""
        from ..linear_algebra.eigen import eigenvalues
        values = [v.real for v in eigenvalues(self._S)]
        return min(values), max(values)

    def is_tight(self):
        """Are both bounds the same? Then the frame is its own dual, up to a factor."""
        low, high = self.bounds()
        return high - low <= Num("1e-20") * high

    def is_parseval(self):
        """Are both bounds 1, as for an orthonormal basis?"""
        return self.is_tight() and abs(self.bounds()[0] - 1) <= Num("1e-20")

    def dual(self):
        """The dual frame, which gives x back: the sum of <dual_k, x>*v_k is x."""
        T = inverse(self._S)
        return Frame([T @ v for v in self.vectors])

    def parseval(self):
        """The Parseval frame that is closest to this one."""
        from ..linear_algebra.matrix_functions import sqrtm
        T = sqrtm(inverse(self._S))
        return Frame([T @ v for v in self.vectors])

    def analyze(self, x):
        """The inner products <v_k, x> with all vectors of the frame."""
        x = x if isinstance(x, Vector) else Vector(x)
        return [sum((a.conjugate() * b for a, b in zip(v, x)), Num(0)) for v in self.vectors]

    def synthesize(self, numbers):
        """The x with these inner products. If there is none, because the numbers have errors, it's the closest one."""
        numbers = list(numbers)
        if len(numbers) != len(self.vectors):
            raise ValueError("this needs one number for each vector of the frame")
        total = Vector([sum((c * v[i] for c, v in zip(numbers, self.vectors)), Num(0)) for i in range(self.n)])
        return solve(self._S, total)

    def redundancy(self):
        """How many vectors there are for each dimension."""
        return Num(len(self.vectors)) / self.n

    def coherence(self):
        """The largest ``|<v, w>|/(|v|*|w|)`` of two of its vectors. It can't be below sqrt((m - n)/(n*(m - 1))) for m vectors
        in n dimensions (Welch's bound)."""
        m = self.vectors
        return max((abs(sum((a.conjugate() * b for a, b in zip(v, w)), Num(0))) / (abs(v) * abs(w))
                    for k, v in enumerate(m) for w in m[:k]), default=Num(0))

    def welch_bound(self):
        """The lowest coherence that this many vectors in this dimension could have."""
        m, n = len(self.vectors), self.n
        return sqrt(Num(m - n) / (n * (m - 1))) if m > n else Num(0)
