"""Spaces of sequences: l^p, c, c_0 and weighted ones."""

from ..calculus.series import inf, nsum
from ..core.functions import sqrt
from ..core.num import Num
from ..measure_theory.integrating import _converges, _tail
from .spaces import _conjugate_exponent, _exponent, InnerProductSpace

__all__ = ["SequenceSpace"]

_FAR = [10 ** k for k in range(3, 13)]


class SequenceSpace(InnerProductSpace):
    """The sequences whose p-th powers have a finite sum, and other spaces of sequences.

    Parameters
    ----------
    p : number, inf or str, optional
        2 gives the Hilbert space l^2, 1 the sequences with a finite sum, inf the bounded ones. "c0" has the sequences that go
        to 0, "c" those with a limit, and "c00" those that are 0 after some point.
    weight : function, optional
        A number above 0 for each n. The term of n then counts weight(n) times in the sum.
    start : int, optional
        The number of the first term.

    Raises
    ------
    ValueError
        If p is 0 or less, or there is no such space.

    See Also
    --------
    LebesgueSpace : The same for functions.
    SequenceOperator : Operators on l^2, like shifts.
    nsum : Endless sums.

    Notes
    -----
    A sequence is a function of n, or a list, which is 0 after its end. For p below 1 this isn't a norm, since a sum can
    be larger than its parts together.

    For p = inf, "c0" and "c" it looks at the first 300 terms and some that are far out.

    Examples
    --------
    >>> l2 = SequenceSpace(2)
    >>> l2.norm(lambda n: 1/n)**2 - pi()**2/6 < Num("1e-45")
    True
    >>> l2.norm([3, 4]), l2.inner(lambda n: 1/n, lambda n: 1/(n + 1))
    (Num('5'), Num('1'))
    >>> harmonic = lambda n: 1/n
    >>> [harmonic in SequenceSpace(p) for p in (1, 1.01, 2, inf)]
    [False, True, True, True]
    >>> SequenceSpace(3).dual(), SequenceSpace("c0").dual(), SequenceSpace(1).dual()
    (<l^1.5>, <l^1>, <l^inf>)
    """

    def __init__(self, p=2, weight=None, start=1):
        self.kind = p if isinstance(p, str) and p in ("c0", "c", "c00") else None
        self.p = inf if self.kind else _exponent(p)
        if self.kind and weight is not None:
            raise ValueError("a weight only goes with l^p")
        self.weight, self.start = weight, start
        self.name = {"c0": "c_0", "c": "c", "c00": "c_00"}.get(self.kind) or f"l^{self.p}"
        self.name += " with a weight" if weight else ""
        finite = self.p is not inf
        self._is_hilbert = finite and self.p == 2
        self._is_reflexive = finite and self.p > 1
        self._is_separable = finite or self.kind is not None
        self._is_banach = self.kind != "c00" and not (finite and self.p < 1)

    def _term(self, x):
        """The sequence as a function."""
        if callable(x):
            return x
        x = [Num(c) for c in x]
        return lambda n: x[int(n) - self.start] if 0 <= int(n) - self.start < len(x) else Num(0)

    def _sum(self, f, *sequences):
        """The sum of f(n) over all n, or only as far as the shortest list goes."""
        if self.weight is not None:
            g = f
            f = lambda n: g(n) * self.weight(n)                                   # noqa: E731
        lengths = [len(x) for x in sequences if not callable(x)]
        if lengths:
            return sum((Num(f(n)) for n in range(self.start, self.start + min(lengths))), Num(0))
        return nsum(f, self.start, inf)

    def _far(self, x):
        """The terms to look at if all of them count alike."""
        if not callable(x):
            return [Num(c) for c in x]
        out = []
        for n in list(range(self.start, self.start + 300)) + _FAR + [k + 1 for k in _FAR]:
            try:
                out.append(Num(x(n)))
            except (ArithmeticError, OverflowError):
                return None
        return out

    def norm(self, x):
        """The size of the sequence x. It's inf if x isn't in the space."""
        if self.p is inf:
            terms = self._far(x)
            if terms is None:
                return inf
            if callable(x):
                last = [abs(t) for t in terms[-len(_FAR):]]
                if last[-1] > 2 * last[0] and last[-1] > 1 and all(a <= b for a, b in zip(last, last[1:])):
                    return inf
                far = terms[300:]
                if self.kind == "c00" and any(far) or self.kind == "c0" and not _settles(far, Num(0)) \
                        or self.kind == "c" and not _settles(far, far[-1]):
                    return inf
            return max((abs(t) for t in terms), default=Num(0))
        term = self._term(x)

        def size(n):
            return abs(term(n)) ** self.p
        try:
            total = self._sum(size, x)
        except ArithmeticError:
            if _converges(_tail(lambda t: Num(size(t)) * (self.weight(t) if self.weight else 1), inf, -1), True):
                raise
            return inf
        return sqrt(total) if self.p == 2 else total ** (1 / self.p)

    def inner(self, x, y):
        """The sum of conjugate(x_n)*y_n, for l^2."""
        if not self._is_hilbert:
            raise ValueError("only l^2 has an inner product")
        return self.pairing((lambda n: _conjugated(x(n))) if callable(x) else [Num(c).conjugate() for c in x], y)

    def pairing(self, x, y):
        """The sum of x_n*y_n: what the sequence y of the dual space does to x."""
        a, b = self._term(x), self._term(y)
        return Num(self._sum(lambda n: a(n) * b(n), x, y))

    def limit(self, x):
        """The limit of a sequence."""
        from ..calculus.limits import limit
        return limit(self._term(x), inf) if callable(x) else Num(0)

    def dual(self):
        """The space of all bounded linear functions on it: l^q with 1/p + 1/q = 1. For l^inf it's larger than l^1, so this
        gives its name."""
        if self.weight is not None:
            raise ValueError("this only works without a weight")
        if self.kind in ("c0", "c", "c00"):
            return SequenceSpace(1, start=self.start)
        if self.p is inf:
            return "the finitely additive signed measures on the whole numbers"
        if self.p < 1:
            return SequenceSpace(inf, start=self.start)
        return SequenceSpace(_conjugate_exponent(self.p), start=self.start)

    def unit_vector(self, n):
        """The sequence with a 1 at place n, and 0 everywhere else."""
        if n < self.start:
            raise ValueError(f"the terms start at {self.start}")
        return [Num(0)] * (n - self.start) + [Num(1)]


def _settles(far, value):
    """Do these terms, further and further out, come close to a value?"""
    gaps = [abs(t - value) for t in far]
    k = len(gaps) // 2
    size = max(gaps[k - 1], gaps[-1])
    return size < Num("0.05") and (size < Num("1e-3") or size < gaps[0])


def _conjugated(v):
    return v.conjugate() if hasattr(v, "conjugate") else v
