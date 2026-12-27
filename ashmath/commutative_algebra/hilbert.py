"""Hilbert series: how many polynomials of each degree are different modulo an ideal."""

from ..abstract_algebra.many_variables import _divides
from ..abstract_algebra.polynomial_rings import _join, PolynomialRing
from ..abstract_algebra.rings import QQ
from ..core.precision import _whole_number
from ..number_theory.combinatorics import factorial

__all__ = ["HilbertSeries"]


# A polynomial in t is a dictionary {power: whole number} here.

def _add(a, b, times=1, shift=0):
    out = dict(a)
    for k, c in b.items():
        x = out.get(k + shift, 0) + times * c
        if x:
            out[k + shift] = x
        else:
            out.pop(k + shift, None)
    return out


def _smallest(monomials):
    """Those that are no multiples of others."""
    out = []
    for m in sorted(set(monomials), key=sum):
        if not any(_divides(n, m) for n in out):
            out.append(m)
    return out


def monomial_numerator(monomials):
    """The polynomial N such that N/(1 - t)^n is the Hilbert series of the ring modulo these products of powers."""
    ms = _smallest(monomials)
    if not ms:
        return {0: 1}
    if not any(ms[0]):
        return {}
    counts = [sum(1 for m in ms if m[i]) for i in range(len(ms[0]))]
    most = max(counts)
    if most == 1:                                        # no two have a variable in common
        out = {0: 1}
        for m in ms:
            out = _add(out, out, -1, sum(m))
        return out
    # split by a power p of the most common variable: those of I + (p), and p times those of I : p
    i = counts.index(most)
    powers = sorted(m[i] for m in ms if m[i])
    k = powers[len(powers) // 2]
    if any(m[i] == k and sum(m) == k for m in ms):       # p itself is in it already
        k = min(p for p in powers)
    p = tuple(k if j == i else 0 for j in range(len(ms[0])))
    with_it = monomial_numerator(ms + [p])
    without = monomial_numerator([tuple(max(0, x - y) for x, y in zip(m, p)) for m in ms])
    return _add(with_it, without, 1, k)


class HilbertSeries:
    """The Hilbert series of a ring modulo an ideal: H[0] + H[1] t + H[2] t^2 + ..., where H[k] counts what is left of the polynomials of degree k.

    Parameters
    ----------
    numerator : list of int or dict
        The coefficients of a polynomial N, or {power: coefficient}.
    variables : int
        The series is N/(1 - t)^variables.

    See Also
    --------
    Ideal.hilbert_series : Where you usually get it.
    Submodule.hilbert_series : The same for modules.
    GroupRepresentation.count_invariants : Such a series for invariant polynomials.

    Notes
    -----
    ``H[k]`` is the dimension of the polynomials of degree k modulo those in the ideal. For large k it is a polynomial in k, ``H.polynomial()``.

    .numerator and .dimension describe the simplest form N/(1 - t)^dimension. The dimension is that of the set where all polynomials of the ideal are 0. N(1)
    is its degree: how many points a flat space of the right size has in common with it.

    Examples
    --------
    Points on a curve of degree 3 in space, all (s^3, s^2 t, s t^2, t^3):

    >>> R = PolynomialRing(QQ, "a", "b", "c", "d")
    >>> a, b, c, d = R.variables
    >>> H = R.ideal(a*c - b**2, b*d - c**2, a*d - b*c).hilbert_series()
    >>> H
    (1 + 2*t)/(1 - t)**2
    >>> [H[k] for k in range(5)], H.polynomial(), H.degree
    ([1, 4, 7, 10, 13], 3*k + 1, 3)
    """

    def __init__(self, numerator, variables):
        n = _whole_number(variables, "HilbertSeries")
        if n < 0:
            raise ValueError("the number of variables can't be negative")
        parts = numerator if isinstance(numerator, dict) else dict(enumerate(numerator))
        parts = {int(k): int(c) for k, c in parts.items() if c}
        while n and parts and not sum(parts.values()):       # divide by 1 - t
            low, high, total, new = min(parts), max(parts), 0, {}
            for k in range(low, high):
                total += parts.get(k, 0)
                if total:
                    new[k] = total
            parts, n = new, n - 1
        self._parts, self.dimension = parts, n if parts else -1

    @property
    def numerator(self):
        """The coefficients of N in N/(1 - t)^dimension, from t^0 on. If the first power is below 0, it starts there."""
        return [self._parts.get(k, 0) for k in range(min(0, *self._parts) if self._parts else 0, max(self._parts, default=-1) + 1)]

    @property
    def degree(self):
        """N(1): the degree of a curve or surface, or the number of points, each as often as it counts. For 0-dimensional rings it is their dimension as a vector
        space."""
        return sum(self._parts.values())

    def __getitem__(self, k):
        k = _whole_number(k, "a degree")
        d = self.dimension
        if d <= 0:
            return self._parts.get(k, 0)
        return sum(c * _choose(k - j + d - 1, d - 1) for j, c in self._parts.items() if j <= k)

    def polynomial(self, name="k"):
        """The Hilbert polynomial: H[k] for all large k, as a polynomial with fractions."""
        P = PolynomialRing(QQ, name)
        k, d, total = P.x if name == "x" else P.variables[0], self.dimension, P(0)
        if d <= 0:
            return total
        for j, c in self._parts.items():
            term = P(c)
            for i in range(1, d):
                term = term * (k - j + i)
            total = total + term
        return total / factorial(d - 1)

    def arithmetic_genus(self):
        """The arithmetic genus of the curve or surface in projective space. For a smooth curve it is the number of its holes."""
        if self.dimension < 1:
            raise ValueError("there is nothing in projective space here")
        return int((-1) ** (self.dimension - 1) * (self.polynomial()(0) - 1))

    def __eq__(self, other):
        return isinstance(other, HilbertSeries) and self._parts == other._parts and self.dimension == other.dimension

    def __hash__(self):
        return hash((tuple(sorted(self._parts.items())), self.dimension))

    def __repr__(self):
        shown = []
        for k, c in sorted(self._parts.items()):
            power = "" if not k else "t" if k == 1 else f"t**{k}" if k > 0 else f"t**({k})"
            shown.append(str(c) if not power else {1: "", -1: "-"}.get(c, f"{c}*") + power)
        text = _join(shown)
        if self.dimension <= 0:
            return text
        end = "(1 - t)" + (f"**{self.dimension}" if self.dimension > 1 else "")
        return (f"({text})" if len(shown) > 1 else text) + "/" + end


def _choose(n, k):
    if n < k:
        return 0
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out
