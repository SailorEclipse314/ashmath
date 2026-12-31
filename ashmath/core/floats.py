"""Matrices of ordinary 16-digit floats, behind Matrix(..., fast=True).

Floats is the C++ version if it's built (cpp/floats.cpp), and PythonFloats
otherwise. Numbers are Python floats or complexes.
"""

__all__ = []

on_card = [None]          # use_device puts a function here that multiplies two Floats on a graphics card, or gives None


def product(a, b):
    """The matrix product of two Floats, on the graphics card if use_device chose one and it is worth it."""
    found = on_card[0](a, b) if on_card[0] else None
    return a.multiply(b) if found is None else found


def _scale_for(size):
    """(p, e) where p is 2**e and size * p is about 1."""
    p, e = 1.0, 0
    while p * size > 1:
        p, e = p / 2, e - 1
    while 0 < p * size < 0.5 and p < 1e300:
        p, e = p * 2, e + 1
    return p, e


class PythonFloats:
    """A matrix of 16-digit floats: PythonFloats([[1.0, 2.0], [3.0, 4.0]])."""

    def __init__(self, rows):
        self._rows = [[c if isinstance(c, complex) else float(c) for c in r] for r in rows]

    @property
    def shape(self):
        return len(self._rows), len(self._rows[0])

    def rows(self):
        return [list(r) for r in self._rows]

    def item(self, i, j):
        return self._rows[i][j]

    def add(self, other):
        return PythonFloats([[a + b for a, b in zip(r, s)]
                             for r, s in zip(self._rows, other._rows)])

    def subtract(self, other):
        return PythonFloats([[a - b for a, b in zip(r, s)]
                             for r, s in zip(self._rows, other._rows)])

    def scale(self, factor):
        return PythonFloats([[a * factor for a in r] for r in self._rows])

    def transpose(self):
        return PythonFloats(list(zip(*self._rows)))

    def conjugate_transpose(self):
        return PythonFloats([[c.conjugate() for c in r] for r in zip(*self._rows)])

    def multiply(self, other):
        columns = list(zip(*other._rows))
        return PythonFloats([[sum([a * b for a, b in zip(r, c)]) for c in columns]
                             for r in self._rows])

    def _eliminate(self, b):
        """Gaussian elimination: (upper triangle and changed b, (f, e)) where
        the determinant is f * 2**e, or None instead of (f, e) if the matrix
        is singular as far as 16 digits can tell."""
        n = len(self._rows)
        det, exponent, a = 1.0, 0, []
        for r, s in zip(self._rows, b):
            scale, e = _scale_for(max(abs(v) for v in r))
            exponent -= e
            a.append([v * scale for v in r] + [v * scale for v in s])
        sizes = [max(abs(r[k]) for r in a) for k in range(n)]
        for k in range(n):
            p = max(range(k, n), key=lambda i: abs(a[i][k]))
            if not abs(a[p][k]) > 2.3e-16 * n * sizes[k]:
                return a, None
            if p != k:
                a[k], a[p] = a[p], a[k]
                det = -det
            det *= a[k][k]
            scale, e = _scale_for(abs(det))
            det, exponent = det * scale, exponent - e
            for i in range(k + 1, n):
                f = a[i][k] / a[k][k]
                if f:
                    a[i] = a[i][:k + 1] + [v - f * w for v, w in zip(a[i][k + 1:], a[k][k + 1:])]
        return a, (det, exponent)

    def solve(self, other):
        a, det = self._eliminate(other._rows)
        if det is None:
            raise ZeroDivisionError("the matrix is singular (it has no inverse)")
        n = len(a)
        x = [r[n:] for r in a]
        for i in range(n - 1, -1, -1):
            for k in range(i + 1, n):
                f = a[i][k]
                x[i] = [v - f * w for v, w in zip(x[i], x[k])]
            x[i] = [v / a[i][i] for v in x[i]]
        return PythonFloats(x)

    def det(self):
        """(f, e) where the determinant is f * 2**e; 0 if singular."""
        return self._eliminate([[]] * len(self._rows))[1] or (0.0, 0)


try:
    from .._native import Floats
except ImportError:            # not built, or built from older code
    Floats = PythonFloats
