"""Polynomials and eigenvalues of whole matrices, worked out exactly, and how many spanning trees there are."""

from ..core.polynomial import _Q, Polynomial

__all__ = []


def _characteristic(rows):
    """det(x I - A) as a Polynomial, by Faddeev and Leverrier's method. rows is a list of {column: value}."""
    n = len(rows)
    if not all(isinstance(v, int) for row in rows for v in row.values()):
        rows = [{j: _Q.of(v) for j, v in row.items()} for row in rows]
    result, now = [1], [[0] * n for _ in range(n)]
    for k in range(1, n + 1):
        for i in range(n):                                 # now = A*now + (the last coefficient)*I
            now[i][i] = now[i][i] + result[-1]
        now = [_combined(row, now, n) for row in rows]
        trace = sum((now[i][i] for i in range(n)), 0)
        result.append(-trace // k if isinstance(trace, int) else -trace / k)
    return Polynomial(result[::-1])


def _combined(row, matrix, n):
    total = [0] * n
    for j, v in row.items():
        total = [a + v * b for a, b in zip(total, matrix[j])]
    return total


def _roots(p):
    """All roots of a Polynomial, as often as they are one, the real ones first. Roots that are there several
    times are taken apart first (Yun's method), as they would lose digits."""
    found, constant = [], Polynomial([1])
    if p.degree < 1:
        return found
    slope = p.derivative()
    common = _common(p, slope)
    b, c, k = p // common, slope // common, 1
    while b.degree > 0:
        d = c - b.derivative()
        a = _common(b, d) if d != Polynomial([0]) else b
        if a.degree > 0:
            found += [root for root in a.roots() for _ in range(k)]
        else:
            a = constant
        b, c, k = b // a, d // a, k + 1
    return sorted((r for r in found if r.is_real())) + \
        sorted((r for r in found if not r.is_real()), key=lambda r: (r.real, r.imag))


def _common(p, q):
    """The greatest common divisor, with 1 in front of the highest power."""
    zero = Polynomial([0])
    while q != zero:
        p, q = q, p % q
        q = Polynomial([v / q._c[-1] for v in q._c]) if q != zero else q
    return Polynomial([v / p._c[-1] for v in p._c])


def _determinant(rows):
    """The determinant of a matrix of whole numbers, by Bareiss' method, where every division is exact."""
    rows, n, sign, last = [list(row) for row in rows], len(rows), 1, 1
    for k in range(n - 1):
        if not rows[k][k]:
            other = next((i for i in range(k + 1, n) if rows[i][k]), None)
            if other is None:
                return 0
            rows[k], rows[other], sign = rows[other], rows[k], -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                rows[i][j] = (rows[i][j] * rows[k][k] - rows[i][k] * rows[k][j]) // last
        last = rows[k][k]
    return sign * rows[-1][-1] if n else 1
