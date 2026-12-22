"""Chebyshev grid tools for boundary value problems and PDEs."""

from ..core.num import Num
from ..core.functions import cos
from ..core.dual import _primal

__all__ = []


# ---------------------------------------------------------------------------
# Chebyshev tools (used for boundary value problems and PDEs)
#
# On a Chebyshev grid, a smooth function is pinned down very accurately by
# its values at the grid points: derivatives come from a differentiation
# matrix D, and values in between from barycentric interpolation. Errors
# shrink exponentially as the grid gets finer.
# ---------------------------------------------------------------------------

_cheb_cache = {}


def _chebyshev(n, a, b):
    """Chebyshev points from a to b (n + 1 of them, increasing), the
    barycentric weights, and the differentiation matrix, at the current
    precision."""
    key = (n, str(a), str(b), Num.precision)
    if key in _cheb_cache:
        return _cheb_cache[key]
    a, b = Num(a), Num(b)
    pi = Num.pi()
    s = [-cos(pi * j / n) for j in range(n + 1)]            # -1 .. 1
    x = [(a + b) / 2 + (b - a) / 2 * v for v in s]
    w = [Num((-1) ** j) * (Num(1) / 2 if j in (0, n) else 1) for j in range(n + 1)]
    c = [2 if j in (0, n) else 1 for j in range(n + 1)]
    scale = 2 / (b - a)
    D = [[Num(0)] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        total = Num(0)
        for j in range(n + 1):
            if i != j:
                v = Num(c[i]) / c[j] * (-1) ** (i + j) / (s[i] - s[j])
                D[i][j] = v * scale
                total += v
        D[i][i] = -total * scale                             # rows sum to 0
    result = (x, w, D)
    _cheb_cache[key] = result
    return result


def _barycentric(x, w, values, t):
    """The interpolating polynomial through (x_j, values_j), at t."""
    top, bottom = 0, 0
    for xj, wj, fj in zip(x, w, values):
        gap = t - xj
        if not _primal(gap):
            return fj
        q = wj / gap
        top = top + q * fj
        bottom = bottom + q
    return top / bottom
