"""Single steps for stochastic differential equations: Milstein's method for any noise, and methods for stiff and for wild equations."""

from ..calculus.float_code import _float_function, _NoCode, _slopes_of, _solved, _TROUBLE
from ..core.expressions import _simplify
from ..core.float_functions import isfinite
from ..stochastic_calculus.ito_formulas import _add_up, _is_zero, _slope

__all__ = []


def _corrections(X):
    """For each pair j <= k of motions, the formulas that go with w[j]*w[k] in Milstein's method. The part that needs Lévy areas is left out."""
    n, m, b = X.n, X.motions, X._b

    def along(j, k, i):
        return _add_up(b[l][j] * _slope(b[i][k], l + 1) for l in range(n))
    return [(j, k, [_simplify(along(j, k, i) / 2 if j == k else (along(j, k, i) + along(k, j, i)) / 2) for i in range(n)]) for j in range(m) for k in range(j, m)]


def _commutes(X):
    """Do the pushes give the same in any order? Then Milstein's method is right without the areas between two motions."""
    n, b = X.n, X._b
    return all(_is_zero(_add_up(b[l][j] * _slope(b[i][k], l + 1) - b[l][k] * _slope(b[i][j], l + 1) for l in range(n)), len(X._all))
               for i in range(n) for j in range(X.motions) for k in range(j))


def _coded(trees, X):
    try:
        return _float_function(trees, X.n + 1)
    except _NoCode:
        raise ValueError("this has a function that random paths can't work with") from None


def _stepping(X, method):
    """step(t, x, h, w): the next place after a time h with the pushes w, as lists of floats."""
    X._needs_numbers()
    n, m, low = X.n, X.motions, [None if v is None else float(v) for v in X.lowest]
    bounded, plain = any(v is not None for v in low), _coded(X._a + [v for r in X._b for v in r], X)
    pairs = [] if method == "euler" else [(j, k, trees) for j, k, trees in _corrections(X) if not all(t.op == "c" and not t.args[0] for t in trees)]
    more = _coded([t for _, _, trees in pairs for t in trees], X) if pairs else None
    places = [(j, k, p * n) for p, (j, k, _) in enumerate(pairs)]

    def kept(x):
        return [v if b is None or v > b else b for v, b in zip(x, low)] if bounded else x

    def pushed(t, x, h, w, v):
        """Where the random part leads from x, without the drift."""
        out = [x[i] + sum([v[n + i * m + k] * w[k] for k in range(m)]) for i in range(n)]
        if more is not None:
            try:
                c = more(t, *x)
            except _TROUBLE:                              # the slope of sqrt(x) at 0
                return out
            for j, k, p in places:
                size = w[j] * w[k] - (h if j == k else 0.0)
                for i in range(n):
                    out[i] += c[p + i] * size
        return out

    def explicit(t, x, h, w):
        v = plain(t, *x)
        return kept([a + h * v[i] for i, a in enumerate(pushed(t, x, h, w, v))])
    if method in ("euler", "milstein"):
        return explicit

    def tamed(t, x, h, w):
        v = plain(t, *x)
        size = 1 + h * max([abs(a) for a in v[:n]])
        return kept([a + h * v[i] / size for i, a in enumerate(pushed(t, x, h, w, v))])
    if method == "tamed":
        return tamed
    drift, slopes = _coded(X._a, X), _coded([_simplify(v) for row in _slopes_of(X._a, n + 1) for v in row[1:]], X)

    def implicit(t, x, h, w):
        """y = (x and the pushes) + h*drift(y), with Newton's method."""
        goal = pushed(t, x, h, w, plain(t, *x))
        y, s = kept(list(x)), t + h
        for _ in range(50):
            a, J = drift(s, *y), slopes(s, *y)
            off = [y[i] - goal[i] - h * a[i] for i in range(n)]
            step = [off[0] / (1 - h * J[0])] if n == 1 else _solved([[(1.0 if i == j else 0.0) - h * J[i * n + j] for j in range(n)] for i in range(n)], off)
            if step is None:
                raise ZeroDivisionError
            y = kept([u - v for u, v in zip(y, step)])
            if max(map(abs, step)) <= 1e-13 * (1 + max(map(abs, y))):
                return y
        if not all(map(isfinite, y)) or max(map(abs, step)) > 1e-6 * (1 + max(map(abs, y))):
            raise ZeroDivisionError
        return y
    return implicit


def _is_stiff(X, x, h):
    """Does something in the drift die out much faster than steps of this size can follow?"""
    try:
        rows = _coded([_simplify(v) for row in _slopes_of(X._a, X.n + 1) for v in row[1:]], X)(0.0, *x)
    except _TROUBLE:
        return False
    return max(sum(abs(v) for v in rows[i * X.n:(i + 1) * X.n]) for i in range(X.n)) * h > 1
