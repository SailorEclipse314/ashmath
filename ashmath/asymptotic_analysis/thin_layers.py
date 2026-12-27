"""Boundary layers: differential equations with a small number at the highest derivative."""

from ..core.functions import exp, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.vector import _is_function, Vector
from ..differential_equations.chebyshev import _barycentric, _chebyshev

__all__ = ["boundary_layer_solution", "BoundaryLayerSolution"]

_DIGITS = 15


class _Curve:
    """A smooth function given by its values on a Chebyshev grid."""

    def __init__(self, x, w, values):
        self.x, self.w, self.values = x, w, values

    def __call__(self, t):
        return _barycentric(self.x, self.w, self.values, Num(t))


class BoundaryLayerSolution:
    """The solution of an equation with a boundary layer, as boundary_layer_solution finds it.

    See Also
    --------
    boundary_layer_solution : How to get one.

    Notes
    -----
    ``s(x)`` is the whole solution. ``s.outer(x)`` is the smooth part, which is right away from the layers, and ``s.layer(x)`` what the layers add to it.
    ``s.sides`` says at which ends they are, and ``s.widths`` how wide: there the layer goes down to 1/e of its size.

    Examples
    --------
    >>> s = boundary_layer_solution(1, 1, 0, left=0, right=1, eps=0.01)
    >>> s
    <solution with a layer at the left, 0.01 wide>
    >>> s.outer(0.5) == s(0.5), round(s.outer(0), 3), abs(s(0)) < Num("1e-12")
    (True, Num('2.745'), True)
    """

    def __init__(self, eps, on, outer, layers):
        self.eps, self._on, self._outer, self._layers = eps, on, outer, layers
        self.sides = [side for side, _, _ in layers]
        self.widths = [width for _, width, _ in layers]

    def __repr__(self):
        parts = [f"at the {side}, {width:.3} wide" for side, width in zip(self.sides, self.widths)]
        return f"<solution with {'a layer' if len(parts) == 1 else 'layers'} {' and '.join(parts)}>"

    def _place(self, x):
        x = Num(x)
        if not x.is_real() or not self._on[0] <= x <= self._on[1]:
            raise ValueError("x must be between the ends")
        return x

    def _shown(self, v):
        return _round_to(v, max(abs(v), Num(1)), _DIGITS)

    def outer(self, x):
        """The solution without its layers."""
        return self._shown(self._outer(self._place(x)))

    def layer(self, x):
        """What the layers add."""
        x = self._place(x)
        return self._shown(sum((f(x) for _, _, f in self._layers), Num(0)))

    def __call__(self, x):
        x = self._place(x)
        return self._shown(self._outer(x) + sum((f(x) for _, _, f in self._layers), Num(0)))


def _function(f, name):
    if isinstance(f, (int, float, Num)):
        c = Num(f)
        return lambda x: c
    if not _is_function(f):
        raise TypeError(f"{name} must be a function or a number")
    return lambda x: Num(f(x))


def boundary_layer_solution(a, b, f, left, right, eps, on=(0, 1), order=1):
    """Solve eps*y'' + a(x)*y' + b(x)*y = f(x) for a small eps, with values at both ends.

    Parameters
    ----------
    a, b, f : function or number
        What stands in the equation. a must not go through 0. It can be 0 everywhere, and then b must be below 0.
    left, right : number
        The values of y at the two ends.
    eps : number
        The small number, above 0.
    on : (number, number), optional
        The ends.
    order : int, optional
        The highest power of eps in the series.

    Returns
    -------
    BoundaryLayerSolution
        The solution, and its parts.

    Raises
    ------
    ValueError
        If a goes through 0, or the solution doesn't have layers like this.

    See Also
    --------
    solve_bvp : Without a series. It needs more and more points as eps gets small, and this doesn't.
    perturbed_ode : If the small number isn't at the highest derivative.

    Notes
    -----
    Without eps the equation has only one derivative, so its solution can't fit the values at both ends. It fits one, and at the other one y changes quickly in
    a thin layer. For a above 0 that is the left end, where the layer is about eps/a wide, and for a below 0 the right end. If a is 0, there is one at each
    end, with a width of sqrt(eps/-b).

    The smooth part and the part in the layer are both series in eps, which is what one gets by matching them. The rest is about as large as
    ``eps**(order + 1)``, or sqrt(eps) if a is 0.

    Examples
    --------
    >>> s = boundary_layer_solution(lambda x: 1 + x, 1, 0, left=1, right=1, eps=0.01, order=3)
    >>> y = solve_bvp(lambda x, y, dy: -(100*((1 + x)*dy + y)), 0, 1, left=1, right=1)
    >>> abs(s(0.02) - y(0.02)) < 0.00001
    True

    Layers at both ends:

    >>> boundary_layer_solution(0, -1, -1, left=0, right=0, eps=0.0001)
    <solution with layers at the left, 0.01 wide and at the right, 0.01 wide>
    """
    eps, left, right = Num(eps), Num(left), Num(right)
    order = _whole_number(order, "order")
    if not 0 <= order <= 8:
        raise ValueError("order must be from 0 to 8")
    if not eps.is_real() or eps <= 0:
        raise ValueError("eps must be above 0")
    low, high = map(Num, on)
    if not low < high:
        raise ValueError("on must be two numbers, the smaller one first")
    a, b, f = (_function(v, name) for v, name in ((a, "a"), (b, "b"), (f, "f")))
    signs = {(v > 0) - (v < 0) for v in (a(low + (high - low) * k / 64) for k in range(65))}
    if len(signs) > 1:
        raise ValueError("a must not go through 0 between the ends, because then the layer is somewhere inside")
    sign = signs.pop()
    if not sign and any(b(low + (high - low) * k / 64) >= 0 for k in range(65)):
        raise ValueError("if a is 0, b must be below 0. Otherwise the solution swings everywhere, and there are no layers. Try wkb")
    old, last = Num.precision, None
    Num.precision = 40
    looks = [low + (high - low) * Num(p) for p in ("0.013", "0.29", "0.61", "0.97")]
    try:
        for n in (20, 32, 48, 72):
            out = _solution(a, b, f, left, right, eps, low, high, order, sign, n)
            now = [out._outer(x) for x in looks] + [g(low if side == "left" else high) for side, _, g in out._layers]
            if last is not None and all(abs(u - v) <= Num(10) ** -_DIGITS * max(1, abs(u)) for u, v in zip(now, last)):
                return out
            last = now
    finally:
        Num.precision = old
    raise ArithmeticError("this doesn't settle down. Are a, b and f smooth?")


def _solution(a, b, f, left, right, eps, low, high, order, sign, n):
    x, w, D = _chebyshev(n, low, high)
    A, B, F = [[g(t) for t in x] for g in (a, b, f)]

    def slope(v):
        return [sum((d * c for d, c in zip(row, v)), Num(0)) for row in D]

    def first_order(p, q, r, end, value):
        """p*y' + q*y = r with y = value at x[end]."""
        rows = [[p[i] * D[i][j] + (q[i] if i == j else 0) for j in range(n + 1)] for i in range(n + 1)]
        right = list(r)
        rows[end], right[end] = [Num(int(j == end)) for j in range(n + 1)], value
        return list(solve(Matrix(rows), Vector(right)))

    def total(parts):
        return [sum((eps**k * v[i] for k, v in enumerate(parts)), Num(0)) for i in range(n + 1)]
    if sign:
        layer, free = (0, n) if sign > 0 else (n, 0)
        given = {0: left, n: right}
        parts, r = [], F
        for k in range(order + 1):
            parts.append(first_order(A, B, r, free, given[free] if not k else Num(0)))
            r = [-v for v in slope(slope(parts[-1]))]
        outer = total(parts)
        dA = slope(A)
        waves, r = [], [Num(0)] * (n + 1)
        for k in range(order + 1):                        # a*z' = (b - a')*z + z'' of the one before
            waves.append(first_order(A, [d - v for d, v in zip(dA, B)], r, layer, Num(int(not k))))
            r = slope(slope(waves[-1]))
        z = _Curve(x, w, total(waves))
        area = _Curve(x, w, first_order([Num(1)] * (n + 1), [Num(0)] * (n + 1), A, layer, Num(0)))
        size = given[layer] - outer[layer]
        return BoundaryLayerSolution(eps, (low, high), _Curve(x, w, outer), [
            ("left" if sign > 0 else "right", eps / abs(A[layer]), lambda t: size * z(t) * exp(-area(t) / eps))])
    parts, r = [], F
    for k in range(order + 1):
        parts.append([v / c for v, c in zip(r, B)])
        r = [-v for v in slope(slope(parts[-1]))]
    outer = total(parts)
    roots, layers = [sqrt(-v) for v in B], []
    for side, end, value in (("left", 0, left), ("right", n, right)):
        area = _Curve(x, w, first_order([Num(1)] * (n + 1), [Num(0)] * (n + 1), roots, end, Num(0)))

        def g(t, area=area, size=value - outer[end], top=roots[end], root=_Curve(x, w, roots)):
            return size * sqrt(top / root(t)) * exp(-abs(area(t)) / sqrt(eps))
        layers.append((side, sqrt(eps) / roots[end], g))
    return BoundaryLayerSolution(eps, (low, high), _Curve(x, w, outer), layers)
