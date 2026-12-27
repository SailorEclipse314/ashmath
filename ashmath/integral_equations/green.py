"""Green's functions of linear differential equations with fixed numbers, as formulas."""

from ..calculus.roots import polyroots
from ..core.expressions import _call, _evaluate, _Formula, _K, _put, _simplify, Expr
from ..core.functions import cos, cosh, exp, sin, sinh, tan, tanh
from ..core.num import Num
from ..core.precision import _fraction_near, _round_to
from ..core.vector import _is_function
from ..distribution_theory.distributions import _operator, _plain
from ..measure_theory.integrating import _infinite, _integrate
from .kernels import _known, _reduced, _two_ends

__all__ = ["green_function", "GreenFunction"]

_X, _S = Expr("x", 0), Expr("x", 1)
_NAMED = {"dirichlet": [0], "neumann": [1], "clamped": [0, 1], "hinged": [0, 2], "free": [2, 3], "sliding": [1, 3]}


class _Wave:
    """x**m * exp(a*x) * (1, cos(w*x) or sin(w*x)), or cosh(a*x) and sinh(a*x) for m = 0."""

    def __init__(self, kind, a, w=0, m=0):
        self.kind, self.a, self.w, self.m = kind, a, w, m

    def series(self, n):
        """Its first n derivatives at 0."""
        a, w, m, one = self.a, self.w, self.m, Num(1)
        if self.kind in ("cosh", "sinh"):
            return [a**k if k % 2 == (self.kind == "sinh") else Num(0) for k in range(n)]
        base = [(one, Num(0))]                            # (a + i*w)**k
        for _ in range(n):
            u, v = base[-1]
            base.append((u * a - v * w, u * w + v * a))
        part = 1 if self.kind == "sin" else 0
        out, fall = [], 1
        for k in range(n):
            if k < m:
                out.append(Num(0))
                continue
            fall = 1
            for j in range(m):
                fall *= k - j                             # k!/(k - m)!
            out.append(fall * base[k - m][part])
        return out

    def at(self, y, n):
        """Its first n derivatives at y."""
        a, w, m = self.a, self.w, self.m
        if self.kind in ("cosh", "sinh"):
            u = (cosh(a * y), sinh(a * y)) if self.kind == "cosh" else (sinh(a * y), cosh(a * y))
            return [a**k * u[k % 2] for k in range(n)]
        size, c, s = exp(a * y), cos(w * y), sin(w * y)
        lines = [(size * c, size * s)]
        for _ in range(n):
            u, v = lines[-1]
            lines.append((u * a - v * w, u * w + v * a))
        part = 1 if self.kind == "sin" else 0
        out = []
        for k in range(n):                                # Leibniz' rule for y**m times it
            total, choose, fall = Num(0), 1, 1
            for j in range(min(k, m) + 1):
                total += choose * fall * y ** (m - j) * lines[k - j][part]
                choose, fall = choose * (k - j) // (j + 1), fall * (m - j)
            out.append(total)
        return out

    def tree(self, y):
        a = _known(self.a, 35)
        if self.kind in ("cosh", "sinh"):
            return _call(self.kind, a * y)
        out = y**self.m if self.m else _K(1)
        if self.a:
            out = out * _call("exp", a * y)
        return out * _call(self.kind, _known(self.w, 35) * y) if self.w else out


def _waves(c, pairs):
    """The solutions of the equation without a right side. With pairs, exp(a*x) and exp(-a*x) become cosh and sinh."""
    n = max(c)
    p = [c.get(k, Num(0)) / c[n] for k in range(n, -1, -1)]
    low = next(k for k in range(n + 1) if p[n - k])          # that many times the root 0
    todo, out = [], [_Wave("1", Num(0), m=m) for m in range(low)]
    if n - low:
        gap = Num(10) ** (-Num.precision // (3 * n) - 1)
        for r in polyroots(p[:n + 1 - low]):
            r = Num(r)
            for group in todo:
                if abs(group[0] - r) < gap * max(1, abs(r)):
                    group.append(r)
                    break
            else:
                todo.append([r])
    found = []
    for group in todo:
        r = sum(group, Num(0)) / len(group)
        tiny = Num(10) ** (-Num.precision // 2) * max(1, abs(r))
        a, w = r.real, r.imag
        a, w = Num(0) if abs(a) < tiny else a, Num(0) if abs(w) < tiny else w
        if w >= 0:
            found.append((a, w, len(group)))
    for a, w, count in sorted(found, key=lambda v: (v[1], abs(v[0]), v[0])):
        other = pairs and not w and count == 1 and any(not v[1] and v[2] == 1 and abs(v[0] + a) < Num("1e-20") for v in found)
        if other:
            if a > 0:
                out += [_Wave("sinh", a), _Wave("cosh", a)]
            continue
        for m in range(count):
            out += [_Wave("sin", a, w, m), _Wave("cos", a, w, m)] if w else [_Wave("1", a, m=m)]
    return out


def _spike(c, count):
    """The derivatives at 0 of the solution that starts with the jump of a spike."""
    n = max(c)
    out = [Num(0)] * (n - 1) + [1 / c[n]]
    while len(out) < count:
        out.append(-sum((v * out[len(out) - n + k] for k, v in c.items() if k < n), Num(0)) / c[n])
    return out


def _solved(rows, right):
    """The solution of rows*x = right, where right is a list of columns."""
    out = []
    for column in right:
        x, free = _reduced(rows, column)
        if free or x is None:
            raise ZeroDivisionError("the equation without a right side has a solution that fits the conditions (0 is an eigenvalue), so there is no Green's "
                                    "function")
        out.append(x)
    return out


def _grows(wave, side):
    """Isn't it bounded towards the infinite end on this side?"""
    rate = wave.a * side
    return rate > 0 or not rate and wave.m > 0


def _below(c, low, high, left, right):
    """G(x, s) for x < s, as (W, waves of x, waves of s, u, v): the sum of W[j][k] * wave_j(u) * wave_k(v)."""
    n = max(c)
    far = _infinite(low) or _infinite(high)
    waves = _waves(c, not far)
    spike = _spike(c, 2 * n + max([0] + [k for b in left + right for k in b]))
    start = [w.series(n) for w in waves]                  # start[j][k] = k-th derivative of wave j at 0
    across = [[start[j][k] for j in range(n)] for k in range(n)]
    anchor = high if _infinite(low) and not _infinite(high) else low
    if _infinite(anchor):
        anchor = Num(0)
    back = _infinite(high)                                # with waves of -(s - anchor) instead of high - s
    rows, right_sides = [], []                            # right_sides[i][l] = l-th derivative by s-like variable at 0

    def condition(b, end):
        parts = [w.at(end - anchor, max(b) + 1) for w in waves]
        return [sum((v * p[k] for k, v in b.items()), Num(0)) for p in parts]
    zero = [Num(0)] * n
    if _infinite(low):
        chosen = [j for j, w in enumerate(waves) if _grows(w, -1)]
        for j in chosen:
            rows.append([Num(int(i == j)) for i in range(n)])
            right_sides.append(zero)
    for b in left:
        rows.append(condition(b, low))
        right_sides.append(zero)
    if back:
        # the coefficients of spike(x - s) in the waves of x - anchor, and their derivatives by v = anchor - s at 0
        c_of = _solved(across, [[spike[k + m] for k in range(n)] for m in range(n)])
        for j, w in enumerate(waves):
            if _grows(w, 1):
                rows.append([Num(int(i == j)) for i in range(n)])
                right_sides.append([-c_of[m][j] for m in range(n)])
    for b in right:
        rows.append(condition(b, high))                   # and by v = high - s
        right_sides.append([-sum((v * spike[k + m] for k, v in b.items()), Num(0)) for m in range(n)])
    if len(rows) != n:
        need = "more" if len(rows) < n else "fewer"
        raise ValueError(f"an equation of order {n} needs {need} conditions than these. Bounded solutions count as one for each part that grows")
    a = _solved(rows, [[r[m] for r in right_sides] for m in range(n)])      # a[m][j] = m-th derivative of a_j at 0
    W = [_solved(across, [[a[m][j] for m in range(n)]])[0] for j in range(n)]
    return W, waves, (_X - _known(anchor, 30) if anchor else _X), (_known(anchor, 30) - _S if anchor else -_S) if back else _known(high, 30) - _S


def _number(v, sizes, shown=None):
    """A number as a formula, also as a fraction of what is in sizes, a list of (number, formula)."""
    for size, tree in [(Num(1), None)] + sizes:
        part = v * size
        t = _known(part, 28)
        if t.op != "c" or _fraction_near(part, 28) is not None and abs(part) < 10**6:
            return t if tree is None else t / tree
    return _K(_round_to(v, abs(v), 28))


def _written(W, waves, u, v, length):
    """The formula, as a product if it is one."""
    n, top = len(W), max((abs(c) for row in W for c in row), default=Num(0))
    if not top:
        return _K(0)
    W = [[c if abs(c) > top * Num("1e-24") else Num(0) for c in row] for row in W]
    sizes = []
    if length is not None:
        for w in waves:
            for name, f in (("sinh", sinh), ("cosh", cosh), ("tanh", tanh)) if w.kind in ("cosh", "sinh") else \
                    (("sin", sin), ("cos", cos), ("tan", tan)) if w.w and not w.a else ():
                rate = w.w or w.a
                size = f(rate * length)
                if abs(size) > Num("1e-20"):
                    sizes.append((size, _call(name, _simplify(_known(rate, 35) * _known(length, 30)))))
    j, k = max(((j, k) for j in range(n) for k in range(n)), key=lambda p: abs(W[p[0]][p[1]]))
    lead = W[j][k]
    column, row = [r[k] for r in W], [c / lead for c in W[j]]
    if all(abs(W[a][b] - column[a] * row[b]) <= top * Num("1e-22") for a in range(n) for b in range(n)):
        first, second = [c / lead for c in column], row

        def tidy(p):                                      # the last number that isn't 0 becomes 1
            c = next(c for c in reversed(p) if c)
            return [d / c for d in p], c
        first, a = tidy(first)
        second, b = tidy(second)

        def total(p, y):
            out = _K(0)
            for c, w in zip(p, waves):
                if c:
                    out = out + _number(c, sizes) * w.tree(y)
            return _simplify(out)
        return _number(lead * a * b, sizes) * total(first, u) * total(second, v)
    out = _K(0)
    for a in range(n):
        for b in range(n):
            if W[a][b]:
                out = out + _number(W[a][b], sizes) * waves[a].tree(u) * waves[b].tree(v)
    if not any(w.a or w.w for w in waves):
        plain = _K(0)
        for (a, b), v in sorted(_operator(_Formula(out, ["x", "s"]), 2).items(), key=lambda p: (-sum(p[0]), -p[0][0])):
            if abs(v) > top * Num("1e-22"):
                plain = plain + _known(v, 24) * _X**a * _S**b
        return _simplify(plain)
    return _simplify(out)


def _read_conditions(b, order, default):
    """A list of {order: number} from what the user gave for one end."""
    if b is None:
        b = default
    if isinstance(b, str):
        if b == "initial":
            return [{k: Num(1)} for k in range(order)]
        if b not in _NAMED:
            raise ValueError(f'a condition must be a function like lambda D: 1 + 2*D, or one of {", ".join(map(repr, _NAMED))}, "initial" and "periodic"')
        return [{k: Num(1)} for k in _NAMED[b]]
    out = []
    for f in b if isinstance(b, (list, tuple)) else [b]:
        if isinstance(f, str):
            out += _read_conditions(f, order, default)
            continue
        c = {0: Num(f)} if isinstance(f, (int, float, Num)) else {k: v for (k,), v in _operator(f, 1).items()}
        if not c or not any(c.values()):
            raise ValueError("a condition must not be 0")
        if max(c) >= order:
            raise ValueError(f"for an equation of order {order} the conditions can only have derivatives up to {order - 1}")
        out.append(c)
    return out


class GreenFunction:
    """Green's function G(x, s) of a differential equation: the solution for a spike at s.

    See Also
    --------
    green_function : How to get one.

    Notes
    -----
    ``G(x, s)`` is its value, ``G.below`` the formula for x < s and ``G.above`` the one for x > s, both functions of x and s.

    Examples
    --------
    >>> G = green_function(lambda D: -D**2)
    >>> G
    <Green's function of x and s: x*(1 - s) for x < s, (1 - x)*s for x > s>
    >>> G(0.25, 0.5), G.below(0.25, 0.5), G.is_symmetric
    (Num('0.125'), Num('0.125'), True)
    """

    def __init__(self, c, ends, below, above, conditions, order):
        self._c, self._ends, self._conditions = c, ends, conditions
        self.below, self.above, self.order = _Formula(below, ["x", "s"]), _Formula(above, ["x", "s"]), order
        self._names = ["x", "s"]

    def __repr__(self):
        return f"<Green's function of x and s: {_plain(self.below.text)} for x < s, {_plain(self.above.text)} for x > s>"

    def _inside(self, *places):
        low, high = self._ends
        for v in places:
            if not v.is_real() or not _infinite(low) and v < low or not _infinite(high) and v > high:
                raise ValueError("x and s must be in the interval")

    def _exact(self, x, s):
        return Num((self.below if x < s else self.above)(x, s))

    def __call__(self, x, s):
        x, s = Num(x), Num(s)
        self._inside(x, s)
        v = self._exact(x, s)
        return _round_to(v, max(abs(v), Num("1e-20")), 15)

    @property
    def is_symmetric(self):
        """Is G(x, s) = G(s, x)? Then a push at s moves x just as much as a push at x moves s."""
        swapped = _put(self.below.tree, [_S, _X], {})
        places = [self._somewhere(p, q) for p, q in (("0.31", "0.17"), ("0.83", "0.29"), ("0.66", "0.58"))]
        for x, s in places:
            a, b = Num(_evaluate(swapped, [x, s], {})), Num(self.above(x, s))
            if abs(a - b) > Num("1e-18") * max(abs(a), abs(b), Num("1e-10")):
                return False
        return True

    def _somewhere(self, *parts):
        low, high = self._ends
        start = high - 1 if _infinite(low) and not _infinite(high) else Num(0) if _infinite(low) else low
        size = Num(1) if _infinite(low) or _infinite(high) else high - low
        return [start + size * Num(p) for p in parts]

    def solve(self, f, left=None, right=None):
        """Solve the equation for a right side f.

        Parameters
        ----------
        f : function or number
            The right side.
        left, right : list of number, optional
            What the conditions at the left and at the right give, if it isn't 0.

        Returns
        -------
        function
            The solution, with about 15 digits. It's the integral of G(x, s)*f(s), and what the ends add.
        """
        from .fredholm import _right_side, _whole
        f = _right_side(f)
        low, high = self._ends
        extra = self._from_ends(left, right)

        def u(x):
            x = Num(x)
            self._inside(x)
            total = extra(x)
            for a, b, G in ((low, x, self.above), (x, high, self.below)):
                if a != b:
                    total += _integrate(lambda s, G=G: Num(G(x, s)) * f(s), _whole(a, b), precision=18)
            return _round_to(total, max(abs(total), Num("1e-15")), 15)
        return u

    def _from_ends(self, left, right):
        if left is None and right is None:
            return lambda x: Num(0)
        low, high = self._ends
        if self._conditions is None or _infinite(low) or _infinite(high):
            raise ValueError("this needs conditions at two ends that aren't infinite")
        given = []
        for values, b in ((left, self._conditions[0]), (right, self._conditions[1])):
            values = [0] * len(b) if values is None else list(values) if isinstance(values, (list, tuple)) else [values]
            if len(values) != len(b):
                raise ValueError("there must be one number for each condition")
            given += map(Num, values)
        waves = _waves(self._c, True)
        rows = []
        for end, conditions in zip((low, high), self._conditions):
            for b in conditions:
                parts = [w.at(end - low, max(b) + 1) for w in waves]
                rows.append([sum((v * p[k] for k, v in b.items()), Num(0)) for p in parts])
        numbers = _solved(rows, [given])[0]
        return lambda x: sum((c * w.at(x - low, 1)[0] for c, w in zip(numbers, waves)), Num(0))

    def to_integral_operator(self):
        """The integral operator with the kernel G, which is the inverse of the differential operator."""
        from ..operator_theory.integral_operators import IntegralOperator
        return IntegralOperator(self._exact, self._ends)


def green_function(operator, on="[0, 1]", left=None, right=None):
    """Green's function of a differential equation with fixed numbers and conditions at the ends.

    It is the solution G(x, s) for a spike at s, so that the solution for any right side f is the integral of G(x, s)*f(s).

    Parameters
    ----------
    operator : function
        A polynomial in the derivative, such as ``lambda D: -D**2`` for -u'' = f, or ``lambda D: D**4`` for a beam.
    on : str or pair, optional
        The interval. An end can be infinite, and there the solutions must be bounded.
    left, right : str, function or list, optional
        The conditions at the ends. Each is "dirichlet" (u = 0), "neumann" (u' = 0), "clamped" (u = u' = 0), "hinged" (u = u'' = 0), "free"
        (u'' = u''' = 0), "sliding" (u' = u''' = 0), a function such as ``lambda D: 1 + 2*D`` for u + 2*u' = 0, or a list of them. With "initial" all
        of them are at the left, and with "periodic" both ends fit together. If you leave them out, u and so many derivatives are 0 at both ends that it's enough,
        and an equation of odd order has one more at the left.

    Returns
    -------
    GreenFunction
        G, with a formula for x < s and one for x > s.

    Raises
    ------
    ZeroDivisionError
        If 0 is an eigenvalue: then the equation has no solution, or many.
    ValueError
        If there are too many or too few conditions, or they can't be used.

    See Also
    --------
    fundamental_solution : Without conditions, and also for several variables.
    method_of_images : For heat, waves and potentials between walls.
    SturmLiouvilleOperator : Its Green's function, for equations with functions in front of the derivatives.
    solve_bvp : Solve an equation without it.

    Notes
    -----
    Some books have a different sign: here the operator turns G into delta(x - s), so for -u'' = f put ``-D**2``.

    Examples
    --------
    A string that is pushed at s:

    >>> green_function(lambda D: -D**2)
    <Green's function of x and s: x*(1 - s) for x < s, (1 - x)*s for x > s>

    With a free end, on the whole line, and around a circle:

    >>> green_function(lambda D: -D**2, right="neumann")
    <Green's function of x and s: x for x < s, s for x > s>
    >>> green_function(lambda D: 1 - D**2, on=(-inf, inf))
    <Green's function of x and s: exp(x - s)/2 for x < s, exp(s - x)/2 for x > s>
    >>> green_function(lambda D: 4 - D**2, left="periodic")
    <Green's function of x and s: cosh(2*x - 2*s + 1)/(4*sinh(1)) for x < s, cosh(2*x - 2*s - 1)/(4*sinh(1)) for x > s>

    A beam that is clamped at the left, with the weight 1 everywhere:

    >>> G = green_function(lambda D: D**4, left="clamped", right="free")
    >>> G.solve(1)(1)                                    # 1/8
    Num('0.125')
    """
    if not _is_function(operator):
        raise TypeError("the operator must be a function like lambda D: -D**2")
    c = {k: v for (k,), v in _operator(operator, 1).items() if v}
    order = max(c, default=0)
    if not order:
        raise ValueError("the operator needs a derivative")
    if order > 8:
        raise ValueError("this is for orders up to 8")
    if not all(v.is_real() for v in c.values()):
        raise ValueError("the numbers in the operator must be real")
    low, high = _two_ends(on)
    if "periodic" in (left, right):
        if left not in (None, "periodic") or right not in (None, "periodic"):
            raise ValueError('"periodic" is for both ends')
        if _infinite(low) or _infinite(high):
            raise ValueError("a period must be finite")
        below, above = _periodic(c, order, high - low)
        return GreenFunction(c, (low, high), below, above, None, order)
    if left == "initial" and not right and not _infinite(low):
        start = _read_conditions(left, order, [])
        return GreenFunction(c, (low, high), _K(0), _later(c, order), (start, []), order)
    first, last = [], []
    if not _infinite(low):
        first = [{k: Num(1)} for k in range((order + 1) // 2)]
    if not _infinite(high):
        last = [{k: Num(1)} for k in range(order // 2)]
    if _infinite(high) and not _infinite(low):            # as many as are left, after the parts that grow
        first = [{k: Num(1)} for k in range(order - sum(_grows(w, 1) for w in _waves(c, False)))]
    if _infinite(low) and not _infinite(high):
        last = [{k: Num(1)} for k in range(order - sum(_grows(w, -1) for w in _waves(c, False)))]
    b, d = _conditions(left, order, first), _conditions(right, order, last)
    if b and _infinite(low) or d and _infinite(high):
        raise ValueError("at an infinite end the solutions must be bounded, and there are no other conditions")
    length = None if _infinite(low) or _infinite(high) else high - low
    if _infinite(low) and _infinite(high):
        below, above = _everywhere(c, order)
        return GreenFunction(c, (low, high), below, above, None, order)
    W, waves, u, v = _below(c, low, high, b, d)
    below = _written(W, waves, u, v, length)
    if not any(map(any, W)):                              # with all conditions at the left it's only the spike's own solution, later on
        return GreenFunction(c, (low, high), below, _later(c, order), (b, d), order)
    # x > s is the same problem in a mirror
    turned = {k: v * (-1) ** k for k, v in c.items()}
    other_b, other_d = [[{k: v * (-1) ** k for k, v in f.items()} for f in side] for side in (b, d)]
    mirror = Num(0) if length is None else low + high
    W, waves, u, v = _below(turned, mirror - high, mirror - low, other_d, other_b)
    back = [_known(mirror, 30) - _X, _known(mirror, 30) - _S]
    above = _written(W, waves, _simplify(_put(u, back, {})), _simplify(_put(v, back, {})), length)
    return GreenFunction(c, (low, high), below, above, (b, d), order)


def _later(c, order):
    waves, spike = _waves(c, True), _spike(c, order)
    start = [w.series(order) for w in waves]
    numbers = _solved([[start[j][k] for j in range(order)] for k in range(order)], [spike])[0]
    out = _K(0)
    for v, w in zip(numbers, waves):
        if abs(v) > Num("1e-24"):
            out = out + _number(v, []) * w.tree(_X - _S)
    return _simplify(out)


def _conditions(b, order, default):
    return default if b is None else _read_conditions(b, order, default)


def _everywhere(c, order):
    """On the whole line G depends only on x - s."""
    waves, spike = _waves(c, False), _spike(c, order)
    left, right = [_grows(w, -1) for w in waves], [_grows(w, 1) for w in waves]
    if any(a == b for a, b in zip(left, right)):
        raise ValueError("on the whole line there is no single bounded solution, because the equation has one without a right side or needs one that grows")
    start = [w.series(order) for w in waves]
    # above - below = the spike, above without what grows to the right and below without what grows to the left
    numbers = _solved([[start[j][k] for j in range(order)] for k in range(order)], [spike])[0]
    below, above = _K(0), _K(0)
    for v, w, grows in zip(numbers, waves, right):
        if grows:
            below = below - _number(v, []) * w.tree(_X - _S)
        else:
            above = above + _number(v, []) * w.tree(_X - _S)
    return _simplify(below), _simplify(above)


def _periodic(c, order, length):
    """G = g(x - s) with g a sum of waves of x - s - length/2, and one step more for x < s."""
    waves, half = _waves(c, True), length / 2
    after, before = [w.at(-half, order) for w in waves], [w.at(half, order) for w in waves]
    rows = [[a[k] - b[k] for a, b in zip(after, before)] for k in range(order)]
    numbers = _solved(rows, [[Num(0)] * (order - 1) + [1 / c[order]]])[0]
    sizes = []
    for w in waves:
        for name, f in (("sinh", sinh),) if w.kind == "sinh" else (("sin", sin),) if w.w and not w.a else ():
            size = f((w.w or w.a) * half)
            if abs(size) > Num("1e-20"):
                sizes.append((size, _call(name, _simplify(_known((w.w or w.a) * half, 30)))))

    def total(y):
        out = _K(0)
        for v, w in zip(numbers, waves):
            if abs(v) > Num("1e-22"):
                out = out + _number(v, sizes) * w.tree(_simplify(y))
        return _simplify(out)
    middle = _known(half, 30)
    return total(_X - _S + middle), total(_X - _S - middle)
