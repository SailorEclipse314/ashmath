"""Fundamental solutions: what a differential operator turns into a spike."""

from ..core.expressions import _call, _Formula, _K, _put, _simplify, Expr
from ..core.functions import sqrt
from ..core.num import I, Num
from ..core.precision import _nice
from .boxes import _box_integral
from .distributions import _factor_text, _inside, _nicer, _operator, _Piece, _plain, _Rule, Distribution
from .smoothness import _names

__all__ = ["fundamental_solution"]


def _written(v):
    return _nice(v, max(Num.precision - 8, 2 * Num.precision // 3), Num.precision)


def _ordinary(c):
    """For an operator in one variable: 0 for x < 0, and then the solution that starts with the jump that gives the spike."""
    from ..transforms.integral_transforms import inverse_laplace_transform
    m = max(k for k, in c)
    s = Expr("x", 0)
    if not m:
        return Distribution.delta(0) / c[0,]
    top = c[m,]
    bottom = _K(0)
    for (k,), v in sorted(c.items(), reverse=True):
        v = v / top
        bottom = bottom + (_written(v) if v.is_real() else _written(v.real) + _written(v.imag) * _K(I)) * s**k
    f = inverse_laplace_transform(_Formula(1 / bottom, ["s"]))
    if getattr(f, "tree", None) is None:
        from ..calculus.roots import polyroots       # one factor D - r after the other
        Num.precision += 20
        try:
            out = Distribution.delta(0) / top
            for r in polyroots([Num(c.get((k,), 0)) / top for k in range(m, -1, -1)]):
                rate = _written(r) if r.is_real() else _written(r.real) + _written(r.imag) * _K(I)
                out = out.convolve(Distribution._make([_Piece(_call("exp", rate * s), [(Num(0), None)])], [], ["x"]))
        finally:
            Num.precision -= 20
        return Distribution._make([p.but(f=_simplify(_nicer(p.f))) for p in out._pieces], [], ["x"])
    return Distribution._make([_Piece(_simplify(f.tree / _K(top)), [(Num(0), None)])], [], ["x"])


def _squares(names):
    out = _K(0)
    for j in names:
        out = out + Expr("x", j)**2
    return out


def _around(n):
    """How large the unit sphere in n dimensions is."""
    from ..special.gamma_family import gamma
    return 2 * _call("sqrt", Expr("pi"))**n / _written(gamma(Num(n) / 2) / Num.pi().sqrt() if n % 2 else gamma(Num(n) / 2)) \
        / (_call("sqrt", Expr("pi")) if n % 2 else 1)


def _still(n, a, k):
    """For a*(the Laplacian) + k. The solution depends only on the distance r."""
    space, r2 = range(n), _squares(range(n))
    whole, x = [(None, None)] * n, Expr("x", 0)
    r, b = _call("sqrt", r2), k / a
    if n == 1:
        size = _call("abs", x)
        if not b:
            f = size / 2
        elif b > 0:
            w = _written(sqrt(b))
            f = _call("sin", w * size) / (2 * w)
        else:
            w = _written(sqrt(-b))
            f = -_call("exp", -w * size) / (2 * w)
    elif not b:
        f = _call("ln", r2) / (4 * Expr("pi")) if n == 2 else -1 / (_K(n - 2) * _simplify(_around(n)) * (r if n == 3 else r2**(_K(n - 2) / 2)))
    elif n == 3:
        w = _written(sqrt(abs(b)))
        f = -(_call("cos", w * r) if b > 0 else _call("exp", -w * r)) / (4 * Expr("pi") * r)
    else:
        raise ValueError("with a number beside the Laplacian there are formulas for 1 and 3 variables")
    f = _simplify(f / _K(a))
    return Distribution._make([_Piece(f, whole)] if space else [], [], _names(n))


def _heat(n, a, c):
    """For a D_t - c (Laplacian in the others)."""
    c = c / a
    if not c > 0:
        raise ValueError("this heat equation runs backwards, and has no such solution")
    t, below = Expr("x", 0), 4 * Expr("pi") * _written(c) * Expr("x", 0)
    f = _call("exp", -_squares(range(1, n)) / (4 * _written(c) * t)) / _call("sqrt", below)**(n - 1) / _K(a)
    return Distribution._make([_Piece(_simplify(f), [(Num(0), None)] + [(None, None)] * (n - 1))], [], _time_names(n))


def _time_names(n):
    return ["t"] + ["x", "y", "z"][:n - 1] if n <= 4 else ["t"] + [f"x{k}" for k in range(1, n)]


def _wave(n, a, c):
    """For a D_t**2 - c (Laplacian in the others), with the speed v = sqrt(c/a). It is spread over |x| < v t, and only over |x| = v t for three
    dimensions of space."""
    v = sqrt(c / a)
    space = n - 1
    if space > 3:
        raise ValueError("the wave equation is only there for up to 3 dimensions of space")

    t, u, w = (Expr("x", j) for j in range(3))
    ahead, whole = _written(v) * t, [(Num(0), Num.pi() / 2), (Num.pi() / 2, Num.pi())]
    if space == 1:                                # x = v t u
        place, size, others = [t, ahead * u], t / 2, [[(Num(-1), Num(0)), (Num(0), Num(1))]]
    else:
        turn = [(Num.pi() * k / 2, Num.pi() * (k + 1) / 2) for k in range(4)]
        out = ahead * _call("sin", u)              # the distance from the middle
        place = [t, out * _call("cos", w), out * _call("sin", w)] + [ahead * _call("cos", u)] * (space == 3)
        # for two dimensions of space the angle takes the root away
        size, others = t * _call("sin", u) / ((2 if space == 2 else 4) * Expr("pi")), [whole[:1] if space == 2 else whole, turn]

    def act(phi, precision):
        low, high = phi._box[0]
        low = Num(0) if low is None else max(low, Num(0))
        if high is not None and high <= low:
            return Num(0), Num(0)
        if precision > (9 if space == 1 else 6):
            found = _all_digits(phi, precision)
            if found is not None:
                return found
        digits = min(precision, 9 if space == 1 else 6)
        limits = [(p, a, b) for p, (a, b) in zip(place[1:], _inside(phi._box, 16)[1:])]
        value = _box_integral(_put(phi._tree, place, {}) * size, [[(low, high)]] + others, digits, limits)
        return value, abs(value) * Num(10)**-digits

    def _all_digits(phi, precision):
        """With space alone: the wave is at the distance r at the time r/v. Two dimensions are three in which nothing depends on the third."""
        from .nested import _measured
        box = _inside(phi._box, precision + 10)
        low, high = box[0]
        if space == 1:
            box[0] = (Num(0) if low is None else max(low, Num(0)), high)
            return _measured(phi._tree / (2 * _written(v)), [[ends] for ends in box], precision, [_written(v) * t - u, _written(v) * t + u])
        square = _squares(range(3))
        r, speed = _call("sqrt", square), _written(v)
        where = [_simplify(r / speed)] + [Expr("x", j) for j in range(space)]
        f = _simplify(_put(phi._tree, where, {}) / (4 * Expr("pi") * _simplify(speed**2) * r))
        above = [] if high is None else [_simplify((speed * _K(high))**2 - square)]
        if low is not None and low > 0:
            above.append(_simplify(square - (speed * _K(low))**2))
        half = space == 2
        found = _measured(f * 2 if half else f, [[ends] for ends in box[1:]] + [[(Num(0), None)]] * half, precision, above)
        return found
    speed = _Formula(_written(v), []).text
    ahead = "t" if speed == "1" else f"{speed}*t"
    text = [f"[abs(x) < {ahead}]/{_plain(_factor_text(_simplify(2 * _written(v)), []))}",
            f"[r < {ahead}]/(2*pi()*{'' if speed == '1' else speed + '*'}sqrt({ahead if speed == '1' else f'({ahead})'}**2 - r**2))",
            f"delta(r - {ahead})/(4*pi()*r)" if speed == "1" else f"delta(r - {ahead})/(4*pi()*{speed}*r)"][space - 1]
    return Distribution._make([], [(1 / a, _Rule(act, text, ("wave", space, str(v))))], _time_names(n))


def fundamental_solution(operator, dimension=None):
    """What a differential operator with fixed numbers turns into a spike at 0. With it you can solve the equation for any right side f: the solution
    is the convolution with f.

    Parameters
    ----------
    operator : function
        A polynomial in the derivatives by each variable, such as ``lambda D: D**2 + 1`` or ``lambda Dx, Dy: Dx**2 + Dy**2``.
    dimension : int, optional
        Isn't needed. It is checked if you give it.

    Returns
    -------
    Distribution
        E with E.apply(operator) equal to delta. With time in it, E is 0 before 0.

    Raises
    ------
    ValueError
        If there is no formula for this operator here.

    See Also
    --------
    Distribution.convolve : Solves the equation with it.
    Distribution.apply : Applies the operator.
    solve_ode, solve_pde : Solve equations with starting values.
    laplacian : The operator for functions.

    Notes
    -----
    In one variable all operators work whose roots have formulas. In several, these are known, also with other numbers in front:

    * ``Dx**2 + Dy**2`` + ... in any number of variables: the potential of a point
    * the same plus a number, in 3 variables (Helmholtz' and Yukawa's equations)
    * ``Dt - Dx**2 - Dy**2`` - ...: heat from a point, for a first variable that comes once
    * ``Dt**2 - Dx**2 - Dy**2`` - ...: a wave from a point, with up to 3 more variables
    * ``Dx + I*Dy``, whose solutions are the analytic functions

    There are always others: any solution of the equation without a right side can be added.

    Examples
    --------
    A weight on a spring that is hit once:

    >>> E = fundamental_solution(lambda D: D**2 + 1)
    >>> E
    <distribution of x: sin(x) for x > 0>
    >>> E.apply(lambda D: D**2 + 1)
    <distribution of x: delta(x)>

    Pushed with the force x from time 0 on:

    >>> E.convolve(Distribution(lambda x: x, on=(0, None)))
    <distribution of x: x - sin(x) for x > 0>

    The potential of a point in space, and heat from a point:

    >>> fundamental_solution(lambda Dx, Dy, Dz: Dx**2 + Dy**2 + Dz**2)
    <distribution of x, y, z: -1/(4*pi()*sqrt(x**2 + y**2 + z**2))>
    >>> fundamental_solution(lambda Dt, Dx: Dt - Dx**2)
    <distribution of t, x: exp(-x**2/(4*t))/sqrt(4*pi()*t) for t > 0>
    """
    if not callable(operator):
        raise TypeError("the operator must be a function like lambda D: D**2 + 1")
    from ..core.expressions import _var_names
    n = len(_var_names(operator))
    if dimension is not None and dimension != n:
        raise ValueError(f"the operator has {n} variables, not {dimension}")
    c = _operator(operator, n)
    if not c:
        raise ValueError("the operator must not be 0")
    if n == 1:
        return _ordinary(c) if set(c) != {(2,)} else _still(1, c[2,], Num(0))

    def unit(j, k):
        return tuple(k * (i == j) for i in range(n))
    zero = (0,) * n
    second = [c.get(unit(j, 2)) for j in range(n)]
    first = [c.get(unit(j, 1)) for j in range(n)]
    real = all(v.is_real() for v in c.values())
    rest = c.get(zero, Num(0))
    count = len(c) - (zero in c)
    if real and None not in second and count == n and len(set(map(str, second))) == 1:
        return _still(n, second[0], rest)
    if real and count == n and not rest and None not in second[1:] and len(set(map(str, second[1:]))) == 1:
        if first[0] is not None:
            return _heat(n, first[0], -second[1])
        if second[0] is not None and second[0] * second[1] < 0:
            return _wave(n, second[0], -second[1])
    if n == 2 and count == 2 and not rest and None not in first and abs(first[1] / first[0] - I) * abs(first[1] / first[0] + I) < Num(10)**-40:
        a, sign = first[0], 1 if (first[1] / first[0]).imag > 0 else -1           # (Dx + i Dy)/2 of 1/(pi z) is delta
        x, y = Expr("x", 0), Expr("x", 1)
        return Distribution._make([_Piece(_simplify((x - _K(sign * I) * y) / (2 * Expr("pi") * _K(a) * (x**2 + y**2))), [(None, None)] * 2)],
                                  [], ["x", "y"])
    raise ValueError("there is no formula for this operator here. help(fundamental_solution) says which ones there are")
