"""Finite differences: difference operators, falling and rising powers, and weights for derivatives."""

from ..core.integers import _binomial, _product
from ..core.num import Num
from ..core.expressions import (
    _arity, _evaluate, _Formula, _K, _simplify, _trace, _unknown_names, Expr)
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _whole_number
from ..core.vector import Vector
from .antiderivatives import _put, _recognized
from .derivatives import _Unprintable
from .exact_sums import _formula_of, _gathered, _parts, _PROBLEMS, _shifted
from .fractions import _as_ratio, _exact, _NoFormula, _poly_add, _poly_mul, _trim

__all__ = ["difference", "falling_factorial", "rising_factorial", "falling_powers", "from_falling_powers",
           "difference_weights"]

_STARTS = {"forward": 0, "backward": 2, "central": 1}         # how many half steps back


def difference(f, n=1, step=1, kind="forward"):
    """The difference f(x + 1) - f(x) of a function, as a new function, or of a list of numbers.

    Parameters
    ----------
    f : function or list
        A function of one variable, or numbers in a row.
    n : int, optional
        How often to take the difference. 0 gives f itself.
    step : number, optional
        The step h. Only for functions.
    kind : {"forward", "backward", "central"}, optional
        Only for functions. forward is f(x + h) - f(x), backward is f(x) - f(x - h) and central is
        f(x + h/2) - f(x - h/2).

    Returns
    -------
    function or list
        The n-th difference of f. A function prints as a formula. A list gets shorter by n.

    Raises
    ------
    TypeError
        If f isn't a function or a list, or has several variables.
    ValueError
        If n isn't a whole number of 0 or more, step is 0, or kind is something else.

    See Also
    --------
    antidifference : The opposite.
    derivative : What the difference divided by step comes close to when step is small.
    difference_weights : Derivatives from values at any points.

    Notes
    -----
    A polynomial loses one degree each time, as with derivatives. Taking the difference of
    falling_factorial(x, n) gives n times falling_factorial(x, n - 1).

    A function with an if statement works too, but the answer can't be printed as a formula.

    Examples
    --------
    >>> difference(lambda x: x**3)
    lambda x: 3*x**2 + 3*x + 1
    >>> difference(lambda x: 2**x)
    lambda x: 2**x
    >>> difference(lambda x: x**3, 2, kind="central")
    lambda x: 6*x

    The second differences of the square numbers are all the same:

    >>> difference([0, 1, 4, 9, 16], 2)
    [2, 2, 2]
    """
    n = _whole_number(n, "difference")
    if n < 0:
        raise ValueError("n must be a whole number, 0 or more")
    if kind not in _STARTS:
        raise ValueError(f"kind must be 'forward', 'backward' or 'central', not {kind!r}")
    step = Num(step)
    if not step:
        raise ValueError("step can't be 0")
    if isinstance(f, (list, tuple, Vector)):
        if step != 1 or kind != "forward":
            raise ValueError("step and kind only work with functions")
        row = [v if isinstance(v, int) else Num(v) for v in f]
        for _ in range(n):
            row = [b - a for a, b in zip(row, row[1:])]
        return row
    if not callable(f) or isinstance(f, Num):
        raise TypeError("difference() needs a function or a list, like difference(lambda x: x**2)")
    if _arity(f) != 1:
        raise TypeError(f"f has {_arity(f)} variables, but difference() takes a function of one")
    if n == 0:
        return f
    # f(x + (i - n*back/2)*step) times these
    weights = [(-1) ** (n - i) * _binomial(n, i) for i in range(n + 1)]
    places = [_Q(2 * i - n * _STARTS[kind], 2) for i in range(n + 1)]
    tree, var = _trace(f)
    if tree is None:
        places = [step * p.num() for p in places]

        def values(x):
            total = weights[0] * f(x + places[0])
            for w, p in zip(weights[1:], places[1:]):
                total = total + w * f(x + p)
            return total
        return _Unprintable(values, getattr(f, "__name__", "f"), f"difference {n}", _trace.why)
    size = _recognized(_K(step))
    x = Expr("x", 0)
    total = _K(0)
    for w, p in zip(weights, places):
        inside = _simplify(x + size * _K(p.p) / p.q)
        total = total + w * _put(tree, inside)
    tidy = None if _unknown_names([tree]) else _tidy(tree, total, _exact(size), weights, places)
    return _Formula(_simplify(total) if tidy is None else tidy, var)


def _tidy(tree, total, step, weights, places):
    """The difference with everything that cancels out gone, or None."""
    if step is None or step.q > 10 ** 15:       # like pi, where the formula would be full of digits
        return None
    try:
        parts, out = _parts(_recognized(tree)), []
        for w, p in zip(weights, places):
            out += [q.times(w) for q in _shifted(parts, step * p)]
        answer = _formula_of(_gathered(out), Expr("x", 0))
    except _PROBLEMS:
        return None
    agreed = 0
    for x in ("0.3137", "1.2713", "2.7177", "11.317", "-0.4171", "-7.137"):    # (-1)**(2*x) isn't 1 here
        try:
            want, have = (Num(_evaluate(t, [Num(x)], {})) for t in (total, answer))
        except (ArithmeticError, ValueError):
            continue
        if abs(want - have) > Num(10) ** -(Num.precision // 2) * max(abs(want), Num(1)):
            return None
        agreed += 1
    return answer if agreed else None


# ---- falling and rising powers ----

def falling_factorial(x, n, step=1):
    """The falling factorial x (x - 1) (x - 2) ... with n factors, also called a falling power.

    Parameters
    ----------
    x : number
        Where it starts. It also works with the variable of a formula.
    n : number
        How many factors. It can be negative or not whole too.
    step : number, optional
        How much smaller each factor is than the one before.

    Returns
    -------
    int or Num
        The product, exactly if all inputs are whole numbers and n isn't negative.

    Raises
    ------
    ZeroDivisionError
        If n is negative and one of the factors below the line is 0.
    ValueError
        If n isn't whole and the answer is infinite.

    See Also
    --------
    rising_factorial : Goes up instead.
    falling_powers : Writes a polynomial with these.
    permutations, binomial : Falling factorials that count something.

    Notes
    -----
    For differences it is what ``x**n`` is for derivatives: the difference of falling_factorial(x, n)
    is n times falling_factorial(x, n - 1).

    For a negative n it is 1 / ((x + 1) (x + 2) ... (x - n)), which keeps that rule. If n isn't whole it
    is gamma(x + 1) / gamma(x - n + 1).

    Examples
    --------
    >>> falling_factorial(7, 3)
    210
    >>> falling_factorial(Num("0.5"), 2)
    Num('-0.25')
    >>> falling_factorial(3, -1)
    Num('0.25')
    >>> difference(lambda x: falling_factorial(x, 4))
    lambda x: 4*x*(x - 1)*(x - 2)
    """
    return _steps_down(x, n, step, 1, "falling_factorial")


def rising_factorial(x, n, step=1):
    """The rising factorial x (x + 1) (x + 2) ... with n factors, also called the Pochhammer symbol.

    Parameters
    ----------
    x : number
        Where it starts. It also works with the variable of a formula.
    n : number
        How many factors. It can be negative or not whole too.
    step : number, optional
        How much larger each factor is than the one before.

    Returns
    -------
    int or Num
        The product, exactly if all inputs are whole numbers and n isn't negative.

    Raises
    ------
    ZeroDivisionError
        If n is negative and one of the factors below the line is 0.
    ValueError
        If n isn't whole and the answer is infinite.

    See Also
    --------
    falling_factorial : Goes down instead.
    hyper : Series with these in them.

    Notes
    -----
    For a negative n it is 1 / ((x - 1) (x - 2) ... (x + n)). If n isn't whole it is
    gamma(x + n) / gamma(x).

    Examples
    --------
    >>> rising_factorial(3, 4)
    360
    >>> rising_factorial(1, 5) == factorial(5)
    True
    >>> formula(lambda x: rising_factorial(x, 3))
    lambda x: (x**2 + x)*(x + 2)
    """
    return _steps_down(x, n, step, -1, "rising_factorial")


def _steps_down(x, n, step, sign, name):
    """The product of n factors, starting at x and each sign*step smaller."""
    x, n, step = (Num(v) if isinstance(v, (float, str)) else v for v in (x, n, step))
    if isinstance(n, int) or isinstance(n, Num) and n.is_integer():
        n = _whole_number(n, name)
        down = sign * step
        x, down = (int(v) if isinstance(v, Num) and v.is_integer() and v.is_real() else v for v in (x, down))
        if isinstance(x, int) and isinstance(down, int):
            if n >= 0:
                return _product([x - j * down for j in range(n)])
            bottom = _product([x + j * down for j in range(1, 1 - n)])
            if not bottom:
                raise ZeroDivisionError(f"{name} is infinite here")
            return 1 / Num(bottom)
        out = 1
        for j in range(n) if n >= 0 else range(1, 1 - n):
            out = out * (x - j * down if n >= 0 else x + j * down)
        return out if n >= 0 else 1 / out
    from ..special.gamma_family import gamma
    if not step:
        return x ** n
    start = x / step if step != 1 else x
    top, bottom = (start + 1, start - n + 1) if sign > 0 else (start + n, start)
    numbers = all(isinstance(v, (int, Num)) for v in (top, bottom))
    if numbers:
        top, bottom = Num(top), Num(bottom)
        if top.is_real() and top.is_integer() and top <= 0:
            raise ValueError(f"{name} is infinite here")
        if bottom.is_real() and bottom.is_integer() and bottom <= 0:
            return Num(0)
    out = gamma(top) / gamma(bottom)
    return out if isinstance(step, int) and step == 1 else out * step ** n


def _polynomial_in(f):
    """The coefficients of a polynomial function, lowest power first, as fractions."""
    if isinstance(f, Polynomial):
        return _trim([_Q(p, q) for p, q in f.exact])
    if not callable(f) or isinstance(f, Num):
        raise TypeError("falling_powers() needs a polynomial, like falling_powers(lambda x: x**3)")
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: {_trace.why}")
    if len(var) != 1:
        raise TypeError(f"f has {len(var)} variables, but falling_powers() takes a function of one")
    try:
        ratio = _as_ratio(_recognized(tree))
    except _NoFormula:
        ratio = None
    if ratio is None or len(ratio.d) > 1:
        raise ValueError(f"{_Formula(tree, var).text} isn't a polynomial with fractions as coefficients")
    return ratio.n


def falling_powers(f, step=1):
    """Write a polynomial with falling factorials instead of powers.

    Parameters
    ----------
    f : function or Polynomial
        A polynomial with fractions as coefficients.
    step : number, optional
        The step of the falling factorials.

    Returns
    -------
    list of Num
        The numbers c for which f(x) is c[0] + c[1]*falling_factorial(x, 1) +
        c[2]*falling_factorial(x, 2) + ...

    Raises
    ------
    ValueError
        If f isn't such a polynomial, or step is 0.

    See Also
    --------
    from_falling_powers : The way back.
    falling_factorial : What the numbers belong to.
    stirling2 : The numbers for ``x**n``.

    Notes
    -----
    This is Newton's forward difference formula: c[k] is the k-th difference of f at 0, divided by k!
    (and by ``step**k``).

    It makes sums easy. The sum of falling_factorial(k, n) for k from 0 to m - 1 is
    falling_factorial(m, n + 1) / (n + 1), like the integral of ``x**n``.

    Examples
    --------
    ``x**3`` is x + 3 x (x - 1) + x (x - 1) (x - 2):

    >>> falling_powers(lambda x: x**3)
    [Num('0'), Num('1'), Num('3'), Num('1')]
    """
    p, h, out = _polynomial_in(f), _Q.of(Num(step)), []
    if not h:
        raise ValueError("step can't be 0")
    j = 0
    while p:                                    # divide by x, x - h, x - 2*h, ...
        root, value, rest = h * j, _Q(0), []
        for c in reversed(p):
            value = value * root + c
            rest.append(value)
        out.append(rest.pop().num())
        p, j = rest[::-1], j + 1
    return out or [Num(0)]


def from_falling_powers(coefficients, step=1):
    """The polynomial c[0] + c[1]*falling_factorial(x, 1) + c[2]*falling_factorial(x, 2) + ...

    Parameters
    ----------
    coefficients : list of number
        The numbers c.
    step : number, optional
        The step of the falling factorials.

    Returns
    -------
    Polynomial
        The same with ordinary powers.

    See Also
    --------
    falling_powers : The way back.
    interpolate : The polynomial through given points.

    Examples
    --------
    >>> from_falling_powers([0, 1, 3, 1])
    x**3
    >>> from_falling_powers([0, 0, 0, 1])
    x**3 - 3*x**2 + 2*x
    """
    c, h, out = [_Q.of(v) for v in coefficients], _Q.of(Num(step)), []
    for j in range(len(c) - 1, -1, -1):
        out = _poly_add(_poly_mul(out, [-h * j, _Q(1)]), _trim([c[j]]))
    return Polynomial(out)


def difference_weights(points, n=1, at=0):
    """The weights that turn values of a function at some points into its derivative.

    Parameters
    ----------
    points : list of number
        Where you know the function. All must be different.
    n : int, optional
        Which derivative: 2 for the second one.
    at : number, optional
        Where you want it.

    Returns
    -------
    list of Num
        One weight w for each point p. The derivative is close to the sum of all w*f(p).

    Raises
    ------
    ValueError
        If two points are the same, there are not more than n of them, or n isn't a whole number of 0 or
        more.

    See Also
    --------
    derivative : The exact derivative of a function you have.
    interpolate : The polynomial behind it.
    difference : Differences with equal steps.

    Notes
    -----
    They come from the polynomial through the points, so they are exact for every polynomial of a degree
    below the number of points.

    For points that are h times as far apart, divide the weights by ``h**n``.

    Examples
    --------
    >>> difference_weights([-1, 0, 1], 2)
    [Num('1'), Num('-2'), Num('1')]
    >>> difference_weights([0, 1, 2])
    [Num('-1.5'), Num('2'), Num('-0.5')]
    >>> h = Num("0.001")
    >>> sum(w * sin(1 + k*h) for k, w in zip([-1, 0, 1], difference_weights([-1, 0, 1]))) / h
    Num('0.54030221581775990856342540561421006526884962642')
    """
    n, at = _whole_number(n, "difference_weights"), _Q.of(Num(at))
    points = [_Q.of(Num(p)) - at for p in points]
    if n < 0:
        raise ValueError("n must be a whole number, 0 or more")
    if len(set(points)) < len(points):
        raise ValueError("the points must all be different")
    if len(points) <= n:
        raise ValueError(f"derivative {n} needs at least {n + 1} points")
    whole = [_Q(1)]
    for p in points:
        whole = _poly_mul(whole, [-p, _Q(1)])
    out = []
    for p in points:                            # the polynomial that is 1 at p and 0 at the others
        value, rest = _Q(0), []
        for c in reversed(whole):
            value = value * p + c
            rest.append(value)
        rest = rest[-2::-1]
        size = _Q(0)
        for c in reversed(rest):
            size = size * p + c
        out.append((rest[n] / size * _product(range(2, n + 1))).num())
    return out
