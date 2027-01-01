"""Hyperoperations, tetration, its inverses, fast-growing functions and Graham's number."""

import re

from ..core.num import Num
from ..core.functions import ceil, exp, floor, ln, log
from ..core.precision import _special, _whole_number
from . import growth, sizes
from .large_number import (
    LargeNumber, _key_of, _large, ackermann_number, array, arrows, graham, growing, result)

__all__ = ["hyperoperation", "tetration", "super_log", "iterated_log", "super_sqrt", "superfactorial",
           "hyperfactorial", "ackermann", "graham_number", "fast_growing", "beaf"]


def _short(x):
    """An int or Num if the number fits in one."""
    value = x.value
    return x if value is None else value


def hyperoperation(n, a, b):
    """The nth hyperoperation of a and b, where exponentiation is the first.

    Parameters
    ----------
    n : int or LargeNumber
        Which one, from 1. It is the number of arrows in Knuth's notation: 1 is a^b, 2 is tetration
        a^^b, 3 is pentation a^^^b and so on.
    a : number or LargeNumber
        The base, a real number above 0.
    b : number or LargeNumber
        How often it is used, a real number of 0 or more.

    Returns
    -------
    int, Num or LargeNumber
        An int or Num if the result has at most 100,000 digits, and otherwise a LargeNumber.

    Raises
    ------
    ValueError
        If n isn't a whole number of 1 or more, a isn't above 0, or b is below 0. Also if a is below 2 and
        grows too slowly to work it out.

    See Also
    --------
    tetration : The second one.
    LargeNumber : Reads them as text, like "3^^^4".
    beaf : Arrays go on from here.

    Notes
    -----
    Many books count from addition, so that exponentiation is number 3. Take 2 off their number.

    For whole b, each one repeats the one before it: a^^4 is a^(a^(a^a)), and a^^^4 is a^^(a^^(a^^a)).
    So for n of 2 or more ``H_n(a, b) = H_(n-1)(a, H_n(a, b - 1))``. There is no single accepted
    way to go on to real b. This is the common linear approximation: the rule holds for every b > 1, and
    for b from 0 to 1 the value is ``a**b``.

    Examples
    --------
    >>> hyperoperation(1, 2, 10), hyperoperation(2, 2, 4), hyperoperation(3, 2, 3)
    (1024, 65536, 65536)
    >>> hyperoperation(2, 2, 2.5), hyperoperation(3, 2.5, 1.5)
    (6.3429067943581917590309776508337821400143676071137, 4.761678802439470320104035768084365189328327286361)
    >>> hyperoperation(3, 3, 3)
    LargeNumber('3^^^3')
    >>> hyperoperation(3, 3, 3) > hyperoperation(2, 10, 1000)
    True
    """
    return _short(arrows(a, b, n))


def tetration(a, b):
    """Tetration a^^b: a tower of b powers of a.

    Parameters
    ----------
    a : number or LargeNumber
        The base, a real number above 0.
    b : number or LargeNumber
        The height of the tower, a real number of 0 or more.

    Returns
    -------
    int, Num or LargeNumber
        An int or Num if the result has at most 100,000 digits, and otherwise a LargeNumber.

    Raises
    ------
    ValueError
        If a isn't above 0, or b is below 0.

    See Also
    --------
    super_log : Gives b back.
    super_sqrt : Gives a back, if b is 2.
    hyperoperation : The others.

    Notes
    -----
    For a height that isn't whole it uses the linear approximation, as hyperoperation does.

    Examples
    --------
    >>> tetration(3, 3), 3**3**3
    (7625597484987, 7625597484987)
    >>> tetration(2, 1.5)
    2.6651441426902251886502972498731398482742113137147
    >>> tetration(10, 5)
    LargeNumber('10^^5')
    >>> tetration(1.2, 1000)
    1.2577345413765264210509828226288902648716015994774
    """
    return _short(arrows(a, b, 2))


def _tower_base(base, what):
    base = Num(base)
    if not base.is_real() or base <= exp(1 / Num.e()):
        raise ValueError(f"{what} needs a base above e**(1/e), which is about 1.4447")
    return base


@_special
def _super_log(x, base):
    """For a Num."""
    steps = 0
    while x <= 0:
        x, steps = base ** x, steps - 1
    while x > 1:
        x, steps = ln(x) / ln(base), steps + 1
        if steps > growth.STEPS:
            raise ValueError(growth.SLOW)
    return steps - 1 + x


def _size_of_super_log(x, base, to):
    """A bound for super_log of a size above 10."""
    pair = sizes.pair_of(x)
    if pair is None:
        return x if to > 0 else sizes.moved(x, -1)
    if base == 10:
        return sizes.size(sizes.down(2, pair, to))
    height = sizes.down(2, pair, to)
    if height[0] or height[1] >= sizes.MANY * 1000:
        return sizes.size(sizes.add_small(height, to * growth.STEPS, to))
    # Take logs in base 10 down to 10^^8 or less, where the base still makes no difference to the rest.
    start = height[1]
    cut = max(0, int(start) - 7)
    y, steps = sizes.up(2, sizes.plain(start - cut), to), 0
    while y[0]:
        y = growth._times(sizes.down(1, y, to), (0, 1 / log(base)), to)
        steps += 1
    return sizes.small(sizes.nudged(cut + steps + _super_log(y[1], base), to))


def super_log(x, base=10):
    """The super logarithm: the height b with base^^b = x.

    Parameters
    ----------
    x : number or LargeNumber
        A real number.
    base : number, optional
        The base of the tower, more than e**(1/e), which is about 1.4447.

    Returns
    -------
    Num or LargeNumber
        The height. It is a LargeNumber if it is too large for a Num, and then often only its bounds are
        known.

    Raises
    ------
    ValueError
        If the base is too low. Those towers never get above e.

    See Also
    --------
    tetration : The inverse.
    iterated_log : Counts the logs in whole steps.

    Notes
    -----
    It is the inverse of the linear approximation in tetration, so between two whole heights it isn't the
    only choice. slog(x) is slog(log(x)) + 1 for every x, and x - 1 for x from 0 to 1.

    Examples
    --------
    >>> super_log(65536, 2)
    4
    >>> super_log(1000)
    1.4771212547196624372950279032551153092001288641907
    >>> super_log(LargeNumber("10^^50"))
    50
    >>> super_log(LargeNumber("3^^^3"))
    7625597484986.0410059314676789041667459695105388296
    """
    base = _tower_base(base, "super_log")
    if not isinstance(x, LargeNumber) or x.value is not None:
        x = Num(x.value if isinstance(x, LargeNumber) else x)
        if not x.is_real():
            raise ValueError("super_log needs a real number")
        return _super_log(x, base)
    if x.kind in ("arrows", "beaf") and len(x.args) == 3 and x.args[2].value == 2 and x.args[0].value == base:
        b = x.args[1]
        return b if b.value is None else Num(b.value)
    low = x._size(-1)
    high = x._size(1)
    with sizes._Digits():
        low = _size_of_super_log(low, base, -1)
        high = None if high is None else _size_of_super_log(high, base, 1)
    text = f"super_log({x})" if base == 10 else f"super_log({x}, {base})"
    return _short(result(text, low, high))


def iterated_log(x, base=10):
    """The iterated logarithm log*: how many logs it takes to get from x to 1 or less.

    Parameters
    ----------
    x : number or LargeNumber
        A real number.
    base : number, optional
        The base of the logarithms, more than e**(1/e), which is about 1.4447. Computer science
        mostly uses 2.

    Returns
    -------
    int or LargeNumber
        The number of logs, 0 if x is at most 1.

    Raises
    ------
    ValueError
        If the base is too low, or the bounds of a LargeNumber leave more than one answer.

    See Also
    --------
    super_log : The same without rounding up.

    Examples
    --------
    >>> iterated_log(65536, 2), iterated_log(65537, 2)
    (4, 5)
    >>> iterated_log(10**80)
    3
    >>> iterated_log(LargeNumber("3^^^3"))
    7625597484987
    """
    base = _tower_base(base, "iterated_log")
    if not isinstance(x, LargeNumber) or x.value is not None:
        x, steps = x.value if isinstance(x, LargeNumber) else Num(x), 0
        if base.is_integer():
            x, base = int(ceil(Num(x))), int(base)      # the answer only changes at whole numbers
        while x > 1:
            y = _precise_log(x, base)
            if isinstance(x, int):                      # rounded up, exactly
                y = int(floor(y))
                y += base ** y < x
                y -= base ** (y - 1) >= x
            x, steps = y, steps + 1
        return steps
    height = super_log(x, base)
    if not isinstance(height, LargeNumber):
        with sizes._Digits():
            low, high = (ceil(sizes.nudged(height, to)) for to in (-1, 1))
        if height.is_integer() and _key_of(_large(height)) == _key_of(x.args[1]):
            return int(height)
        if low == high:
            return int(low)
        raise ValueError(f"can't tell whether iterated_log({x}) is {low} or {high}")
    if height.kind != "result":
        return height
    return result(f"iterated_log({x})" if base == 10 else f"iterated_log({x}, {base})",
                  height._size(-1), None if height._size(1) is None else sizes.plus(height._size(1), 1, 1))


@_special
def _precise_log(x, base):
    return ln(Num(x)) / ln(base)


@_special
def _super_sqrt(x):
    from ..special.lambert_agm import lambertw
    return exp(lambertw(ln(x)))


def super_sqrt(x):
    """The super square root: the y with y^^2 = y**y = x.

    Parameters
    ----------
    x : number or LargeNumber
        A real number of e**(-1/e) or more, which is about 0.6922.

    Returns
    -------
    Num or LargeNumber
        y. For an x from e**(-1/e) to 1 there are two, and this is the larger one.

    Raises
    ------
    ValueError
        If x is too small, so that no real y exists.

    See Also
    --------
    tetration : ``tetration(y, 2)`` is y**y.
    lambertw : y is ``exp(lambertw(ln(x)))``.

    Examples
    --------
    >>> super_sqrt(27)
    3
    >>> super_sqrt(10**10)
    10
    >>> super_sqrt(LargeNumber("10^^4")) < LargeNumber("10^^4")
    True
    """
    if not isinstance(x, LargeNumber) or x.value is not None:
        x = Num(x.value if isinstance(x, LargeNumber) else x)
        if not x.is_real() or x < exp(-1 / Num.e()):
            raise ValueError("super_sqrt needs a real number of e**(-1/e) or more")
        return _super_sqrt(x)
    if x.kind in ("arrows", "beaf") and x._key[0] == "array" and x._key[1:][1:] in \
            ((x._key[1],), (("number", 2), ("number", 2))):
        return _short(x.args[0])
    with sizes._Digits():
        bounds = [_size_of_super_sqrt(x._size(to), to) for to in (-1, 1)]
    return _short(result(f"super_sqrt({x})", *bounds))


def _size_of_super_sqrt(x, to):
    if x is None:
        return None
    pair = sizes.pair_of(x)
    if pair is None:
        return x if to > 0 else sizes.moved(x, -1)
    logs = sizes.down(1, pair, to)
    if logs[0] == 0:                                  # y log(y) = log(x)
        from ..special.lambert_agm import lambertw
        y = lambertw(logs[1] * ln(Num(10))) / ln(Num(10))
        return sizes.size(sizes.up(1, sizes.plain(sizes.nudged(y, to)), to))
    if to > 0:
        return x
    return sizes.size(sizes.up(1, sizes._twice_or_square(logs, True, -1), -1))


def superfactorial(n):
    """The superfactorial of Sloane and Plouffe: 1! * 2! * 3! * ... * n!.

    Parameters
    ----------
    n : number
        Usually a whole number of 0 or more. Other real and complex numbers work too.

    Returns
    -------
    int or Num
        The product, exactly if n is a whole number. For other numbers it is barnes_g(n + 2).

    Raises
    ------
    ValueError
        If n is a negative whole number.

    See Also
    --------
    hyperfactorial : A product of powers.
    barnes_g : The function behind it.
    factorial : 1 * 2 * ... * n.

    Notes
    -----
    Pickover gave the same name to something else, the tower n!^^n!. That is
    ``tetration(factorial(n), factorial(n))``.

    Examples
    --------
    >>> [superfactorial(n) for n in range(7)]
    [1, 1, 2, 12, 288, 34560, 24883200]
    >>> superfactorial(0.5)
    0.94757390108382577688415298635345806437641026272431
    """
    from ..special.gamma_family import barnes_g
    return _whole_product(n, "superfactorial", barnes_g, 2, lambda k, factorial: factorial)


def hyperfactorial(n):
    """The hyperfactorial: 1**1 * 2**2 * 3**3 * ... * n**n.

    Parameters
    ----------
    n : number
        Usually a whole number of 0 or more. Other real and complex numbers work too.

    Returns
    -------
    int or Num
        The product, exactly if n is a whole number. For other numbers it is k_function(n + 1).

    Raises
    ------
    ValueError
        If n is a negative whole number.

    See Also
    --------
    superfactorial : A product of factorials.
    k_function : The function behind it.

    Examples
    --------
    >>> [hyperfactorial(n) for n in range(6)]
    [1, 1, 4, 108, 27648, 86400000]
    >>> hyperfactorial(0.5)
    0.88044923517342339327924358418965818466074053086767
    """
    from ..special.gamma_family import k_function
    return _whole_product(n, "hyperfactorial", k_function, 1, lambda k, factorial: k ** k)


def _whole_product(n, what, other, shift, factor):
    if isinstance(n, (float, str)):
        n = Num(n)
    if isinstance(n, Num) and not n.is_integer():
        return other(n + shift)
    n = _whole_number(n, what)
    if n < 0:
        raise ValueError(f"{what} needs n >= 0")
    if n > 1000:                                 # more digits than are any use
        return other(n + shift)
    product = factorial = 1
    for k in range(2, n + 1):
        factorial *= k
        product *= factor(k, factorial)
    return product


def ackermann(m, n):
    """The Ackermann function A(m, n), the version of Ackermann and Peter.

    Parameters
    ----------
    m : int or LargeNumber
        A whole number of 0 or more. This is what makes it grow.
    n : int or LargeNumber
        A whole number of 0 or more.

    Returns
    -------
    int or LargeNumber
        The value, as an int if it has at most 100,000 digits.

    Raises
    ------
    ValueError
        If m or n isn't a whole number of 0 or more.

    See Also
    --------
    hyperoperation : A(m, n) is ``hyperoperation(m - 2, 2, n + 3) - 3`` for m of 3 or more.
    fast_growing : Has about the same growth, and goes on.

    Notes
    -----
    A(0, n) is n + 1, A(m, 0) is A(m - 1, 1), and A(m, n) is A(m - 1, A(m, n - 1)).

    Examples
    --------
    >>> [ackermann(m, 3) for m in range(4)]
    [4, 5, 9, 61]
    >>> ackermann(4, 1) == 2**16 - 3
    True
    >>> ackermann(5, 2)
    LargeNumber('A(5, 2)')
    """
    return _short(ackermann_number(m, n))


def graham_number(n=64):
    """Graham's number, or a step on the way to it.

    Parameters
    ----------
    n : int, optional
        Which step. The 64th is Graham's number.

    Returns
    -------
    int or LargeNumber
        g_n, where g_0 is 4 and g_n is 3 with g_(n-1) arrows and 3.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    beaf : Graham's number is between {3, 65, 1, 2} and {3, 66, 1, 2}.
    convert_notation : Finds such bounds.

    Examples
    --------
    >>> graham_number()
    LargeNumber('G')
    >>> graham_number(1) == LargeNumber("3^^^^3")
    True
    >>> graham_number(64) < fast_growing("w+1", 64)
    True
    """
    n = _whole_number(n, "graham_number")
    if n < 0:
        raise ValueError("graham_number needs n >= 0")
    return _short(graham(n))


def fast_growing(level, n):
    """The fast-growing hierarchy: f_level(n).

    Parameters
    ----------
    level : int, Ordinal or str
        A whole number, or an ordinal such as ``omega + 1``, "w^2+3" or "e_0".
    n : int or LargeNumber
        A whole number of 0 or more.

    Returns
    -------
    int or LargeNumber
        The value, as an int if it has at most 100,000 digits.

    Raises
    ------
    ValueError
        If the level isn't an ordinal, or n isn't a whole number of 0 or more.

    See Also
    --------
    Ordinal, omega : The levels.
    hardy, slow_growing : Two other hierarchies.
    ackermann : Grows about like f_w.

    Notes
    -----
    f_0(n) is n + 1, and f_(a+1)(n) does f_a n times, starting from n. For a limit a, f_a(n) is f_b(n),
    where b is step n on the way to a. These are the steps of the Wainer hierarchy: n for w, w*n for w^2,
    w^n for w^w. Ordinal.step gives them, also for epsilon_0 and beyond.

    From w^w on, two numbers are compared by what one level does with the other number: ``f_b(n) >= f_a(n)`` if the steps with n
    lead from b down to a. That decides almost all of them. Where it doesn't, you get a ValueError.

    Examples
    --------
    >>> [fast_growing(k, 3) for k in range(3)]
    [4, 6, 24]
    >>> fast_growing(omega, 2) == fast_growing(2, 2) == 8
    True
    >>> fast_growing(omega**2 + 1, 5)
    LargeNumber('f_{w^2 + 1}(5)')
    >>> fast_growing("w", 100) > ackermann(90, 90)
    True
    >>> fast_growing("e_0", 7) < fast_growing("veblen(w, 0)", 5) < fast_growing("veblen(1, 0, 0, 0)", 5)
    True
    """
    return _short(growing(level, n))


def beaf(*entries):
    """An array {a, b, c, d, ...} in the notation of Jonathan Bowers (BEAF).

    Parameters
    ----------
    entries : int or LargeNumber
        Whole numbers of 1 or more, as many as you like. With at most three, the first two can be any real
        numbers above 0. Text such as "(1)" between two of them starts a new row, "(2)" a new plane, and "(w)" comes after
        all dimensions.

    Returns
    -------
    int, Num or LargeNumber
        An int or Num if the result has at most 100,000 digits, and otherwise a LargeNumber.

    Raises
    ------
    ValueError
        If there are no entries, or one isn't allowed there.

    See Also
    --------
    LargeNumber : Has the rules, and reads "{3, 4, 2}".
    hyperoperation : {a, b, c} is ``hyperoperation(c, a, b)``.

    Notes
    -----
    Linear arrays have a definition that everyone agrees on, and so do those with dimensions. For tetrational arrays, which have "(w)"
    or more, there is none, and ashmath uses the rules in `LargeNumber`. The separators stay below epsilon_0. Bowers went on
    further, but not in a way that is clear enough to work with.

    Examples
    --------
    >>> beaf(2, 10), beaf(2, 4, 2)
    (1024, 65536)
    >>> beaf(3, 2, 1, 2) == beaf(3, 3, 3)
    True
    >>> beaf(3, 3, 3, 3)
    LargeNumber('{3, 3, 3, 3}')
    >>> beaf(10, 10, "(1)", 2) < beaf(10, 10, "(2)", 2) < beaf(10, 10, "(w)", 2)
    True
    """
    if any(isinstance(x, str) for x in entries):
        from .reading import Separator, entries_with_separators
        entries = [Separator(x.strip()[1:-1]) if isinstance(x, str) and re.fullmatch(r"\s*\(.*\)\s*", x) else _large(x) for x in entries]
        if None in [x for x in entries if not isinstance(x, LargeNumber)]:
            raise TypeError("the entries of an array must be numbers, or separators such as '(1)'")
        return _short(entries_with_separators(entries))
    return _short(array(entries))
