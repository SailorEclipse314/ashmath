"""Which methods give a series a value."""

from ..calculus.series import nsum
from ..core.num import Num
from ..core.precision import _round_to
from .assigned_sums import _digits, _finished, _least_order, _outgrows_powers, _regular_value, _Terms, borel_sum, euler_sum

__all__ = ["summability", "Summability"]


class Summability:
    """What `summability` finds out about a series.

    See Also
    --------
    summability : How to get one.

    Notes
    -----
    ``.value`` is the sum, or None if no method worked, and ``.converges`` says if it is an ordinary one. ``.order`` is the smallest whole k for which the
    averages (C, k) work, or None. ``.methods`` has the value of each method that worked, and ``.problems`` says why the others didn't.

    Examples
    --------
    >>> s = summability(lambda n: (-1)**n*(n + 1))
    >>> s
    <diverges, but has the sum 0.25 by (C, 2), Abel, Euler, Borel>
    >>> s.order, s.value
    (2, Num('0.25'))
    """

    def __init__(self, converges, order, methods, problems):
        self.converges, self.order, self.methods, self.problems = converges, order, methods, problems
        self.value = next(iter(methods.values()), None)

    def __repr__(self):
        if self.value is None:
            return "<diverges, and no method here gives it a sum>"
        short = _round_to(self.value, abs(self.value), 10)
        return f"<converges to {short}>" if self.converges else f"<diverges, but has the sum {short} by {', '.join(self.methods)}>"


def summability(f, start=0, precision=15):
    """Try all methods on a series, from the ordinary sum to Borel's.

    Parameters
    ----------
    f : function
        Gives the n-th term.
    start : int, optional
        The first n.
    precision : int, optional
        How many significant digits you want, up to 40.

    Returns
    -------
    Summability
        Which methods worked, and the value.

    Raises
    ------
    ArithmeticError
        If two methods give different values, which means that the numbers can't be trusted.
    ValueError
        If an argument can't be used.

    See Also
    --------
    cesaro_sum, abel_sum, euler_sum, borel_sum : One method alone.
    ramanujan_sum : Isn't tried, because it can differ from the ordinary sum.

    Notes
    -----
    Cesaro's method is weaker than Abel's. Each of these methods gives a series that converges its ordinary sum.

    Examples
    --------
    >>> summability(lambda n: 1/(n + 1)**2)
    <converges to 1.644934067>
    >>> summability(lambda n: (-3)**n)
    <diverges, but has the sum 0.25 by Borel>
    >>> summability(lambda n: (-1)**n*factorial(n))
    <diverges, but has the sum 0.5963473623 by Borel>
    >>> summability(lambda n: n)
    <diverges, and no method here gives it a sum>
    """
    digits, terms = _digits(precision), _Terms(f, start)
    methods, problems = {}, {}
    try:
        return Summability(True, 0, {"ordinary": _finished(Num(nsum(f, start)), digits)}, {})
    except ArithmeticError as error:
        problems["ordinary"] = str(error)
    order = None
    if not _outgrows_powers(terms):
        try:
            value = _finished(_regular_value(terms, digits), digits)
            order = _least_order(terms)
            methods[f"(C, {order})"] = methods["Abel"] = value
        except ArithmeticError as error:
            problems["Cesaro"] = problems["Abel"] = str(error)
    else:
        problems["Cesaro"] = problems["Abel"] = "the terms grow too fast"
    for name, method in (("Euler", euler_sum), ("Borel", borel_sum)):
        try:
            methods[name] = method(f, start, precision=precision)
        except (ArithmeticError, ValueError) as error:
            problems[name] = str(error)
    if order == 0:                                        # nsum gave up, but the terms go to 0
        methods = {name: v for name, v in methods.items() if name != "(C, 0)"}
        order = None
    values = list(methods.values())
    if any(abs(v - values[0]) > Num(10) ** -(digits - 4) * max(1, abs(v)) for v in values):
        raise ArithmeticError(f"the methods give different values: {', '.join(f'{name} {v}' for name, v in methods.items())}")
    return Summability(False, order, methods, problems)
