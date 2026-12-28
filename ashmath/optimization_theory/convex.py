"""Convex functions: finding out if one is, and the Legendre transform."""

from itertools import combinations

from ..calculus.derivatives import derivative
from ..calculus.float_code import _outputs, _slopes_of
from ..calculus.roots import find_root
from ..calculus.series import _infinite, inf
from ..core.compiled import _compiled
from ..core.expressions import _arity, _evaluate, _is_c, _simplify
from ..core.interval import Interval
from ..core.num import Num
from ..core.precision import _round_to
from ..core.state import _proving
from ..core.vector import _is_function

__all__ = ["is_convex", "convex_conjugate", "ConvexConjugate"]


# ---------------------------------------------------------------------------
# A function is convex if the matrix of its second derivatives never has a negative eigenvalue. That holds if all its principal
# minors are 0 or more. They are worked out for whole boxes with intervals, and boxes that don't decide it are cut in two.
# ---------------------------------------------------------------------------

def _minors(H):
    """[determinants of all square parts around the diagonal], as formulas."""
    def det(rows, columns):
        if len(rows) == 1:
            return H[rows[0]][columns[0]]
        total = None
        for k, c in enumerate(columns):
            part = H[rows[0]][c] * det(rows[1:], columns[:k] + columns[k + 1:])
            total = part if total is None else total - part if k % 2 else total + part
        return total
    n = len(H)
    return [_simplify(det(list(chosen), list(chosen))) for k in range(1, n + 1) for chosen in combinations(range(n), k)]


def is_convex(f, *ranges, boxes=4000):
    """Does a function curve up everywhere, or is at least never curved down? With proof.

    Parameters
    ----------
    f : function
        A function of up to 5 variables, as one formula with second derivatives.
    *ranges : (number, number)
        Where: the ends for each variable. You can leave them out if the second derivatives are constant.
    boxes : int, optional
        How many pieces to look at before it gives up.

    Returns
    -------
    bool
        True or False, which is certain.

    Raises
    ------
    ArithmeticError
        If it can't decide. That happens if the curvature is 0 somewhere and rounding hides on which side it is.
    ValueError
        If f isn't a formula, or the ranges don't fit.

    See Also
    --------
    quadratic_program, minimize : A low point of a convex function is the lowest of all.
    convex_conjugate : The Legendre transform.
    proven_minimum : Uses intervals in the same way.

    Notes
    -----
    To see if f is concave, give it -f.

    Examples
    --------
    >>> is_convex(lambda x, y: x**2 + x*y + y**2)
    True
    >>> is_convex(lambda x: x**4 - x**2, (-1, 1)), is_convex(lambda x: x**4 - x**2, ("0.5", 3))
    (False, True)
    >>> is_convex(lambda x, y: ln(exp(x) + exp(y)), (-3, 3), (-3, 3))
    True
    """
    n = _arity(f) or len(ranges)
    trees = _outputs(f, n)
    if trees is None or len(trees) != 1:
        raise ValueError("f must be one formula that gives a number, without if statements")
    if n > 5:
        raise ValueError("this works for at most 5 variables")
    minors = _minors(_slopes_of(_slopes_of(trees, n)[0], n))
    minors = list({t.key: t for t in minors}.values())
    if not ranges:
        if not all(_is_c(t) for t in minors):
            raise ValueError("the curvature isn't the same everywhere, so is_convex needs a pair like (-1, 1) for each variable")
        return all(t.args[0] >= 0 for t in minors)
    if len(ranges) != n:
        raise ValueError(f"f has {n} variables, so is_convex needs {n} pair{'s' * (n > 1)} like (-1, 1)")
    start = [tuple(Num(v) for v in r) for r in ranges]
    if any(not a < b for a, b in start):
        raise ValueError("each range needs a lower and a higher number")
    queue, count = [(start, minors)], 0

    def values(ts, x):
        memo, out = {}, []
        for t in ts:
            try:
                out.append(Interval(_evaluate(t, x, memo)))
            except (ArithmeticError, ValueError):       # such as 1/x where the box touches 0
                out.append(None)
        return out
    old = Num.precision
    _proving[0] += 1
    try:
        Num.precision = 25
        while queue:
            box, ts = queue.pop(0)
            count += 1
            if count > boxes:
                raise ArithmeticError("it can't decide. The curvature may be 0 somewhere, or the function may have an edge there")
            found = values(ts, [Interval(a, b) for a, b in box])
            ts = [t for t, v in zip(ts, found) if v is None or v.lower < 0]
            if not ts:
                continue
            middle = [Interval((a + b) / 2) for a, b in box]
            if any(v is not None and v.upper < 0 for v in values(ts, middle)):
                return False
            k = max(range(n), key=lambda i: (box[i][1] - box[i][0]) / (start[i][1] - start[i][0]))
            a, b = box[k]
            for half in ((a, (a + b) / 2), ((a + b) / 2, b)):
                queue.append((box[:k] + [half] + box[k + 1:], ts))
        return True
    finally:
        _proving[0] -= 1
        Num.precision = old


class ConvexConjugate:
    """The Legendre transform of a function, as convex_conjugate gives it. Call it with a slope p.

    Parameters
    ----------
    f : function
        A convex function of one variable.
    lower, upper : number
        Where f is used.

    See Also
    --------
    convex_conjugate : Makes it, and says more.

    Examples
    --------
    >>> g = ConvexConjugate(exp, -inf, inf)
    >>> g(1), g.argmax(1)
    (Num('-1'), Num('0'))
    """

    def __init__(self, f, lower, upper):
        self.f, self.lower, self.upper = f, lower, upper
        self._f, self._slope = _compiled(f, 1), _compiled(derivative(f), 1)

    def _rises(self, x, p):
        """Is the slope of f at x above p?"""
        try:
            return Num(self._slope(x)).real > p
        except (ArithmeticError, ValueError):          # a corner: look at both sides
            h = max(abs(x), Num(1)) * Num(10) ** -(Num.precision // 2)
            return Num(self._f(x + h)).real - Num(self._f(x)).real > p * h

    def argmax(self, p):
        """The x for which p*x - f(x) is highest. It is also the slope of the transform at p."""
        x = self._place(Num(p))
        if x is None:
            raise ArithmeticError(f"p*x - f(x) grows without end, or towards its limit, for p = {Num(p)}")
        return x

    def _place(self, p):
        digits = Num.precision
        a, b = [None if _infinite(v) else Num(v) for v in (self.lower, self.upper)]
        try:
            Num.precision = digits + 15
            x = (a + b) / 2 if a is not None and b is not None else a + 1 if a is not None else b - 1 if b is not None else Num(0)
            up = self._rises(x, p)                     # then the place is to the left of x
            end, k = a if up else b, 0
            while True:                                # go there until the slope is on the other side of p
                k += 1
                y = x + (-1 if up else 1) * Num(2) ** k if end is None else end + (x - end) / 2 ** k
                if self._rises(y, p) != up:
                    break
                if end is None and k > 130:
                    return None
                if end is not None and abs(y - end) <= Num(10) ** -(digits + 2) * max(abs(end), Num(1)):
                    return _round_to(end, abs(end), digits)
            low, high = min(x, y), max(x, y)
            for _ in range(60):
                x = (low + high) / 2
                low, high = (low, x) if self._rises(x, p) else (x, high)
            try:                                       # smooth there: all the digits from the slope
                y = find_root(lambda t: self._slope(t) - p, (low + high) / 2)
                if low - (high - low) <= y <= high + (high - low):
                    return _round_to(y, max(abs(y), Num(1)), digits)
            except (ArithmeticError, ValueError, TypeError):
                pass
            while high - low > Num(10) ** -(digits + 5) * max(abs(low), Num(1)):
                x = (low + high) / 2
                if x in (low, high):
                    break
                low, high = (low, x) if self._rises(x, p) else (x, high)
            x = (low + high) / 2
            return _round_to(x, max(abs(x), Num(1)), digits)
        finally:
            Num.precision = digits

    def __call__(self, p):
        p = Num(p)
        x = self._place(p)
        if x is not None:
            old = Num.precision
            try:
                Num.precision = old + 10
                return _round_to(p * x - Num(self._f(x)).real, max(abs(p * x), Num(1)), old)
            finally:
                Num.precision = old
        # The highest value is at infinity: is it finite there?
        way = 1 if _infinite(self.upper) and (not _infinite(self.lower) or not self._rises(Num(10) ** 6, p)) else -1
        a, b = [p * way * v - Num(self._f(way * v)).real for v in (Num(10) ** 6, Num(10) ** 12)]
        if b - a > Num("1e-3") * max(abs(a), Num(1)):
            return inf
        from ..calculus.limits import limit
        return limit(lambda x: p * x - self.f(x), way * inf)

    def __repr__(self):
        return "<Legendre transform of a convex function>"


def convex_conjugate(f, lower=-inf, upper=inf):
    """The Legendre transform of a convex function: g(p) is the highest value of p*x - f(x).

    Parameters
    ----------
    f : function
        A convex function of one variable.
    lower, upper : number, optional
        Where f is used. Everywhere if you leave them out.

    Returns
    -------
    ConvexConjugate
        A function of p. It gives inf where p*x - f(x) grows without end. Its .argmax(p) is the x that belongs to p.

    Raises
    ------
    TypeError
        If f isn't a function.

    See Also
    --------
    is_convex : Finds out if f is convex.
    Hamiltonian : Physics uses this to go from speeds to momenta.

    Notes
    -----
    It is also called the Fenchel conjugate. The conjugate of the conjugate is f again. For all x and p, ``f(x) + g(p) >= p*x``.

    Examples
    --------
    >>> g = convex_conjugate(lambda x: x**2/2)
    >>> g(3), g.argmax(3)
    (Num('4.5'), Num('3'))
    >>> h = convex_conjugate(abs)
    >>> h("0.5"), h(2)
    (Num('0'), inf)
    """
    if not _is_function(f):
        raise TypeError("f must be a function")
    return ConvexConjugate(f, lower, upper)
