"""Derivatives of functions that have no simple derivative rule."""

from functools import wraps
from inspect import signature

from .arithmetic import _top
from .state import _naming, _proving, _tracing, _Uncertain
from .num import Num
from .interval import Interval
from .complex_interval import ComplexInterval
from .taylor import _Taylor
from .dual import _Dual, _dual, _plus, _times
from .expressions import Expr, _as_expr, _call, _of, _PARAMETER_SLOPES, _SPECIAL_SLOPES

__all__ = []


# ---------------------------------------------------------------------------
# Slopes of special functions
#
# derivative() and find_root() hand f a number that carries its slope along
# (see dual.py). sin and exp know their own derivative rule. Functions like
# zeta don't, and their code only works on plain numbers, so here the slope
# comes from f's values on both sides of x:
#     f'(x) = (f(x + h/2) - f(x - h/2)) / h
# h is so small that the error is far below the last digit. The digits the
# subtraction loses are known in advance, so f is worked out with that many
# more. Higher derivatives use more points in the same way.
# ---------------------------------------------------------------------------

def _leaves(x):
    """The numbers in x, which may hold lists like the a and b of hyper."""
    if isinstance(x, (list, tuple)):
        return [leaf for part in x for leaf in _leaves(part)]
    return [x]


def _refill(x, leaves):
    """x with its numbers replaced by the next ones from the iterator leaves."""
    if isinstance(x, (list, tuple)):
        return type(x)([_refill(part, leaves) for part in x])
    return next(leaves)


def _has_slope(args, kwargs):
    """Does any argument carry a slope?"""
    for x in args:
        if isinstance(x, _Dual) or isinstance(x, (list, tuple)) and _has_slope(x, ()):
            return True
    return bool(kwargs) and _has_slope(tuple(kwargs.values()), ())


def _has_box(args, kwargs):
    """Is any argument an interval, or what a proof uses in place of a number?"""
    for x in args:
        if isinstance(x, (Interval, ComplexInterval, _Taylor)) or (
                isinstance(x, (list, tuple)) and _has_box(x, ())):
            return True
    return bool(kwargs) and _has_box(tuple(kwargs.values()), ())


def _carry_slopes(f, args, kwargs):
    """f(*args, **kwargs) and its slope, where some arguments carry slopes."""
    shape = [list(args), list(kwargs.values())]

    def call(leaves):
        new_args, new_values = _refill(shape, iter(leaves))
        return f(*new_args, **dict(zip(kwargs, new_values)))

    known = {}                       # the values and derivatives found so far

    def at(leaves, orders):
        """The derivative of f, orders[i] times by number i."""
        tag = max((x.tag for x in leaves if isinstance(x, _Dual)), default=None)
        if tag is None:
            if orders not in known:
                known[orders] = _by_differences(call, leaves, orders)
            return known[orders]
        moving = [i for i, x in enumerate(leaves) if isinstance(x, _Dual) and x.tag == tag]
        inside = [x.val if i in moving else x for i, x in enumerate(leaves)]
        slope = 0
        for i in moving:             # the chain rule
            more = orders[:i] + (orders[i] + 1,) + orders[i + 1:]
            slope = _plus(slope, _times(at(inside, more), leaves[i].eps))
        return _dual(tag, at(inside, orders), slope)

    leaves = _leaves(shape)
    return at(leaves, (0,) * len(leaves))


def _size(x):
    """x is about 10**this."""
    x = abs(Num(x))
    return _top(x._re) if x else 0


def _closeness(x):
    """How many digits x agrees with a whole number or the real line to.
    That's where poles and cuts are, and h has to be smaller than the gap."""
    gaps = (abs(x - round(x.real)), abs(x.imag))
    return max([0] + [-_size(gap) for gap in gaps if gap])


def _points(order):
    """[(weight, position in units of h), ...] for the order-th derivative."""
    points, weight = [], 1
    for j in range(order + 1):
        points.append((weight, Num(order - 2 * j) / 2))
        weight = -weight * (order - j) // (j + 1)
    return points


def _by_differences(call, leaves, orders):
    """The derivative of call(leaves), orders[i] times by number i."""
    if not any(orders):
        return call(leaves)
    old = Num.precision
    try:
        leaves = [Num(x) if n else x for x, n in zip(leaves, orders)]
        shifts = [n and old // 2 + 15 + _closeness(x) for x, n in zip(leaves, orders)]
        lost = sum(n * shift for n, shift in zip(orders, shifts))
        large = max([0] + [_size(x) for x, n in zip(leaves, orders) if n])
        extra = 0
        while True:
            Num.precision = old + 15 + lost + large + extra
            terms = [(1, leaves)]
            for i, (n, shift) in enumerate(zip(orders, shifts)):
                if n:
                    h = Num(10) ** -shift
                    terms = [(w * weight, xs[:i] + [xs[i] + place * h] + xs[i + 1:])
                             for w, xs in terms for weight, place in _points(n)]
            parts = [w * call(xs) for w, xs in terms]
            total = sum(parts, Num(0))
            biggest = max(abs(part) for part in parts)
            if not biggest:
                return Num(0)
            # A slope far smaller than f itself, like zeta's at 100, loses more
            # digits than planned. Then do it again with that many added.
            if total:
                unplanned = _size(biggest) - _size(total) - lost
                if unplanned <= extra + 5:
                    break
            if extra > 10 * old + 200:
                return Num(0)        # nothing left but rounding noise
            extra = 2 * extra + old
        slope = total * Num(10) ** lost
    finally:
        Num.precision = old
    return slope + 0


def _in_formula(f, args, kwargs):
    """f(*args, **kwargs) while a formula is being written out, or None."""
    if len(args) == 1 and not kwargs and f.__name__ in _SPECIAL_SLOPES:
        x = _as_expr(args[0])
        return None if x is None else _call(f.__name__, x)
    if f.__name__ in _PARAMETER_SLOPES and any(isinstance(x, Expr) for x in list(args) + list(kwargs.values())):
        given = signature(f).bind(*args, **kwargs)
        given.apply_defaults()
        parts = [_as_expr(x) for x in given.args]
        return None if any(p is None for p in parts) else _of(f.__name__, *parts)
    if any(isinstance(x, Expr) for x in _leaves([list(args), list(kwargs.values())])):
        return None
    saved, _tracing[0] = _tracing[0], 0          # only numbers: work it out
    try:
        return f(*args, **kwargs)
    finally:
        _tracing[0] = saved


def _slopes_too(f):
    """Let f, which works on plain numbers, take numbers that carry slopes."""
    @wraps(f)
    def inner(*args, **kwargs):
        if _proving[0] or _has_box(args, kwargs):
            from ..special.proven import _proven
            return _proven(f, args, kwargs)
        if _has_slope(args, kwargs):
            return _carry_slopes(f, args, kwargs)
        if any(isinstance(x, _Uncertain) for x in args) or kwargs and any(isinstance(x, _Uncertain) for x in kwargs.values()):
            from ..error_propagation.propagating import _of_function
            return _of_function(inner, args, kwargs)
        if _naming[0] and _tracing[0]:
            written = _in_formula(f, args, kwargs)
            if written is not None:
                return written
        return f(*args, **kwargs)
    return inner
