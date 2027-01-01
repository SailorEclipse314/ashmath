"""Where a formula is smooth: bounds for its parts, places where it can have a corner or blow up, and test functions."""

from ..calculus.roots import polyroots
from ..calculus.fractions import _coefficients, _NoFormula
from ..core import float_functions as floats
from ..core.expressions import (
    _call, _CantWrite, _diff, _evaluate, _Formula, _is_c, _K, _put, _simplify, _trace, _unknown_names, Expr)
from ..core.num import Num
from ..core.precision import _whole_number

__all__ = ["TestFunction", "bump"]


# ---------------------------------------------------------------------------
# A box is a list of (low, high), one for each variable, where None is an end at infinity.
# ---------------------------------------------------------------------------

class _Unsure(Exception):
    """No bound is known."""


_INF = floats.inf


def _number(v):
    """An end of a box or a place as a real Num, or None for infinity."""
    from ..calculus.series import _infinite
    if v is None or _infinite(v):
        return None
    v = Num(v)
    if not v.is_real():
        raise ValueError("places must be real numbers")
    return v


def _float(v):
    try:
        return float(v)
    except OverflowError:
        return _INF if v > 0 else -_INF


def _variables(t, found=None):
    """The numbers of the variables in a formula."""
    found = set() if found is None else found
    if t.op == "x":
        found.add(t.args[0])
    for a in t.args:
        if isinstance(a, Expr):
            _variables(a, found)
    return found


def _bounds(t, box):
    """(low, high) as floats, between which the values of t in the box are. They can be too wide."""
    op, args = t.op, t.args
    if op == "x":
        low, high = box[args[0]]
        return -_INF if low is None else _float(low), _INF if high is None else _float(high)
    if op == "c":
        if not args[0].is_real():
            raise _Unsure
        v = _float(args[0])
        return v, v
    if op in ("pi", "e"):
        v = floats.pi if op == "pi" else floats.e
        return v, v
    if op == "neg":
        a, b = _bounds(args[0], box)
        return -b, -a
    if op in ("+", "-", "*", "/"):
        (a, b), (c, d) = _bounds(args[0], box), _bounds(args[1], box)
        if op == "-":
            c, d = -d, -c
        if op in "+-":
            out = a + c, b + d
        else:
            if op == "/":
                if c <= 0 <= d:
                    raise _Unsure
                c, d = 1 / d, 1 / c
            ends = [0 if not u or not v else u * v for u in (a, b) for v in (c, d)]
            out = min(ends), max(ends)
        if any(v != v for v in out):
            raise _Unsure
        return out
    if op == "**":
        a, b = _bounds(args[0], box)
        if _is_c(args[1]) and args[1].args[0].is_real():
            n = _float(args[1].args[0])
            if n == int(n) and n > 0 and int(n) % 2 == 0:
                a, b = (0 if a <= 0 <= b else min(abs(a), abs(b))), max(abs(a), abs(b))
            elif a < 0 and n != int(n) or a <= 0 <= b and n < 0:
                raise _Unsure
            try:
                ends = [v**n if v or n > 0 else _INF for v in (a, b)]
            except OverflowError:
                raise _Unsure from None
            return min(ends), max(ends)
        if a > 0:
            return 0, _INF
        raise _Unsure
    if op == "f":
        name = args[0]
        a, b = _bounds(args[1], box)
        if name in ("sin", "cos", "erf", "tanh"):
            return -1, 1
        if name == "atan":
            return floats.atan(a), floats.atan(b)
        if name == "exp":
            return floats.exp(a) if a < 700 else 1e300, floats.exp(b) if b < 700 else _INF
        if name == "cosh":
            return 1, _INF
        if name == "abs":
            return (0 if a <= 0 <= b else min(abs(a), abs(b))), max(abs(a), abs(b))
        if name == "sqrt" and a >= 0:
            return floats.sqrt(a), floats.sqrt(b)
        if name == "ln" and a > 0:
            return floats.log(a), floats.log(b) if b < _INF else _INF
        if name in ("sinh", "asinh"):
            f = getattr(floats, name)
            return f(a) if abs(a) < 700 else a, f(b) if abs(b) < 700 else b
    raise _Unsure


_EVERYWHERE = {"exp", "sin", "cos", "sinh", "cosh", "tanh", "atan", "asinh", "erf", "erfc", "erfi", "dawson", "fresnels", "fresnelc",
               "si", "shi"}


def _safe(t, box):
    """(is the value above 0, is it never 0) all over the box, as far as that is known."""
    try:
        low, high = _bounds(t, box)
    except _Unsure:
        return False, False
    return low > 0, low > 0 or high < 0


def _is_smooth(t, box):
    """Is the formula surely smooth all over the box and at its ends?"""
    op, args = t.op, t.args
    if op in ("x", "c", "pi", "e", "euler_gamma"):
        return True
    if op == "neg":
        return _is_smooth(args[0], box)
    if op in "+-*":
        return _is_smooth(args[0], box) and _is_smooth(args[1], box)
    if op == "/":
        return _is_smooth(args[0], box) and _is_smooth(args[1], box) and _safe(args[1], box)[1]
    if op == "**":
        if not all(_is_smooth(a, box) for a in args):
            return False
        if _is_c(args[1]) and args[1].args[0].is_integer():
            return args[1].args[0] >= 0 or _safe(args[0], box)[1]
        return _safe(args[0], box)[0]
    if op == "f":
        name, inside = args
        if not _is_smooth(inside, box):
            return False
        if name in _EVERYWHERE:
            return True
        if name in ("ln", "sqrt"):
            return _safe(inside, box)[0]
        if name == "abs":
            return _safe(inside, box)[1]
    return not _variables(t)


def _is_tame(t, j, box):
    """Is the formula smooth in the box but for places that _kinks finds, all of them for variable j?"""
    op, args = t.op, t.args
    inside = [a for a in args if isinstance(a, Expr)]
    if not inside:
        return op in ("x", "c", "pi", "e", "euler_gamma")
    if not all(_is_tame(a, j, box) for a in inside):
        return False
    if op in ("neg", "+", "-", "*") or op == "f" and args[0] in _EVERYWHERE:
        return True
    if op == "/":
        risky, safe = args[1], _safe(args[1], box)[1]
    elif op == "**":
        whole = _is_c(args[1]) and args[1].args[0].is_integer()
        if whole and args[1].args[0] >= 0:
            return True
        if not whole and _variables(args[1]):
            return _safe(args[0], box)[0]
        risky, safe = args[0], _safe(args[0], box)[1 if whole else 0]
    elif op == "f" and args[0] in ("ln", "sqrt", "abs"):
        risky, safe = args[1], _safe(args[1], box)[args[0] == "abs"]
    else:
        return False
    # a polynomial of j, or something of absolute values such as abs(x)**1.5
    while not safe and (risky.op == "f" and risky.args[0] in ("abs", "sqrt") or risky.op == "**" and not _variables(risky.args[1])
                        or risky.op == "*" and not _variables(risky.args[0]) and risky.args[0].op == "c"):
        risky = risky.args[1] if risky.op in "f*" else risky.args[0]
    return safe or _variables(risky) == {j} and bool(_polynomial(risky, j))


def _polynomial(t, k):
    """The coefficients of a polynomial of variable k as Nums, or None."""
    try:
        p = _coefficients(_put(t, [Expr("x", 0) if i == k else _K(0) for i in range(k + 1)], {}), 12)
        return [Num(_evaluate(v, [], {})) for v in p] if p else None
    except (_NoFormula, _CantWrite, ArithmeticError, ValueError, TypeError):
        return None


def _zeros(t):
    """{variable: places} where a formula of one variable is 0, or where the squares in one of several are."""
    names = _variables(t)
    found = {}
    if len(names) == 1:
        k, = names
        while t.op == "f" and t.args[0] in ("abs", "sqrt") or t.op == "**" and not _variables(t.args[1]):
            t = t.args[1] if t.op == "f" else t.args[0]
        c = _polynomial(t, k) or []
        while c and not c[-1]:
            c.pop()
        if len(c) > 1:
            found[k] = [r.real for r in polyroots(c[::-1]) if abs(r.imag) <= Num(10)**-20 * max(abs(r), Num(1))]
        return found

    def look(t):
        if t.op == "**" and _is_c(t.args[1]) and len(_variables(t.args[0])) == 1:
            for k, places in _zeros(t.args[0]).items():
                found.setdefault(k, []).extend(places)
        elif t.op not in ("x", "f"):
            for a in t.args:
                if isinstance(a, Expr):
                    look(a)
    look(t)
    return found


def _crossings(t, k, low, high):
    """All places between low and high where the formula of variable k is 0, or None if they aren't known. It can be a polynomial, or sin or cos
    of a + b x, if that comes to 0 less than 100 times."""
    while t.op == "neg" or t.op == "*" and _is_c(t.args[0]) and t.args[0].args[0]:
        t = t.args[-1]
    if _variables(t) != {k}:
        return None
    box = [(None, None)] * k + [(low, high)]
    if _safe(t, box)[1]:
        return []
    if t.op == "f" and t.args[0] in ("sin", "cos") and low is not None and high is not None:
        c = _polynomial(t.args[1], k)
        if c and len(c) == 2 and c[1].is_real() and c[0].is_real():
            shift = c[0] / Num.pi() - (Num(1) / 2 if t.args[0] == "cos" else 0)          # 0 where shift + b x/pi is a whole number
            ends = sorted(shift + c[1] * v / Num.pi() for v in (low, high))
            if ends[1] - ends[0] < 100:
                places = [(m - shift) * Num.pi() / c[1] for m in range(int(ends[0]) - 1, int(ends[1]) + 2)]
                return sorted(v for v in places if _below(low, v) and _below(v, high))
        return None
    if not _polynomial(t, k):
        return None
    return sorted(v for v in _zeros(t).get(k, []) if _below(low, v) and _below(v, high))


def _corners(t, k, low, high, found=None):
    """The places between low and high where a formula of variable k alone may not be smooth, as far as they are known."""
    found = [] if found is None else found
    op, args = t.op, t.args
    risky = args[1] if op == "/" or op == "f" and args[0] in ("ln", "sqrt", "abs") else \
        args[0] if op == "**" and not (_is_c(args[1]) and args[1].args[0].is_integer() and args[1].args[0] >= 0) else None
    if risky is not None:
        found.extend(v for v in _crossings(risky, k, low, high) or [] if not any(_same(v, w) for w in found))
    for a in args:
        if isinstance(a, Expr):
            _corners(a, k, low, high, found)
    return found


def _kinks(t, found=None):
    """{variable: places} where the formula may have a corner or blow up."""
    found = {} if found is None else found
    op, args = t.op, t.args
    risky = None
    if op == "/":
        risky = args[1]
    elif op == "**" and not (_is_c(args[1]) and args[1].args[0].is_integer() and args[1].args[0] >= 0):
        risky = args[0]
    elif op == "f" and args[0] in ("ln", "sqrt", "abs"):
        risky = args[1]
    if risky is not None:
        for k, places in _zeros(risky).items():
            have = found.setdefault(k, [])
            have.extend(v for v in places if not any(_same(v, w) for w in have))
    for a in args:
        if isinstance(a, Expr):
            _kinks(a, found)
    return found


def _narrow(t, found=None):
    """{variable: places} where the formula can have a peak that gets narrower and narrower, as exp(-x**2/t) has at x = 0."""
    found = {} if found is None else found
    if t.op == "/" and _variables(t.args[1]):
        for k, places in _zeros(t.args[0]).items():
            found.setdefault(k, []).extend(places)
    for a in t.args:
        if isinstance(a, Expr):
            _narrow(a, found)
    return found


def _same(a, b):
    """Are two places the same?"""
    if a is None or b is None:
        return a is b
    return abs(a - b) <= Num(10)**(8 - Num.precision) * max(abs(a), abs(b), Num(1))


def _below(a, b):
    """Is a really below b? An end None on the left is minus infinity, and on the right infinity."""
    return a is None or b is None or a < b and not _same(a, b)


def _common(box, other):
    """What two boxes have in common, or None."""
    out = []
    for (a, b), (c, d) in zip(box, other):
        low = c if a is None else a if c is None else max(a, c)
        high = d if b is None else b if d is None else min(b, d)
        if not _below(low, high):
            return None
        out.append((low, high))
    return out


def _read_box(on, n):
    """The box that somebody gives: (low, high), or a list of these for several variables."""
    if on is None:
        return [(None, None)] * n
    on = list(on)
    if n == 1 and len(on) == 2 and not isinstance(on[0], (tuple, list)):
        on = [on]
    if len(on) != n or any(p is not None and len(p) != 2 for p in on):
        raise ValueError(f"give (low, high) for each of the {n} variables" if n > 1 else "give (low, high)")
    box = [(None, None) if p is None else (_number(p[0]), _number(p[1])) for p in on]
    if not all(_below(a, b) for a, b in box):
        raise ValueError("each low must be below its high")
    return box


def _box_text(box, names):
    parts = []
    for (a, b), name in zip(box, names):
        a, b = (None if v is None else _place_text(v) for v in (a, b))
        if a is not None and b is not None:
            parts.append(f"{a} < {name} < {b}")
        elif a is not None or b is not None:
            parts.append(f"{name} > {a}" if b is None else f"{name} < {b}")
    return ", ".join(parts)


def _place_text(v):
    """A place as text, long numbers with 10 digits."""
    from ..fourier_analysis.generalized_functions import _short
    from ..core.expressions import _text
    from ..transforms.fourier_series import _written
    return _short(_text(_written(v, Num.precision - 8), [])[0])


# ---------------------------------------------------------------------------
# Test functions
# ---------------------------------------------------------------------------

class TestFunction:
    """A smooth function that is 0 outside of a box: what a distribution acts on.

    Parameters
    ----------
    f : function
        A formula of one or more variables that is smooth inside the box.
    on : pair or list of pairs, optional
        (low, high) for each variable. Outside of that it is 0. It must go to 0 smoothly at these ends, which isn't checked. If you leave
        it out, f is used everywhere, and should die away quickly, like exp(-x**2).

    Raises
    ------
    ValueError
        If f can't be written as a formula, or isn't smooth.

    See Also
    --------
    bump : The usual one.
    Distribution.pair : Uses them.
    SchwartzSpace : Functions that die away quickly.

    Notes
    -----
    You can add and multiply test functions, multiply them by smooth functions and numbers, and differentiate them.

    Examples
    --------
    >>> phi = TestFunction(lambda x: exp(-x**2))
    >>> phi.derivative()
    <test function of x: -2*x*exp(-x**2)>
    >>> bump(0, 2)(0), bump(0, 2)(2)
    (0.36787944117144232159552377016146086744581113103177, 0)
    """

    __test__ = False                              # for pytest, which looks for names like this

    def __init__(self, f, on=None):
        if isinstance(f, TestFunction):
            tree, names, on = f._tree, f._names, f._box if on is None else on
        else:
            if not callable(f) or isinstance(f, Num):
                raise TypeError("a test function must be a function")
            tree, names = _trace(f)
            if tree is None or _unknown_names([tree]):
                raise ValueError("a test function must be a formula, without if statements and unknown functions")
        self._tree, self._names = tree, list(names)
        self._box = _read_box(on, len(names))
        if on is None and not _is_smooth(tree, self._box):
            raise ValueError("this doesn't seem to be smooth everywhere. If it is smooth on a box and 0 outside, give on=")

    @classmethod
    def _make(cls, tree, names, box):
        self = object.__new__(cls)
        self._tree, self._names, self._box = tree, list(names), box
        return self

    @property
    def dimension(self):
        """How many variables it has."""
        return len(self._names)

    @property
    def support(self):
        """The box outside of which it is 0: (low, high) for each variable, with None for no end."""
        return list(self._box)

    def __call__(self, *x):
        if len(x) != len(self._names):
            raise TypeError(f"this function has {len(self._names)} variables")
        if any(isinstance(v, Expr) for v in x):
            raise _CantWrite("a test function isn't one formula")
        x = [Num(v) for v in x]
        for v, (a, b) in zip(x, self._box):
            if a is not None and v <= a or b is not None and v >= b:
                return Num(0)
        return Num(_evaluate(self._tree, x, {}))

    def derivative(self, *orders):
        """The derivative: how often by each variable, or once if there is only one variable."""
        orders = _read_orders(orders, len(self._names))
        return self._make(_derived(self._tree, orders), self._names, self._box)

    def integral(self, precision=None):
        """The integral over all places, to precision digits, or Num.precision if you leave that out."""
        from .distributions import _inside, _integrated
        from .nested import _shown
        digits = Num.precision if precision is None else _whole_number(precision, "precision")
        old = Num.precision
        Num.precision = max(old, digits + 10)
        try:
            found = _integrated(self._tree, list(range(len(self._names))), _inside(self._box, digits + 13), digits + 3)
        finally:
            Num.precision = old
        return _shown(*found, digits)

    def _with(self, other, how):
        if isinstance(other, TestFunction):
            if other.dimension != self.dimension:
                raise ValueError("the two have different numbers of variables")
            if how != "*" and other._box != self._box:
                raise ValueError("only test functions with the same support can be added")
            box = _common(self._box, other._box) if how == "*" else self._box
            if box is None:
                return self._make(_K(0), self._names, self._box)
            tree = other._tree
        else:
            box = self._box
            if callable(other) and not isinstance(other, Num):
                tree, names = _trace(other)
                if tree is None or len(names) != self.dimension:
                    raise ValueError("this needs a formula with as many variables")
            else:
                if how != "*":
                    return NotImplemented
                tree = _K(other)
        new = self._tree * tree if how == "*" else self._tree + tree if how == "+" else self._tree - tree
        return self._make(new, self._names, box)

    def __mul__(self, other):
        return self._with(other, "*")
    __rmul__ = __mul__

    def __add__(self, other):
        return self._with(other, "+")

    def __sub__(self, other):
        return self._with(other, "-")

    def __neg__(self):
        return self * -1

    def __repr__(self):
        text, where = _Formula(self._tree, self._names).text, _box_text(self._box, self._names)
        if len(text) > 100:
            text = "..."
        return f"<test function of {', '.join(self._names)}: {text}{' for ' + where if where else ''}>"


def _read_orders(orders, n):
    if len(orders) == 1 and isinstance(orders[0], (tuple, list)):
        orders = tuple(orders[0])
    if not orders and n == 1:
        orders = (1,)
    orders = [_whole_number(k, "an order") for k in orders]
    if len(orders) != n or min(orders) < 0:
        raise ValueError(f"say how often by each of the {n} variables, like derivative({', '.join(['1'] + ['0'] * (n - 1))})"
                         if n > 1 else "the order must be 0 or more")
    return orders


def _derived(t, orders):
    for k, count in enumerate(orders):
        for _ in range(count):
            t = _simplify(_diff(t, {}, k))
    return t


def bump(center=0, radius=1):
    """The usual test function: exp(-1/(1 - r**2)) with r = (x - center)/radius, and 0 for r of 1 or more.

    Parameters
    ----------
    center : number, or list of numbers
        Its middle. With several numbers it is a product of one bump for each variable.
    radius : number, or list of numbers, optional
        How far it goes in each direction.

    Returns
    -------
    TestFunction
        The bump. All of its derivatives are 0 at the ends.

    Raises
    ------
    ValueError
        If a radius isn't above 0.

    See Also
    --------
    Distribution.smoothed : Makes any distribution smooth with it.

    Examples
    --------
    >>> bump()
    <test function of x: exp(-1/(1 - x**2)) for -1 < x < 1>
    >>> bump().integral()
    0.4439938161680794378230489211705526637612017890457
    >>> bump([0, 1], 2)(0, 1) == exp(-2)
    True
    """
    centers = list(center) if isinstance(center, (list, tuple)) or type(center).__name__ == "Vector" else [center]
    radii = list(radius) if isinstance(radius, (list, tuple)) else [radius] * len(centers)
    if len(radii) != len(centers) or not centers:
        raise ValueError("give one radius, or one for each variable")
    centers, radii = [_number(c) for c in centers], [_number(r) for r in radii]
    if any(r is None or r <= 0 for r in radii) or None in centers:
        raise ValueError("the radius must be above 0, and all numbers finite")
    tree, box = _K(1), []
    for k, (c, r) in enumerate(zip(centers, radii)):
        u = (Expr("x", k) - _K(c)) / _K(r)
        tree = tree * _call("exp", -1 / (1 - u**2))
        box.append((c - r, c + r))
    return TestFunction._make(tree, _names(len(centers)), box)


def _names(n):
    return ["x", "y", "z", "w"][:n] if n <= 4 else [f"x{k}" for k in range(1, n + 1)]
