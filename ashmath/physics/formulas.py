"""Reads formulas like "K = m*v**2/2", turns them around, and solves them for one letter.

A formula is a tree of tuples: ("number", Num), ("name", "v"), ("neg", a), ("call", "sin", a),
("root", a, n) and ("+", a, b), with - * / ** the same way.
"""

import ast

from ..core import functions
from ..core.fraction import Fraction
from ..core.num import Num

__all__ = []

FUNCTIONS = ("sqrt", "exp", "ln", "log", "sin", "cos", "tan", "asin", "acos", "atan",
             "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "abs")
_SIGNS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}
PI = ("name", "pi")


def read(text):
    """Both sides of 'left = right' as trees."""
    sides = text.split("=")
    if len(sides) != 2:
        raise ValueError(f"a formula needs one = sign: {text!r}")
    try:
        return tuple(_tree(ast.parse(side.strip(), mode="eval").body, side) for side in sides)
    except SyntaxError:
        raise ValueError(f"can't read the formula {text!r}") from None


def _tree(node, text):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return ("number", Num(node.value))
    if isinstance(node, ast.Name):
        return ("name", node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ("neg", _tree(node.operand, text))
    if isinstance(node, ast.BinOp) and type(node.op) in _SIGNS:
        sign, a, b = _SIGNS[type(node.op)], _tree(node.left, text), _tree(node.right, text)
        if sign in "*/" and a[0] == "neg":                         # -(k*x) instead of (-k)*x
            return ("neg", (sign, a[1], b))
        return (sign, a, b)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
        return ("call", node.func.id, _tree(node.args[0], text))
    raise ValueError(f"can't read the formula {text.strip()!r}")


def names(tree):
    """Every letter in a tree, as often as it is there."""
    if tree[0] == "name":
        return [tree[1]] if tree[1] != "pi" else []
    return [name for part in tree[1:] if isinstance(part, tuple) for name in names(part)]


def value(tree, values):
    """What a tree is worth. The values can be Nums, Quantities or _Ratios."""
    kind = tree[0]
    if kind == "number":
        return tree[1]
    if kind == "name":
        return values[tree[1]] if tree[1] in values else functions.pi()
    if kind == "neg":
        return -value(tree[1], values)
    if kind == "call":
        x = value(tree[2], values)
        return abs(x) if tree[1] == "abs" else getattr(functions, tree[1])(x)
    if kind == "root":
        x, n = value(tree[1], values), int(tree[2])
        return -functions.root(-x, n) if n % 2 and x.is_real() and x < 0 else functions.root(x, n)
    a, b = value(tree[1], values), value(tree[2], values)
    if kind == "+":
        return a + b
    if kind == "-":
        return a - b
    if kind == "*":
        return a * b
    return a / b if kind == "/" else a ** b


# ---------------------------------------------------------------------------
# Turning a formula around, for a letter that is in it once
# ---------------------------------------------------------------------------

_ONE, _TWO = ("number", Num(1)), ("number", Num(2))


def _split(tree):
    """A product as its number in front, which can be 1, and the rest, which can be None."""
    if tree[0] == "number":
        return tree[1], None
    if tree[0] == "*":
        number, rest = _split(tree[1])
        return number, tree[2] if rest is None else ("*", rest, tree[2])
    return Num(1), tree


def _joined(number, rest):
    """number*rest, with the number first in the product."""
    if rest is None or number == 1:
        return rest or ("number", number)
    if rest[0] == "*":
        return ("*", _joined(number, rest[1]), rest[2])
    return ("*", ("number", number), rest)


def _times(a, b):
    if a[0] == "neg" or b[0] == "neg":
        return _negative(_times(_negative(a), b) if a[0] == "neg" else _times(a, _negative(b)))
    if b[0] == "/":
        return _over(_times(a, b[1]), b[2])
    if a[0] == "/":
        return _over(_times(a[1], b), a[2])
    (m, a), (n, b) = _split(a), _split(b)
    if a is None or b is None:
        return _joined(m * n, a or b)
    if b[0] == "*":
        return _times(_joined(m * n, _times(a, b[1])), b[2])
    return _joined(m * n, ("*", b, a) if b == PI else ("*", a, b))


def _over(a, b):
    if b == _ONE:
        return a
    if a == b:
        return _ONE
    if a[0] == "neg" or b[0] == "neg":
        return _negative(_over(_negative(a), b) if a[0] == "neg" else _over(a, _negative(b)))
    if a[0] == b[0] == "number" and (a[1] / b[1]).is_integer():
        return ("number", a[1] / b[1])
    if b[0] == "/":
        return _over(_times(a, b[2]), b[1])
    if a[0] == "/":
        return _over(a[1], _times(a[2], b))
    return ("/", a, b)


def _minus(a, b):
    if b[0] == "neg":
        return ("+", a, b[1])
    return ("neg", b) if a == ("number", Num(0)) else ("-", a, b)


def _negative(a):
    if a[0] == "-":
        return ("-", a[2], a[1])
    return a[1] if a[0] == "neg" else ("neg", a)


def _fraction(tree):
    """The Fraction that a tree of whole numbers stands for, or None."""
    if tree[0] == "number":
        return Fraction(str(tree[1]))
    if tree[0] == "neg":
        inside = _fraction(tree[1])
        return None if inside is None else -inside
    if tree[0] == "/":
        a, b = _fraction(tree[1]), _fraction(tree[2])
        return a / b if a is not None and b else None
    return None


def _to_power(tree, power):
    if power < 0:
        return _over(_ONE, _to_power(tree, -power))
    top, below = power.numerator, power.denominator
    if top != 1:
        tree = ("**", tree, ("number", Num(top)))
    if below == 1:
        return tree
    return ("call", "sqrt", tree) if below == 2 else ("root", tree, below)


def _both_signs(tree):
    return [tree, _negative(tree)]


TURNS = "_turns"      # how many whole turns to add to an angle


def _undo_call(name, y, turns):
    """Every x with name(x) = y. With turns, those of sin, cos and tan have a letter for them."""
    def call(other, x=y):
        return ("call", other, x)
    if name in ("sin", "cos", "tan"):
        found = call("a" + name)
        found = {"sin": [found, ("-", PI, found)], "cos": [found, ("neg", found)],
                 "tan": [found]}[name]
        turn = PI if name == "tan" else _times(_TWO, PI)
        return [("+", x, ("*", turn, ("name", TURNS))) for x in found] if turns else found
    if name == "sqrt":
        return [("**", y, _TWO)]
    if name == "log":
        return [("**", ("number", Num(10)), y)]
    if name == "abs":
        return _both_signs(y)
    if name == "cosh":
        return _both_signs(call("acosh"))
    other = {"exp": "ln", "ln": "exp"}.get(name) or (
        name[1:] if name.startswith("a") else "a" + name)
    return [call(other)]


def turn_around(tree, name, y, turns=False):
    """Every tree x for which tree = y if name = x. name must be in the tree once."""
    def inside(part, y):
        return turn_around(part, name, y, turns)
    kind = tree[0]
    if kind == "name":
        return [y]
    if kind == "neg":
        return inside(tree[1], _negative(y))
    if kind == "call":
        return [x for z in _undo_call(tree[1], y, turns) for x in inside(tree[2], z)]
    a, b = tree[1], tree[2]
    first = name in names(a)
    if kind == "+":
        return inside(a, _minus(y, b)) if first else inside(b, _minus(y, a))
    if kind == "-":
        return inside(a, ("+", y, b) if b != y else _times(_TWO, y)) if first \
            else inside(b, _minus(a, y))
    if kind == "*":
        return inside(a, _over(y, b)) if first else inside(b, _over(y, a))
    if kind == "/":
        return inside(a, _times(y, b)) if first else inside(b, _over(a, y))
    if not first:                                                  # a**x
        return inside(b, _over(("call", "ln", y), ("call", "ln", a)))
    power = _fraction(b)
    if power is None:
        return inside(a, ("**", y, _over(_ONE, b)))
    back = _to_power(y, 1 / power)
    found = inside(a, back)
    return found + inside(a, _negative(back)) if power.numerator % 2 == 0 else found


# ---- text ----

_STRENGTH = {"+": 1, "-": 1, "neg": 1, "*": 2, "/": 2, "**": 4}


def write(tree):
    """A tree as Python code."""
    kind = tree[0]
    if kind == "number":
        return str(tree[1])
    if kind == "name":
        return tree[1] if tree[1] != "pi" else "pi()"
    if kind == "call":
        return f"{tree[1]}({write(tree[2])})"
    if kind == "root":
        return f"root({write(tree[1])}, {tree[2]})"
    if kind == "neg":
        return "-" + _inside(tree[1], 2)
    here = _STRENGTH[kind]
    left = _inside(tree[1], here + (kind == "**"))
    right = _inside(tree[2], here + (kind in "-/") if kind != "**" else 5)
    return f"{left} {kind} {right}" if here == 1 else f"{left}{kind}{right}"


def _inside(tree, needed):
    text = write(tree)
    return f"({text})" if _STRENGTH.get(tree[0], 9) < needed else text


# ---------------------------------------------------------------------------
# Solving in numbers
# ---------------------------------------------------------------------------

class _NotRatio(Exception):
    pass


class _Ratio:
    """A fraction of two polynomials in the unknown: lists of Nums, constant part first."""

    def __init__(self, top, below):
        self.top, self.below = top, below

    @staticmethod
    def of(x):
        return x if isinstance(x, _Ratio) else _Ratio([x], [Num(1)])

    def __add__(self, other):
        other = self.of(other)
        if self.below == other.below:
            return _Ratio(_sum(self.top, other.top), self.below)
        return _Ratio(_sum(_product(self.top, other.below), _product(other.top, self.below)),
                      _product(self.below, other.below))

    __radd__ = __add__

    def __neg__(self):
        return _Ratio([-c for c in self.top], self.below)

    def __sub__(self, other):
        return self + -self.of(other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self.of(other)
        return _Ratio(_product(self.top, other.top), _product(self.below, other.below))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.of(other)
        return self * _Ratio(other.below, other.top)

    def __rtruediv__(self, other):
        return self.of(other) / self

    def __pow__(self, n):
        if isinstance(n, _Ratio) or not (n.is_integer() and 0 < abs(n) <= 6):
            raise _NotRatio
        result = self
        for _ in range(abs(int(n)) - 1):
            result = result * self
        return result if n > 0 else 1 / result

    def __rpow__(self, base):
        raise _NotRatio

    def __abs__(self):
        raise _NotRatio


def _sum(p, q):
    if len(p) < len(q):
        p, q = q, p
    return [a + b for a, b in zip(p, q)] + p[len(q):]


def _product(p, q):
    result = [Num(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i + j] += a * b
    return result


def _polynomial_answers(left, right, values, name):
    """The answers if this is an equation of degree 1 or 2, or None."""
    x = _Ratio([Num(0), Num(1)], [Num(1)])
    try:
        ratio = _Ratio.of(value(left, {**values, name: x})) - value(right, {**values, name: x})
    except (_NotRatio, TypeError, AttributeError):      # a function of the unknown
        return None
    p = ratio.top
    while len(p) > 1 and not p[-1]:
        p = p[:-1]
    if len(p) == 2:
        return [-p[0] / p[1]]
    if len(p) != 3:
        return [] if len(p) == 1 else None
    c, b, a = p
    inside = b * b - 4 * a * c
    if inside < 0:
        return []
    q = -(b + (inside.sqrt() if b >= 0 else -inside.sqrt())) / 2
    return [q / a, c / q] if q else [Num(0)]


def _real(x):
    return x if x.is_real() else None


def _gap(left, right, values, name):
    """left - right as a function of the unknown, None where it has no real value. And how large
    that can be from rounding alone."""
    def f(x):
        known = {**values, name: x}
        try:
            return _real(value(left, known) - value(right, known))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None

    def noise(x):
        known = {**values, name: x}
        return (_size(left, known) + _size(right, known)) * Num(10) ** (8 - Num.precision)
    return f, noise


def _searched(f, noise, low, high):
    """The places from low to high where f changes its sign."""
    if high is not None:
        places = [low + (high - low) * k / 256 for k in range(257)]
    else:
        places = [Num(10) ** (Num(k) / 8) for k in range(-45 * 8, 55 * 8 + 1)]
        if low is None or low < 0:
            places = [-x for x in reversed(places)] + places
    known = []
    for x in places:
        y = f(x)
        if known and (known[-1][1] is None) != (y is None):       # up to where f ends
            a, b = known[-1][0], x
            known.append(_edge(f, a, b) if y is None else _edge(f, b, a))
        known.append((x, y))
    found = []
    for (a, fa), (b, fb) in zip(known, known[1:]):
        if fa is None or fb is None or not (fa or fb):            # 0 where all digits cancel
            continue
        if not fa or not fb:
            found.append(b if fa else a)
        elif (fa < 0) != (fb < 0) and max(abs(fa), abs(fb)) > noise(b):
            found.append(_between(f, a, b))
    for (a, fa), (b, fb), (c, fc) in zip(known, known[1:], known[2:]):
        if None not in (fa, fb, fc) and fa * fb > 0 and fb * fc > 0 \
                and abs(fa) > abs(fb) < abs(fc):         # it may touch 0 around b, or cross it twice
            found += _around_a_dip(f, a, b, c)
    return found


def _around_a_dip(f, a, b, c):
    """Where f is 0 between a and c, if it comes closest to 0 near b without crossing it there."""
    start, end, sign = a, c, functions.sign(f(b))
    for _ in range(3 * Num.precision):
        if c - a <= abs(b) * Num(10) ** (-Num.precision // 2):
            break
        left = b - a > c - b
        x = (a + b) / 2 if left else (b + c) / 2
        y = f(x)
        if y is None:
            return []
        if y * sign <= 0:
            return [_between(f, start, x), _between(f, x, end)] if y else [x]
        if y * sign < f(b) * sign:
            a, b, c = (a, x, b) if left else (b, x, c)
        else:
            a, c = (x, c) if left else (a, x)
    return [b] if abs(f(b)) < abs(f(start)) * Num(10) ** (-Num.precision // 3) else []


def _edge(f, good, bad):
    """The last place with a value on the way from good to bad, and that value."""
    for _ in range(4 * Num.precision):
        middle = (good + bad) / 2
        if f(middle) is None:
            bad = middle
        else:
            good = middle
    return good, f(good)


def _between(f, a, b):
    """Where f is 0 between a and b, by halving, with straight lines once those are better."""
    fa, fb = f(a), f(b)
    for step in range(8 * Num.precision):
        x = (a * fb - b * fa) / (fb - fa) if step % 3 and fa != fb else (a + b) / 2
        if not min(a, b) < x < max(a, b):
            x = (a + b) / 2
        y = f(x)
        if y is None or not y or x == a or x == b:
            return x
        if (y < 0) == (fa < 0):
            a, fa = x, y
        else:
            b, fb = x, y
        if abs(a - b) <= abs(b) * Num(10) ** (2 - Num.precision):
            break
    return x


def _first_turn(tree, values, low):
    """The value of tree. If it can have more turns, the smallest one that is 0 or more, or the
    one nearest to 0 if it can be negative."""
    if TURNS not in names(tree):
        return value(tree, values)
    x = value(tree, {**values, TURNS: Num(0)})
    step = value(tree, {**values, TURNS: Num(1)}) - x
    if not (x.is_real() and step.is_real()):
        return x
    turns = -x / step
    if low is None or low < 0:
        return value(tree, {**values, TURNS: Num(round(turns))})
    almost = Num(10) ** (10 - Num.precision)
    turns = functions.ceil(turns - almost) if step > 0 else functions.floor(turns + almost)
    return value(tree, {**values, TURNS: turns})


def solve(left, right, name, values, low, high):
    """Every real answer from low to high (None if it has no end) with left = right."""
    count = names(left).count(name) + names(right).count(name)
    exact = True
    if count == 1:
        if name in names(right):
            left, right = right, left
        candidates = []
        for tree in turn_around(left, name, right, turns=True):
            try:
                candidates.append(_first_turn(tree, values, low))
            except (ValueError, ZeroDivisionError, OverflowError):
                pass
    else:
        try:
            candidates = _polynomial_answers(left, right, values, name)
        except ZeroDivisionError:
            candidates = None
        if candidates is None:
            exact = False
            candidates = _searched(*_gap(left, right, values, name), low, high)
    found = []
    slack = Num(10) ** (8 - Num.precision)
    for x in candidates:
        if not x.is_real() or (low is not None and x < low - slack * abs(low)) \
                or (high is not None and x > high + slack * abs(high)):
            continue
        if _holds(left, right, {**values, name: x}, exact):
            found.append(x)
    return found


def _holds(left, right, values, exact):
    """Is left = right here? This leaves out answers that only turning around gives."""
    try:
        a, b = value(left, values), value(right, values)
    except (ValueError, ZeroDivisionError, OverflowError):
        return False
    size = _size(left, values) + _size(right, values)
    return abs(a - b) <= size * Num(10) ** -(Num.precision // 2 if exact else Num.precision // 3)


def _size(tree, values):
    """How large the parts are that a tree adds up, which may cancel each other."""
    if tree[0] in "+-":
        return _size(tree[1], values) + _size(tree[2], values)
    if tree[0] == "*":
        return _size(tree[1], values) * _size(tree[2], values)
    if tree[0] == "/":
        return _size(tree[1], values) / abs(value(tree[2], values))
    return _size(tree[1], values) if tree[0] == "neg" else abs(value(tree, values))
