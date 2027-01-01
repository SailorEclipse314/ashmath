"""Reads the equations of a CustomSimulation, checks their units, and turns them into small steps on numbers.

An equation is a tree of tuples as in physics/formulas.py, which also knows ("do", name, a, b, ...) for what has several inputs,
("list", a, b) for a vector, ("part", a, k) for one of its parts, and ("less", a, b)."""

import ast
import re
from array import array

from ..core import float_functions as floats
from ..core.expressions import Expr, _as_expr
from ..core.fraction import Fraction
from ..core.num import Num
from ..core.state import LIBRARY, _drawing, _naming, _tracing
from ..core.vector import Vector
from ..physics import formulas
from ..physics.equations import _constant, CONSTANTS
from ..physics.quantities import Quantity
from ..physics.unit_table import dimension, factor, is_offset, NOTHING, read, si_units, write
from . import kernels

__all__ = []

_ONE = tuple(name for name in kernels.RULE_STEPS if name.isalpha() and name not in ("neg", "atan", "atan2", "min", "max", "choose")) + ("atan",)
_SEVERAL = {"atan2": 2, "min": None, "max": None, "dot": 2, "cross": 2, "unit": 1, "sum": 1, "mean": 1, "integral": 1, "d": 2, "laplacian": 1,
            "grad": 1, "div": 1, "curl": 1}
_LIKE = {"partial": "d", "gradient": "grad", "divergence": "div"}       # as ashmath calls them elsewhere
_PARTS = "xyz"
_SECOND = dimension(read("s"))
PLAIN = NOTHING


# ---------------------------------------------------------------------------
# Text to trees
# ---------------------------------------------------------------------------

def _named(text):
    """The text with x__1 for x', and ** for ^."""
    text = text.replace("^", "**").replace("’", "'")
    return re.sub(r"\b([^\W\d]\w*?)('+)((?:_j)?(?:_[xyz])?\b)?", lambda m: f"{m[1]}{m[3] or ''}__{len(m[2])}", text)


def nice(name):
    """x' for x__1."""
    base, _, primes = name.partition("__")
    return base + "'" * int(primes or 0)


_NUMBER = r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_POWER = r"(?:\s*\*\*\s*-?\d+)?"
_WITH_UNIT = re.compile(rf"({_NUMBER})[ \t]+([^\W\d]\w*|[°%Å])({_POWER})")
_MORE = re.compile(rf"\s*([*/])\s*([^\W\d]\w*)(?!\s*\()({_POWER})")
_ALONE = re.compile(rf"\(\s*({_NUMBER}[ \t]+[^()]*)\)")


def _is_unit(text):
    try:
        read(text)
    except (ValueError, KeyError):
        return False
    return text not in ("if", "else", "and", "or", "not")


def _quantity(text):
    """A tree for text like "5 N/m"."""
    made = Quantity(text)
    if is_offset(made._units):
        made = made.to("K")
    return "quantity", float(made._value) * float(factor(made._units)), dimension(made._units)


def _quantities(text, own):
    """The text with a function for each number with a unit. In 5 N/m*x the unit goes on for as long as there are units that aren't letters
    of the user."""
    found, out, at = [], [], 0

    def put(quantity):
        found.append(_quantity(quantity.replace("**", "^")))
        return f"_unit_({len(found) - 1})"

    def alone(match):                                         # (5 N/m) is always a number with a unit
        return f"({put(match[1])})" if _is_unit(match[1].replace("**", "^").split(None, 1)[1]) else match[0]
    text = _ALONE.sub(alone, text)
    for match in _WITH_UNIT.finditer(text):
        if match.start() < at or not _is_unit(match[2]):
            continue
        end = match.end()
        more = _MORE.match(text, end)
        while more and _is_unit(more[2]) and more[2] not in own and more[2] != "t" and (more[1] == "/" or more[2] not in CONSTANTS):
            end = more.end()
            more = _MORE.match(text, end)
        out += [text[at:match.start()], put(text[match.start():end])]
        at = end
    return "".join(out) + text[at:], found


def parse(text, functions=(), own=()):
    """One side of an equation as a tree. own are the letters of the user, which can't be units after * and /."""
    made, quantities = _quantities(_named(text).strip(), own)
    try:
        node = ast.parse(made, mode="eval").body
    except SyntaxError:
        raise ValueError(f"can't read {text!r}") from None

    def with_units(tree):
        if tree[:2] == ("do", "_unit_"):
            return quantities[int(tree[2][1])]
        return tuple(with_units(part) if isinstance(part, tuple) else part for part in tree)
    tree = _tree(node, text, functions)
    return with_units(tree) if quantities else tree


def equation(text, functions=(), own=()):
    """Both sides of an equation."""
    sides = re.split(r"(?<![<>=!])=(?!=)", text)
    if len(sides) != 2:
        raise ValueError(f"an equation needs one = sign: {text!r}")
    return tuple(parse(side, functions, own) for side in sides)


def condition(text, functions=(), own=()):
    """A tree that is below 0 when a condition like "y < 0" is true."""
    sides = re.split(r"[<>]=?", text)
    if len(sides) != 2:
        raise ValueError(f'an event needs a condition with < or >, like "y < 0", not {text!r}')
    a, b = (parse(side, functions, own) for side in sides)
    return ("-", a, b) if "<" in text else ("-", b, a)


def _tree(node, text, functions):
    def inside(part):
        return _tree(part, text, functions)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return ("number", Num(node.value))
    if isinstance(node, ast.Name):
        return ("name", node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return ("neg", inside(node.operand)) if isinstance(node.op, ast.USub) else inside(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in formulas._SIGNS:
        sign, a, b = formulas._SIGNS[type(node.op)], inside(node.left), inside(node.right)
        return ("neg", (sign, a[1], b)) if sign in "*/" and a[0] == "neg" else (sign, a, b)
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) in (2, 3):
        return ("list",) + tuple(inside(e) for e in node.elts)
    if isinstance(node, ast.Attribute) and node.attr in tuple(_PARTS):
        return ("part", inside(node.value), _PARTS.index(node.attr))
    if isinstance(node, ast.IfExp):
        return ("do", "choose", inside(node.test), inside(node.body), inside(node.orelse))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
        a, b = inside(node.left), inside(node.comparators[0])
        return ("less", a, b) if isinstance(node.ops[0], (ast.Lt, ast.LtE)) else ("less", b, a)
    if isinstance(node, ast.BoolOp):
        parts = [inside(v) for v in node.values]
        return ("do", "min" if isinstance(node.op, ast.And) else "max", *parts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ("-", ("number", Num(1)), inside(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Call) and len(node.args) == 1 and not node.keywords:
        inner = node.func                                     # derivative(f)(x) and derivative(f, 2)(x)
        if isinstance(inner.func, ast.Name) and inner.func.id == "derivative" and 1 <= len(inner.args) <= 2:
            return _derivative([inside(inner.args[0]), inside(node.args[0]), *map(inside, inner.args[1:])], text)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name, given = node.func.id, [inside(a) for a in node.args]
        name = _LIKE.get(name, name)
        if name == "d":
            return _derivative(given, text)
        if name in functions or name == "_unit_":
            return ("do", name, *given)
        if name == "pi" and not given:
            return formulas.PI
        if name in _ONE and len(given) == 1:
            return ("call", name, given[0])
        if name in _SEVERAL and (len(given) == _SEVERAL[name] or _SEVERAL[name] is None and given):
            return ("do", name, *given)
        if name in _ONE or name in _SEVERAL:
            raise ValueError(f"{name} takes {_SEVERAL.get(name, 1) or 'one or more'} inputs, not {len(given)}, in {text!r}")
        raise ValueError(f"there is no function {name} in {text!r}. There are {', '.join(sorted(_ONE + tuple(_SEVERAL)))}, and your own")
    raise ValueError(f"can't read {text!r}")


def _derivative(given, text):
    """d(f, x) and d(f, x, 2). By the time it's what x' means too."""
    if len(given) not in (2, 3) or given[1][0] != "name" or len(given) == 3 and given[2] not in [("number", Num(n)) for n in (1, 2, 3, 4)]:
        raise ValueError(f"a derivative must be like d(f, x) or d(f, x, 2), in {text!r}")
    tree, count = given[0], int(given[2][1]) if len(given) == 3 else 1
    if given[1][1] == "t":
        if tree[0] != "name":
            raise ValueError(f"only a letter can have a derivative by time, in {text!r}")
        base, _, primes = tree[1].partition("__")
        return "name", f"{base}__{int(primes or 0) + count}"
    for _ in range(count):
        tree = ("do", "d", tree, given[1])
    return tree


def replaced(tree, new):
    """The tree with other trees for some names. With another name for x, x' changes too."""
    if tree[0] == "name":
        base, _, primes = tree[1].partition("__")
        if primes and new.get(base, ("",))[0] == "name":
            return "name", f"{new[base][1]}__{primes}"
        return new.get(tree[1], tree)
    return tuple(replaced(part, new) if isinstance(part, tuple) else part for part in tree)


names = formulas.names


# ---------------------------------------------------------------------------
# What the equations are worked out with: small steps, or only units
# ---------------------------------------------------------------------------

_LIKE_THIS = dict({name: getattr(floats, name) for name in _ONE if hasattr(floats, name)}, ln=floats.log, log=floats.log10, abs=abs, neg=lambda a: -a,
                  sign=lambda a: (a > 0) - (a < 0))
_LIKE_THIS.update({"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b, "**": floats.pow})
_ORDER = {name: k for k, name in enumerate(kernels.RULE_STEPS)}


class Steps:
    """A list of steps, where the same one is only there once. Numbers in it stand for steps."""

    def __init__(self):
        self.nodes, self.known, self.moves = [], {}, []       # moves: does it change with the time or the state?

    def _put(self, key, moves):
        if key not in self.known:
            self.known[key] = len(self.nodes)
            self.nodes.append(key)
            self.moves.append(moves)
        return self.known[key]

    def number(self, value, dim=None):
        return self._put(("c", float(value)), False)

    def leaf(self, kind, k, dim=None):
        """The time "t", number k of the state "y", or value k "p"."""
        return self._put((kind, k), kind != "p")

    def _fixed(self, a, value=None):
        key = self.nodes[a]
        return key[0] == "c" and (value is None or key[1] == value)

    def do(self, op, *of):
        nodes = self.nodes
        if all(nodes[a][0] == "c" for a in of) and op in _LIKE_THIS:
            try:
                return self.number(_LIKE_THIS[op](*[nodes[a][1] for a in of]))
            except (ArithmeticError, ValueError):
                return self.number(floats.nan)
        a, b = (*of, None)[:2]
        if op == "**" and self._fixed(b):
            power = nodes[b][1]
            if power == 0.5:
                return self.do("sqrt", a)
            if power == int(power) and 0 < abs(power) <= 8:
                made = a
                for _ in range(int(abs(power)) - 1):
                    made = self.do("*", made, a)
                return made if power > 0 else self.do("/", self.number(1), made)
        if op == "+":
            if self._fixed(a, 0):
                return b
            if self._fixed(b, 0):
                return a
            if nodes[b][0] == "neg":
                return self.do("-", a, nodes[b][1])
        elif op == "-":
            if self._fixed(b, 0):
                return a
            if self._fixed(a, 0):
                return self.do("neg", b)
            if a == b:
                return self.number(0)
        elif op == "*":
            if self._fixed(a, 0) or self._fixed(b, 0):
                return self.number(0)
            if self._fixed(a, 1):
                return b
            if self._fixed(b, 1):
                return a
        elif op == "/":
            if self._fixed(b, 1):
                return a
            if self._fixed(a, 0) and not self._fixed(b, 0):
                return a
        elif op == "neg" and nodes[a][0] == "neg":
            return nodes[a][1]
        if op in "+*" and a > b:                              # the same either way
            of = b, a
        return self._put((op, *of), any(self.moves[a] for a in of))

    def made(self, outputs, state, values, groups=()):
        """All of it for the kernels: the steps that are needed for these outputs."""
        needed, waiting = set(), list(outputs)
        while waiting:
            a = waiting.pop()
            if a not in needed:
                needed.add(a)
                if self.nodes[a][0] not in ("c", "t", "y", "p"):
                    waiting.extend(self.nodes[a][1:])
        numbers = [a for a in sorted(needed) if self.nodes[a][0] == "c"]
        inputs = 1 + state + len(values) + len(numbers)
        place = {a: 1 + state + len(values) + k for k, a in enumerate(numbers)}
        steps = [a for a in sorted(needed) if self.nodes[a][0] not in ("c", "t", "y", "p")]
        steps.sort(key=lambda a: self.moves[a])               # each still comes after what it needs
        for a in needed:
            kind, k = self.nodes[a][:2]
            if kind in ("t", "y", "p"):
                place[a] = {"t": 0, "y": 1 + k, "p": 1 + state + k}[kind]
        rows = array("d")
        for k, a in enumerate(steps):
            place[a] = inputs + k
            op, *of = self.nodes[a]
            rows.extend([_ORDER[op], *([place[b] for b in of] + [0, 0])[:3]])
        return (rows.tobytes(), sum(not self.moves[a] for a in steps), array("d", [*values, *[self.nodes[a][1] for a in numbers]]).tobytes(),
                array("d", [place[a] for a in outputs]).tobytes(), array("d", groups).tobytes())


class UnitProblem(ValueError):
    pass


class _Dim:
    """A unit without its size, or None if it isn't known. A number that is written in an equation has its value too."""

    __slots__ = ("powers", "value")

    def __init__(self, powers, value=None):
        self.powers, self.value = powers, value


def unit_text(powers):
    return write(si_units(powers)) or "a plain number"


class Units:
    """In place of Steps, to see if the units fit."""

    def number(self, value, dim=PLAIN):
        return _Dim(dim, float(value))

    def leaf(self, kind, k, dim=None):
        return _Dim(dim)

    def do(self, op, *of):
        known = [a.powers for a in of]
        value = None
        if op in _LIKE_THIS and all(a.value is not None for a in of):
            try:
                value = _LIKE_THIS[op](*[a.value for a in of])
            except (ArithmeticError, ValueError):
                pass
        if op in ("+", "-", "min", "max", "<", "atan2", "choose"):
            a, b = of[-2:]
            if a.value == 0 or a.powers is None:               # 0 fits everything
                kind = b.powers if b.value != 0 or a.powers is None or a.powers == PLAIN else a.powers
            else:
                kind = a.powers
                if b.value != 0 and None not in (a.powers, b.powers) and a.powers != b.powers:
                    raise UnitProblem(f"{unit_text(a.powers)} and {unit_text(b.powers)} don't go together")
            return _Dim(PLAIN if op in ("<", "atan2") else kind, value)
        if op in ("neg", "abs"):
            return _Dim(known[0], value)
        if op == "sign":
            return _Dim(PLAIN, value)
        if op in "*/":
            if None in known:
                return _Dim(None, value)
            return _Dim(tuple(a + b if op == "*" else a - b for a, b in zip(*known)), value)
        if op == "sqrt":
            return _Dim(known[0] and tuple(p / 2 for p in known[0]), value)
        if op == "**":
            if known[1] not in (None, PLAIN):
                raise UnitProblem(f"a power can't have the unit {unit_text(known[1])}")
            if known[0] in (None, PLAIN):
                return _Dim(known[0], value)
            if of[1].value is None:
                raise UnitProblem(f"{unit_text(known[0])} to a power that isn't a plain number")
            exact = Fraction(of[1].value).limit_denominator(60)
            return _Dim(tuple(p * exact for p in known[0]), value)
        if known[0] not in (None, PLAIN):
            raise UnitProblem(f"{op} needs a plain number or an angle, not {unit_text(known[0])}")
        return _Dim(PLAIN, value)


class NoUnits(Units):
    """To see only which numbers are vectors."""

    def number(self, value, dim=PLAIN):
        return _Dim(None, float(value))

    def leaf(self, kind, k, dim=None):
        return _Dim(None)

    def do(self, op, *of):
        return _Dim(None, _LIKE_THIS[op](*[a.value for a in of]) if op in "+-*" and all(a.value is not None for a in of) else None)


# ---------------------------------------------------------------------------
# What the names stand for
# ---------------------------------------------------------------------------

class Variable:
    """Something that changes with time. order is the number of primes of what its equation gives."""

    def __init__(self, name, parts, dim, bodies=False, field=False, order=1):
        self.name, self.parts, self.dim = name, parts, dim    # parts: 0 for a number, or how many a vector has
        self.bodies, self.field, self.order, self.start = bodies, field, order, 0


class World:
    """All names of a simulation, and its equations with one name on the left."""

    def __init__(self, variables, values, coordinates, count, edges, functions):
        self.variables = {v.name: v for v in variables}
        self.values = values                                  # name: (place, parts, per body?, dim)
        self.coordinates = coordinates                        # name: (from, step, how many, dim)
        self.count, self.edges, self.functions = count, edges, functions
        self.rules, self.together = {}, {}                    # name: tree, and name: (unknowns, equations) for several at once
        self.cells = floats.prod(c[2] for c in coordinates.values()) if coordinates else 1
        self.size = 0
        for v in variables:
            self._layout(v)

    def _layout(self, v):
        v.each = max(1, v.parts) * (self.count if v.bodies else 1) * (self.cells if v.field else 1)

    def arrange(self):
        """Give each variable its place in the state."""
        self.size, self.groups = 0, []
        for v in self.variables.values():
            self._layout(v)
            v.start = self.size
            for _ in range(v.order):
                self.size += v.each
                self.groups.append(self.size)

    # ---- which name is what ----

    def state(self, name):
        """(variable, primes) if the name is a part of the state."""
        base, _, primes = name.partition("__")
        v = self.variables.get(base)
        return (v, int(primes or 0)) if v is not None and int(primes or 0) < v.order else None

    def part_of(self, name):
        """(name, which part) for r_x, if r is a vector here. r_x' is the part of r'."""
        base, _, primes = name.partition("__")
        if base[-2:] not in ("_x", "_y", "_z"):
            return None
        whole = base[:-2] + (f"__{primes}" if primes else "")
        v = self.variables.get(base[:-2])
        is_known = v is not None and v.parts or whole in self.values and self.values[whole][1] or whole in self.rules
        return (whole, _PARTS.index(base[-1])) if is_known else None

    def other(self, name):
        """The name without _j, which means the other body."""
        base, _, primes = name.partition("__")
        if not self.count or not base.endswith("_j"):
            return None
        return base[:-2] + (f"__{primes}" if primes else "")

    def is_known(self, name):
        """Does the name already have a value?"""
        if name in ("t", "pi", "i") or name in self.coordinates or self.state(name) or name in self.values or name in self.rules or name in self.together:
            return name != "i" or bool(self.count)
        other, part = self.other(name), self.part_of(name)
        if other is not None and (self.is_known(other)):
            return True
        if part is not None and self.is_known(part[0]):
            return True
        return name in CONSTANTS

    # ---- what a tree depends on: "i" the body, "j" another one, "cell" the place ----

    def needs(self, tree, seen=()):
        kind = tree[0]
        if kind in ("number", "quantity"):
            return frozenset()
        if kind == "name":
            return self._name_needs(tree[1], seen)
        found = frozenset().union(*[self.needs(part, seen) for part in tree[1:] if isinstance(part, tuple)])
        if kind == "do":
            if tree[1] == "sum":
                return found - {"j"} if "j" in found else found - {"i"}
            if tree[1] in ("mean", "integral"):
                return found - {"cell"}
        return found

    def _name_needs(self, name, seen):
        if name in self.together:
            if name in seen:
                return frozenset()
            unknowns, equations = self.together[name]
            return frozenset().union(*[self.needs(side, (*seen, *unknowns)) for left, right, _ in equations for side in (left, right)])
        if name in self.coordinates:
            return frozenset(("cell",))
        found = self.state(name)
        if found:
            return frozenset((["i"] if found[0].bodies else []) + (["cell"] if found[0].field else []))
        if name in self.values:
            return frozenset(("i",) if self.values[name][2] else ())
        if name in self.rules:
            if name in seen:
                raise ValueError(f"{nice(name)} depends on itself")
            return self.needs(self.rules[name], (*seen, name))
        if name == "i" and self.count:
            return frozenset(("i",))
        other = self.other(name)
        if other is not None and self.is_known(other):
            return frozenset("j" if n == "i" else n for n in self._name_needs(other, seen))
        part = self.part_of(name)
        return self._name_needs(part[0], seen) if part else frozenset()


class Work:
    """Works out trees, either with Steps or with Units."""

    def __init__(self, world, algebra):
        self.world, self.a, self.memo, self.forced = world, algebra, {}, {}
        self.needs, self.systems = {}, {}

    # ---- numbers and vectors ----

    def _number(self, value, dim=PLAIN):
        return self.a.number(value, dim)

    def _each(self, op, a, b):
        """op for two numbers, or for vectors part by part."""
        if isinstance(a, list) or isinstance(b, list):
            if op in "+-":
                if not (isinstance(a, list) and isinstance(b, list)):
                    number = a if not isinstance(a, list) else b
                    if self._is_zero(number):
                        return (b if number is a else a) if op == "+" or number is b else [self.a.do("neg", v) for v in b]
                    raise ValueError("a vector and a number can't be added")
                if len(a) != len(b):
                    raise ValueError(f"a vector with {len(a)} parts and one with {len(b)} don't go together")
                return [self.a.do(op, p, q) for p, q in zip(a, b)]
            if op == "*" and not (isinstance(a, list) and isinstance(b, list)):
                return [self.a.do("*", a, q) for q in b] if isinstance(b, list) else [self.a.do("*", p, b) for p in a]
            if op == "/" and not isinstance(b, list):
                return [self.a.do("/", p, b) for p in a]
            if op == "**" and isinstance(a, list) and not isinstance(b, list):       # v^2 is dot(v, v)
                return self.a.do("**", self._length(a), b) if not self._is(b, 2) else self._dot(a, a)
            raise ValueError("use dot or cross for a product of two vectors" if op == "*" else "a vector can't be there")
        return self.a.do(op, a, b)

    def _is(self, a, value):
        return (a.value if isinstance(a, _Dim) else self.a.nodes[a][1] if self.a.nodes[a][0] == "c" else None) == value

    def _is_zero(self, a):
        return self._is(a, 0)

    def _sum(self, parts):
        parts = list(parts)
        if not parts:
            return self._number(0)
        total = parts[0]
        for p in parts[1:]:
            total = self._each("+", total, p)
        return total

    def _dot(self, a, b):
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
            raise ValueError("dot needs two vectors")
        return self._sum(self.a.do("*", p, q) for p, q in zip(a, b))

    def _length(self, a):
        return self.a.do("sqrt", self._dot(a, a))

    # ---- names ----

    def _value(self, name, at):
        i, j, cell = at
        world = self.world
        if name in self.forced:
            return self.forced[name]
        if name == "t":
            return self.a.leaf("t", 0, _SECOND)
        if name in world.coordinates:
            low, step, _, dim = world.coordinates[name]
            return self._number(low + step * cell[list(world.coordinates).index(name)] / 2, dim)
        found = world.state(name)
        if found:
            v, primes = found
            if v.field:
                return self._at_cell(v, primes, i, cell)
            return self._stored(v, primes, i, 0)
        if name in world.values:
            place, parts, each, dim = world.values[name]
            start = place + (i * max(1, parts) if each else 0)
            made = [self.a.leaf("p", start + k, dim) for k in range(max(1, parts))]
            return made if parts else made[0]
        if name in world.rules or name in world.together:
            return self._rule(name, at)
        if name == "i" and world.count:
            return self._number(i + 1)
        if name == "pi":
            return self._number(floats.pi)
        other = world.other(name)
        if other is not None and world.is_known(other):
            if j is None:
                raise ValueError(f"{nice(name)} is about another body, so it must be inside of sum()")
            return self._value(other, (j, None, cell))
        part = world.part_of(name)
        if part is not None and world.is_known(part[0]):
            return self._part(self._value(part[0], at), part[1])
        if name in CONSTANTS:
            return self._number(float(_constant(name)), dimension(read(CONSTANTS[name][1])))
        raise ValueError(f"say what {nice(name)} is")

    def _rule(self, name, at):
        if name not in self.needs:
            self.needs[name] = self.world.needs(("name", name))
        needs = self.needs[name]
        if "j" in needs and at[1] is None:
            raise ValueError(f"{nice(name)} has a _j in it, so it must be inside of sum()")
        key = name, at[0] if "i" in needs else 0, at[2] if "cell" in needs else None, at[1] if "j" in needs else None
        if key not in self.memo:
            self.memo[key] = None
            place = key[1], key[3], at[2] if "cell" in needs else self._middle()
            try:
                self.memo[key] = self._together(name, place) if name in self.world.together else self.of(self.world.rules[name], place)
            except ValueError:
                del self.memo[key]
                raise
        if self.memo[key] is None:
            raise ValueError(f"{nice(name)} depends on itself")
        return self.memo[key]

    def _together(self, name, at):
        unknowns, equations = self.world.together[name]
        key = tuple(unknowns)
        if key not in self.systems:
            self.systems[key] = Together(self, unknowns, equations)
        return self.systems[key].value(name, at)

    def _middle(self):
        return tuple(2 * (c[2] // 2) for c in self.world.coordinates.values())

    def _part(self, a, k):
        if not isinstance(a, list) or k >= len(a):
            raise ValueError(f"there is no part {_PARTS[k]} of this")
        return a[k]

    def _stored(self, v, primes, i, cell):
        dim = v.dim and tuple(a - primes * b for a, b in zip(v.dim, _SECOND))
        parts = max(1, v.parts)
        start = v.start + primes * v.each + parts * ((i if v.bodies else 0) * (self.world.cells if v.field else 1) + cell)
        made = [self.a.leaf("y", start + k, dim) for k in range(parts)]
        return made if v.parts else made[0]

    def _at_cell(self, v, primes, i, cell):
        """A field at a place, counted in half cells. Between two cells it's the average."""
        for d, at in enumerate(cell):
            if at % 2:
                sides = [self._at_cell(v, primes, i, cell[:d] + (at + way,) + cell[d + 1:]) for way in (-1, 1)]
                return self._each("*", self._number(0.5), self._each("+", *sides))
        place, edge = 0, self.world.edges.get(v.name, "fixed")
        for d in range(len(cell)):
            n = list(self.world.coordinates.values())[d][2]
            k = cell[d] // 2
            if edge == "around":
                k %= n
            elif not 0 <= k < n:
                back = -k if k < 0 else 2 * (n - 1) - k
                inside = self._at_cell(v, primes, i, cell[:d] + (2 * back,) + cell[d + 1:])
                if edge == "free":                            # as in a mirror
                    return inside
                end = self._at_cell(v, primes, i, cell[:d] + (0 if k < 0 else 2 * (n - 1),) + cell[d + 1:])
                return self._each("-", self._each("*", self._number(2), end), inside)
            place = place * n + k
        return self._stored(v, primes, i, place)

    # ---- trees ----

    def of(self, tree, at):
        kind = tree[0]
        if kind == "number":
            return self._number(float(tree[1]))
        if kind == "quantity":
            return self._number(tree[1], tree[2])
        if kind == "name":
            return self._value(tree[1], at)
        if kind == "neg":
            a = self.of(tree[1], at)
            return [self.a.do("neg", v) for v in a] if isinstance(a, list) else self.a.do("neg", a)
        if kind == "call":
            a = self.of(tree[2], at)
            if isinstance(a, list):
                if tree[1] != "abs":
                    raise ValueError(f"{tree[1]} needs a number, not a vector")
                return self._length(a)
            return self.a.do(tree[1], a)
        if kind == "root":
            a, power = self.of(tree[1], at), self._number(1 / int(tree[2]))
            return self.a.do("*", self.a.do("sign", a), self.a.do("**", self.a.do("abs", a), power)) if int(tree[2]) % 2 else self.a.do("**", a, power)
        if kind == "list":
            return [self.of(part, at) for part in tree[1:]]
        if kind == "part":
            return self._part(self.of(tree[1], at), tree[2])
        if kind == "less":
            return self.a.do("<", self.of(tree[1], at), self.of(tree[2], at))
        if kind == "do":
            return self._do(tree[1], tree[2:], at)
        return self._each(kind, self.of(tree[1], at), self.of(tree[2], at))

    def _do(self, name, given, at):
        i, j, cell = at
        world = self.world
        if name in world.functions:
            return world.functions[name](self, [self.of(a, at) for a in given])
        if name == "sum":
            if not world.count:
                raise ValueError("sum adds up bodies, so the simulation needs bodies=2 or more")
            if "j" in world.needs(given[0]):
                return self._sum(self.of(given[0], (i, k, cell)) for k in range(world.count) if k != i)
            return self._sum(self.of(given[0], (k, None, cell)) for k in range(world.count))
        if name in ("mean", "integral"):
            return self._over_cells(name, given[0], i, j)
        if name in ("d", "laplacian", "grad", "div", "curl"):
            return self._slope(name, given, at)
        values = [self.of(a, at) for a in given]
        if name in ("min", "max"):
            total = values[0]
            for v in values[1:]:
                total = self.a.do(name, total, v)
            return total
        if name == "dot":
            return self._dot(*values)
        if name == "unit":
            return self._each("/", values[0], self._length(values[0]))
        if name == "cross":
            a, b = values
            if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
                raise ValueError("cross needs two vectors")

            def turned(p, q):
                return self.a.do("-", self.a.do("*", a[p], b[q]), self.a.do("*", a[q], b[p]))
            return turned(0, 1) if len(a) == 2 else [turned(1, 2), turned(2, 0), turned(0, 1)]
        if name == "choose":
            test, a, b = values
            if isinstance(a, list) != isinstance(b, list):
                raise ValueError("both sides of an if must be vectors or numbers")
            return [self.a.do("choose", test, p, q) for p, q in zip(a, b)] if isinstance(a, list) else self.a.do("choose", test, a, b)
        return self.a.do(name, *values)

    def _over_cells(self, name, tree, i, j):
        axes = list(self.world.coordinates.values())
        if not axes:
            raise ValueError(f"{name} needs a space")
        around = "around" in self.world.edges.values()
        places, weights = [()], [1.0]
        for _, step, n, _ in axes:                            # the trapezoid rule
            row = [1.0 if around or 0 < k < n - 1 else 0.5 for k in range(n)]
            places = [p + (2 * k,) for p in places for k in range(n)]
            weights = [w * v for w in weights for v in row]
        if isinstance(self.a, Units):
            places, weights = places[:1], weights[:1]
        total = self._sum(self._each("*", self._number(w), self.of(tree, (i, j, p))) for p, w in zip(places, weights))
        if name == "mean":
            return self._each("*", self._number(1 / sum(weights)), total)
        for _, step, _, dim in axes:
            total = self._each("*", total, self._number(step, dim))
        return total

    def _slope(self, name, given, at):
        """Derivatives by place, from what is half a cell to both sides. So a second one only needs the next cells."""
        i, j, cell = at
        axes = self.world.coordinates
        if not axes:
            raise ValueError(f'{name} needs a space, like space={{"x": ("0 m", "1 m", 100)}}')

        def along(tree_at, d):
            step, dim = list(axes.values())[d][1], list(axes.values())[d][3]
            sides = [tree_at(cell[:d] + (cell[d] + way,) + cell[d + 1:]) for way in (1, -1)]
            return self._each("/", self._each("-", *sides), self._number(step, dim))
        tree = given[0]
        if name == "d":
            if given[1][0] != "name" or given[1][1] not in axes:
                raise ValueError(f"d(f, x) needs one of {', '.join(axes)} as its second input")
            return along(lambda c: self.of(tree, (i, j, c)), list(axes).index(given[1][1]))
        if name == "grad":
            found = [along(lambda c: self.of(tree, (i, j, c)), d) for d in range(len(axes))]
            return found if len(axes) > 1 else found[0]
        if name == "laplacian":
            def twice(d):
                def once(c):
                    return self._do("d", (tree, ("name", list(axes)[d])), (i, j, c))
                return along(once, d)
            return self._sum(twice(d) for d in range(len(axes)))

        def part(k):
            def value(c):
                found = self.of(tree, (i, j, c))
                if len(axes) == 1 and name == "div" and not isinstance(found, list):
                    return found
                return self._part(found, k)
            return value
        if name == "div":
            return self._sum(along(part(d), d) for d in range(len(axes)))
        if len(axes) != 2:
            raise ValueError("curl needs a space with x and y")
        return self.a.do("-", along(part(1), 0), along(part(0), 1))


# ---------------------------------------------------------------------------
# Functions of the user
# ---------------------------------------------------------------------------

def own_function(name, f):
    """f in Python, as something that Work can use. It is called once with letters."""
    def use(work, given):
        if any(isinstance(a, list) for a in given):
            raise ValueError(f"{name} takes numbers, not vectors")
        if isinstance(work.a, Units):
            return _Dim(None)
        if len(given) not in traced:
            _tracing[0] += 1
            _naming[0] += 1
            _drawing[0] += 1
            try:
                found = f(*[Expr("x", k) for k in range(len(given))])
                tree = _as_expr(found) if not isinstance(found, (list, tuple, Vector)) else [_as_expr(v) for v in found]
            except Exception as problem:
                raise ValueError(f"{name} can't be written as a formula: {problem or type(problem).__name__}. Write it as text instead, where "
                                 '"a if x < 1 else b" works') from None
            finally:
                _tracing[0] -= 1
                _naming[0] -= 1
                _drawing[0] -= 1
            traced[len(given)] = tree
        tree = traced[len(given)]
        return [_walk(work, t, given, {}) for t in tree] if isinstance(tree, list) else _walk(work, tree, given, {})
    traced = {}
    return use


def _walk(work, t, given, memo):
    if id(t) in memo:
        return memo[id(t)]
    op, args = t.op, t.args
    if op == "x":
        made = given[args[0]]
    elif op == "c":
        made = work.a.number(float(args[0]))
    elif op in ("pi", "e", "euler_gamma"):
        made = work.a.number(float(LIBRARY[op]()))
    elif op in ("+", "-", "*", "/", "**", "neg"):
        made = work.a.do(op, *[_walk(work, a, given, memo) for a in args])
    elif op == "f" and args[0] in _ORDER:
        made = work.a.do(args[0], *[_walk(work, a, given, memo) for a in args[1:]])
    else:
        raise ValueError(f"{args[0] if op == 'f' else op} can't be in a simulation")
    memo[id(t)] = made
    return made


# ---------------------------------------------------------------------------
# From equations to one tree for each name
# ---------------------------------------------------------------------------

def solve(world, equations):
    """Put a tree for each unknown name into world.rules. equations are (left, right, text)."""
    waiting = list(equations)

    def unknown(tree):
        found = []
        for name in names(tree):
            other, part = world.other(name), world.part_of(name)
            if name not in world.variables and other is not None and not world.is_known(name) and name not in CONSTANTS:
                name = other
            if part is not None and not world.is_known(name):
                name = part[0]
            if not world.is_known(name):
                found.append(name)
            elif name in CONSTANTS and name in alone and name not in world.rules:
                found.append(name)
        return found
    # A constant's letter that stands alone on the left has a new meaning.
    alone = {left[1] for left, _, _ in waiting if left[0] == "name" and left[1] in CONSTANTS and left[1] not in world.values and not world.state(left[1])}
    while waiting:
        for k, (left, right, text) in enumerate(waiting):
            found = unknown(left) + unknown(right)
            if not found:
                raise ValueError(f"{text!r} says too much: everything in it is known already")
            if len(set(found)) == 1 and len(found) == 1:
                name = found[0]
                if name not in names(left) + names(right):
                    continue                                  # only a part of it, or that of another body
                a, b = (left, right) if name in names(left) else (right, left)
                try:
                    tree = formulas.turn_around(a, name, b)[0] if a[0] != "name" else b
                except (KeyError, IndexError, ValueError, TypeError):
                    continue
                world.rules[name] = tree
                del waiting[k]
                break
        else:
            break
    if waiting:
        found = list(dict.fromkeys(name for left, right, _ in waiting for name in unknown(left) + unknown(right)))
        if len(found) > len(waiting):
            missing = [n for n in found if "__" not in n] or found
            some = nice(missing[0])
            raise ValueError(f"there are {len(found)} unknowns ({', '.join(map(nice, found))}) but only {len(waiting)} equation"
                             f"{'' if len(waiting) == 1 else 's'} for them. If {some} is a value, say what it is, like {missing[0].partition('__')[0]}=2")
        if len(found) < len(waiting):
            raise ValueError(f"the equations say too much: {len(waiting)} of them for {', '.join(map(nice, found))}")
        for name in found:
            world.together[name] = found, waiting


class Together:
    """Several equations in which the unknowns are only multiplied by known things."""

    def __init__(self, work, unknowns, equations):
        self.work, self.unknowns, self.equations = work, unknowns, equations
        self.made, self.checks = {}, []

    def parts(self, name):
        base = name.partition("__")[0]
        v = self.work.world.variables.get(base)
        return v.parts if v is not None else 0

    def _left_over(self, values, at):
        """What is left of each equation with these values."""
        work = Work(self.work.world, self.work.a)
        work.forced = {}
        k = 0
        for name in self.unknowns:
            n = max(1, self.parts(name))
            work.forced[name] = values[k:k + n] if self.parts(name) else values[k]
            k += n
        out = []
        for left, right, _ in self.equations:
            found = work._each("-", work.of(left, at), work.of(right, at))
            out += found if isinstance(found, list) else [found]
        return out

    def solve(self, at):
        if at in self.made:
            return self.made[at]
        a = self.work.a
        n = sum(max(1, self.parts(name)) for name in self.unknowns)
        zero, one = a.number(0), a.number(1)
        rest = self._left_over([zero] * n, at)
        if len(rest) != n:
            raise ValueError("the equations don't fit the unknowns " + ", ".join(map(nice, self.unknowns)))
        columns = [[a.do("-", p, q) for p, q in zip(self._left_over([one if k == c else zero for k in range(n)], at), rest)] for c in range(n)]
        rows = [[columns[c][r] for c in range(n)] + [a.do("neg", rest[r])] for r in range(n)]
        found = _by_determinants(a, rows) if n <= 3 else _by_elimination(a, rows)
        # Is it true that they are only multiplied by known things? Then half of each gives half of the change.
        tries = [a.number(0.5 + 0.25 * k) for k in range(n)]
        for got, row in zip(self._left_over(tries, at), rows):
            expected = a.do("neg", row[-1])
            for t, c in zip(tries, row):
                expected = a.do("+", expected, a.do("*", t, c))
            self.checks.append((got, expected))
        self.made[at] = found
        return found

    def value(self, name, at):
        if isinstance(self.work.a, Units):
            return self._units(name, at)
        k = 0
        for other in self.unknowns:
            n = max(1, self.parts(other))
            if other == name:
                found = self.solve(at)[k:k + n]
                return found if self.parts(name) else found[0]
            k += n


    def _units(self, name, at):
        """The units of the unknowns, as far as they are known. Those of the equations are checked with them."""
        def unit(name):
            base, _, primes = name.partition("__")
            v = self.work.world.variables.get(base)
            one = _Dim(v and v.dim and tuple(a - int(primes or 0) * b for a, b in zip(v.dim, _SECOND)))
            return [one] * v.parts if v is not None and v.parts else one
        work = Work(self.work.world, self.work.a)
        work.forced = {n: unit(n) for n in self.unknowns}
        for left, right, _ in self.equations:
            work._each("-", work.of(left, at), work.of(right, at))
        return work.forced[name]


def _by_determinants(a, rows):
    n = len(rows)

    def det(m):
        if len(m) == 1:
            return m[0][0]
        total = None
        for c in range(len(m)):
            part = a.do("*", m[0][c], det([row[:c] + row[c + 1:] for row in m[1:]]))
            total = part if total is None else a.do("-" if c % 2 else "+", total, part)
        return total
    square = [row[:n] for row in rows]
    whole = det(square)
    return [a.do("/", det([row[:c] + [full[n]] + row[c + 1:] for row, full in zip(square, rows)]), whole) for c in range(n)]


def _by_elimination(a, rows):
    n = len(rows)
    rows = [list(row) for row in rows]
    for c in range(n):
        # A number that isn't 0 is safest.
        best = max(range(c, n), key=lambda r: (not a._fixed(rows[r][c], 0), a._fixed(rows[r][c]) and abs(a.nodes[rows[r][c]][1])))
        rows[c], rows[best] = rows[best], rows[c]
        for r in range(n):
            if r != c and not a._fixed(rows[r][c], 0):
                f = a.do("/", rows[r][c], rows[c][c])
                rows[r] = [a.do("-", p, a.do("*", f, q)) if k > c else a.number(0) for k, (p, q) in enumerate(zip(rows[r], rows[c]))]
    return [a.do("/", row[n], row[k]) for k, row in enumerate(rows)]
