"""Small programs about whole numbers and lists, with what they need and what they promise."""

import re
from ..core.float_functions import gcd as _gcd

from ..logic.first_order import _free, _is_word, _names_of_term, _Reader, _WORDS, _write

__all__ = ["Program"]

# ---------------------------------------------------------------------------
# An expression is a term of a FirstOrderFormula, where a[i] is item(a, i), x // y is
# div(x, y) and x % y is mod(x, y). A list after a[i] = v is changed(a, i, v).
#
# A statement is a tuple that starts with its kind and the number of its line:
#     ("set", line, [(name, index or None)], [terms])
#     ("if", line, condition, [statements], [statements])
#     ("while", line, condition, [statements], Loop)
#     ("return", line, term or None)   ("assert", line, condition)   ("break", line)
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*(<->|<=>|->|=>|!=|<=|>=|==|\*\*|//|&&|\|\||exists!|∃!|[^\W\d]\w*|\d+|\S)")
_MOST_STEPS = 100000


def _power(x, n):
    return x ** n if 0 <= n < 200 else None


def _product_up_to(n):
    found = 1
    for k in range(2, n + 1):
        found *= k
    return found if 0 <= n < 200 else None


def _fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a if 0 <= n < 500 else None


# What can be used in programs or in what is said about them: {name: (is it only for statements?, how to work it out, axioms)}
BUILT_IN = {
    "abs": (False, abs, {"abs": "forall x: (x >= 0 -> abs(x) = x) and (x < 0 -> abs(x) = -x)"}),
    "max": (False, max, {"max": "forall x, y: (x >= y -> max(x, y) = x) and (x < y -> max(x, y) = y)"}),
    "min": (False, min, {"min": "forall x, y: (x <= y -> min(x, y) = x) and (x > y -> min(x, y) = y)"}),
    "gcd": (True, _gcd, {"gcd and zero": "forall x: x >= 0 -> gcd(x, 0) = x",
                         "gcd and remainder": "forall x, y: x >= 0 and y > 0 -> gcd(x, y) = gcd(y, mod(x, y))",
                         "gcd and difference": "forall x, y: gcd(x, y) = gcd(x - y, y) and gcd(x, y) = gcd(x, y - x)",
                         "gcd of itself": "forall x: x >= 0 -> gcd(x, x) = x"}),
    "factorial": (True, _product_up_to, {"factorial of zero": "factorial(0) = 1",
                                         "factorial": "forall n: n > 0 -> factorial(n) = n*factorial(n - 1)"}),
    "fibonacci": (True, _fibonacci, {"first fibonacci": "fibonacci(0) = 0 and fibonacci(1) = 1",
                                     "fibonacci": "forall n: n > 1 -> fibonacci(n) = fibonacci(n - 1) + fibonacci(n - 2)"}),
    "power": (True, _power, {"power zero": "forall x: power(x, 0) = 1",
                             "power": "forall x, n: n > 0 -> power(x, n) = x*power(x, n - 1)"}),
    "sum": (True, lambda a, n: sum(a[:n]) if 0 <= n <= len(a) else None,
            {"sum of nothing": "forall a: sum(a, 0) = 0", "sum": "forall a, n: n > 0 -> sum(a, n) = sum(a, n - 1) + item(a, n - 1)"}),
}


class Broken(Exception):
    """Something that should hold doesn't, while a program runs."""

    def __init__(self, line, what):
        super().__init__(f"line {line}: {what}")
        self.line, self.what = line, what


class TooLong(Exception):
    pass


class _ProgramReader(_Reader):
    """Reads expressions with a[i], // and % too."""

    def __init__(self, text, line):
        self.line = line
        self.text, self.tokens, self.place, end = text, [], 0, 0
        while text[end:].strip():
            found = _TOKEN.match(text, end)
            self.tokens.append((_WORDS.get(found[1], found[1]), found[1], found.start(1)))
            end = found.end()
        self.tokens.append(("", "", len(text)))
        self.furthest = 0

    def problem(self):
        return ValueError(f"line {self.line}: {super().problem()}")

    def term(self, strength=1):
        if strength != 2:
            return super().term(strength)
        tree = self.term(3)
        while self.token in ("*", "/", "//", "%"):
            op = self.next()
            if op == "/":
                raise ValueError(f"line {self.line}: a program has only whole numbers, so use // to divide")
            tree = ("call", {"*": "*", "//": "div", "%": "mod"}[op], tree, self.term(3))
        return tree

    def thing(self):
        tree = super().thing()
        while self.token == "[":
            self.next()
            tree = ("call", "item", tree, self.term())
            self.need("]")
        return tree

    def several(self):
        found = [self.term()]
        while self.token == ",":
            self.next()
            found.append(self.term())
        return found


def shown(tree):
    """A formula about a program as text, in the words of the program."""
    if tree[0] in ("name", "call"):
        return _write(("=", _plain(tree), ("name", "0")))[:-4]
    return _write(_in_a_row(_with_terms(tree, _plain)))


def _in_a_row(tree):
    """Write 0 <= k and k < n as 0 <= k < n."""
    op = tree[0]
    if op in ("true", "false", "=", "rel"):
        return tree
    if op in ("forall", "exists", "exists!"):
        return (*tree[:3], _in_a_row(tree[3]))
    parts = [_in_a_row(part) for part in tree[1:]]
    if op == "and":
        k = 0
        while k + 1 < len(parts):
            one, two = parts[k], parts[k + 1]
            if one[0] == two[0] == "rel" and one[3] == two[2] and one[1][0] == two[1][0] and one[1][0] in "<>":
                parts[k:k + 2] = [("rel", two[1], ("name", _write(one)), two[3])]
            else:
                k += 1
        if len(parts) == 1:
            return parts[0]
    return (op, *parts)


def _plain(t, inside=False):
    if t is None or t[0] == "name":
        return t
    parts = [_plain(part, True) for part in t[2:]]

    def text(part):
        return _write(("=", part, ("name", "0")))[:-4]
    if t[1] == "item":
        return "name", f"{text(parts[0])}[{text(_plain(t[3]))}]"
    if t[1] in ("div", "mod"):
        sides = [f"({text(part)})" if part[0] == "call" and part[1] in ("+", "-", "*")[2 * (k == 0):] or part[0] == "call" and part[1] in ("+", "-")
                 else text(part) for k, part in enumerate(parts)]
        found = f" {'//' if t[1] == 'div' else '%'} ".join(sides)
        return "name", f"({found})" if inside else found
    return ("call", t[1], *parts)


def _with_terms(tree, change):
    """The formula after changing each of its terms."""
    op = tree[0]
    if op in ("true", "false"):
        return tree
    if op == "=":
        return op, change(tree[1]), change(tree[2])
    if op == "rel":
        return ("rel", tree[1], *map(change, tree[2:]))
    if op in ("forall", "exists", "exists!"):
        return op, tree[1], change(tree[2]) if tree[2] else None, _with_terms(tree[3], change)
    return (op, *(_with_terms(part, change) for part in tree[1:]))


def _calls(tree):
    """All calls in a term or formula, those inside others first."""
    if not isinstance(tree, tuple):
        return
    for part in tree[1:]:
        yield from _calls(part)
    if tree[0] == "call":
        yield tree


def both(parts):
    """The parts with "and" between them, without "and" inside "and"."""
    flat = []
    for part in parts:
        flat += part[1:] if part[0] == "and" else [part]
    return ("and", *flat) if len(flat) > 1 else flat[0] if flat else ("true",)


class Loop:
    """What is known about a loop: invariants as (line, formula), the term that gets smaller, or None, and the name after a "for"."""

    def __init__(self, line, counter=None):
        self.line, self.invariants, self.smaller, self.counter = line, [], None, counter


class Function:
    """A function of a program."""

    def __init__(self, line, name, inputs):
        self.line, self.name, self.inputs = line, name, inputs
        self.needs, self.promises, self.smaller, self.body = [], [], None, []
        self.lists = set()

    def loops(self):
        def of(body):
            for s in body:
                if s[0] == "if":
                    yield from of(s[3])
                    yield from of(s[4])
                elif s[0] == "while":
                    yield s
                    yield from of(s[3])
        return list(of(self.body))


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

_SPECIAL = ("requires", "ensures", "invariant", "decreases")
_NAME = re.compile(r"[^\W\d]\w*")


class _Lines:

    def __init__(self, text):
        self.lines, self.place = [], 0
        for number, line in enumerate(text.expandtabs(4).split("\n"), 1):
            line = line.split("#")[0].rstrip()
            if line.strip():
                self.lines.append((number, len(line) - len(line.lstrip()), line.strip()))

    @property
    def now(self):
        return self.lines[self.place] if self.place < len(self.lines) else (None, -1, "")


def _error(line, text):
    return ValueError(f"line {line}: {text}")


def _condition(text, line):
    reader = _ProgramReader(text, line)
    return reader.whole(reader.formula)


def _terms(text, line):
    reader = _ProgramReader(text, line)
    return reader.whole(reader.several)


def _term(text, line):
    found = _terms(text, line)
    if len(found) != 1:
        raise _error(line, "there can be only one value here")
    return found[0]


def read_functions(text):
    """{name: Function} from the text of a program."""
    lines, found = _Lines(text), {}
    while lines.place < len(lines.lines):
        number, indent, line = lines.now
        head = re.fullmatch(r"def\s+(\w+)\s*\(([^)]*)\)\s*:", line)
        if not head:
            raise _error(number, "a program is made of functions, which start like \"def f(x, y):\"")
        name, inputs = head[1], [x.strip() for x in head[2].split(",") if x.strip()]
        if name in found or name in BUILT_IN or name in ("len", "item", "changed", "div", "mod", "old", "range"):
            raise _error(number, f"{name} already means something")
        if any(not _is_word(x) for x in inputs) or len(set(inputs)) < len(inputs):
            raise _error(number, "the inputs must be different names")
        f = found[name] = Function(number, name, inputs)
        lines.place += 1
        f.body = _block(lines, indent, f)
        _find_lists(f)
    if not found:
        raise ValueError("there is no function in this program")
    return found


def _block(lines, outside, owner):
    """The statements that are further to the right. owner is a Function or a Loop that gets what is said about it."""
    number, indent, _ = lines.now
    if indent <= outside:
        raise _error(number or lines.lines[-1][0], "here something must come that is further to the right")
    found = []
    while lines.now[1] >= indent:
        number, here, line = lines.now
        if here > indent:
            raise _error(number, "this is too far to the right")
        lines.place += 1
        word = _NAME.match(line)
        word = word[0] if word else ""
        rest = line[len(word):].strip()
        if word in _SPECIAL:
            allowed = ("requires", "ensures", "decreases") if isinstance(owner, Function) else ("invariant", "decreases")
            if owner is None or word not in allowed or found:
                raise _error(number, f"{word} must be at the start of a {'loop' if word == 'invariant' else 'function'}"
                                     f"{' or loop' if word == 'decreases' else ''}")
            if word == "decreases":
                owner.smaller = _term(rest, number)
            else:
                where = {"requires": "needs", "ensures": "promises", "invariant": "invariants"}[word]
                getattr(owner, where).append((number, _condition(rest, number)))
        elif word in ("if", "while", "for"):
            if not line.endswith(":"):
                raise _error(number, f"{word} needs a colon at the end")
            rest = rest[:-1].strip()
            if word == "if":
                found.append(_if(lines, number, indent, rest))
            elif word == "while":
                loop = Loop(number)
                condition = _condition(rest, number)
                found.append(("while", number, condition, _block(lines, indent, loop), loop))
            else:
                found += _for(lines, number, indent, rest)
        elif word == "return":
            found.append(("return", number, _term(rest, number) if rest else None))
        elif word == "assert":
            found.append(("assert", number, _condition(rest, number)))
        elif word in ("break", "pass") and not rest:
            if word == "break":
                found.append(("break", number))
        else:
            found.append(_setting(line, number))
    return found


def _if(lines, number, indent, condition):
    condition, then, other = _condition(condition, number), _block(lines, indent, None), []
    line, here, text = lines.now
    if here == indent and re.match(r"(elif\b.*|else\s*):$", text):
        lines.place += 1
        if text.startswith("elif"):
            other = [_if(lines, line, indent, text[4:-1])]
        else:
            other = _block(lines, indent, None)
    return "if", number, condition, then, other


def _for(lines, number, indent, text):
    """for x in range(a, b) is a while loop, where a <= x <= b and b - x gets smaller."""
    head = re.fullmatch(r"(\w+)\s+in\s+range\s*\((.*)\)", text)
    if not head or not _is_word(head[1]):
        raise _error(number, "for only goes like \"for x in range(a, b):\"")
    x, ends = ("name", head[1]), _terms(head[2], number)
    if len(ends) > 2:
        raise _error(number, "range can only have a start and an end here")
    start, end = ends if len(ends) == 2 else (("name", "0"), ends[0])
    last = "name", f"{head[1]}_end"
    loop = Loop(number, head[1])
    body = _block(lines, indent, loop)
    if head[1] in _changed(body):
        raise _error(number, f"{head[1]} can't be changed inside the loop")
    # If there is nothing to do, x is never above the end either.
    loop.invariants[:0] = [(number, ("rel", "<=", start, x)) if start[0] == "name" and start[1].isdigit() else
                           (number, ("rel", "<=", ("name", f"{head[1]}_start"), x)),
                           (number, ("or", ("rel", "<=", x, last), ("=", x, start if start[1].isdigit() else ("name", f"{head[1]}_start"))))]
    loop.smaller = loop.smaller or ("call", "-", last, x)
    first = [("set", number, [(head[1], None), (last[1], None)], [start, end])]
    if not (start[0] == "name" and start[1].isdigit()):
        first = [("set", number, [(f"{head[1]}_start", None), (last[1], None)], [start, end]),
                 ("set", number, [(head[1], None)], [("name", f"{head[1]}_start")])]
    step = "set", number, [(head[1], None)], [("call", "+", x, ("name", "1"))]
    return [*first, ("while", number, ("rel", "<", x, last), [*body, step], loop)]


def _setting(line, number):
    parts = re.match(r"([^=<>!+\-*]*)(\+|-|\*)?=(?!=)(.*)$", line)
    if not parts:
        raise _error(number, f"{line!r} isn't a statement that works here")
    targets = []
    for t in _terms(parts[1], number):
        if t[0] == "name" and _is_word(t[1]):
            targets.append((t[1], None))
        elif t[0] == "call" and t[1] == "item" and t[2][0] == "name":
            targets.append((t[2][1], t[3]))
        else:
            raise _error(number, f"{shown(t)} can't get a value")
    values = _terms(parts[3], number)
    if parts[2]:
        if len(targets) > 1 or len(values) > 1:
            raise _error(number, f"{parts[2]}= works with one value only")
        name, index = targets[0]
        before = ("name", name) if index is None else ("call", "item", ("name", name), index)
        values = [("call", parts[2], before, values[0])]
    if len(values) != len(targets):
        raise _error(number, f"{len(targets)} names can't get {len(values)} values")
    whole = {name for name, index in targets if index is None}
    if len({name for name, _ in targets}) < len(targets) and whole:
        raise _error(number, "each name can only get one value at a time")
    if any(index is not None and _names_of_term(index) & whole for _, index in targets):
        raise _error(number, "a place in a list can't depend on a name that gets a value in the same line")
    return "set", number, targets, values


def _changed(body):
    """The names that get a value somewhere in some statements."""
    found = set()
    for s in body:
        if s[0] == "set":
            found |= {name for name, _ in s[2]}
        elif s[0] == "if":
            found |= _changed(s[3]) | _changed(s[4])
        elif s[0] == "while":
            found |= _changed(s[3])
    return found


def _replaced(body):
    """Those that get a whole new value, and not only other items."""
    found = set()
    for s in body:
        if s[0] == "set":
            found |= {name for name, index in s[2] if index is None}
        elif s[0] == "if":
            found |= _replaced(s[3]) | _replaced(s[4])
        elif s[0] == "while":
            found |= _replaced(s[3])
    return found


def _every(body):
    """All terms and formulas in some statements."""
    for s in body:
        if s[0] == "set":
            yield from s[3]
            for name, index in s[2]:
                if index is not None:
                    yield "call", "item", ("name", name), index
        elif s[0] == "if":
            yield s[2]
            yield from _every(s[3])
            yield from _every(s[4])
        elif s[0] == "while":
            yield s[2]
            yield from (tree for _, tree in s[4].invariants)
            yield from _every(s[3])
        elif s[0] in ("return", "assert") and s[2] is not None:
            yield s[2]


def _find_lists(f):
    """Find out which names of a function are lists."""
    trees = [*(tree for _, tree in f.needs + f.promises), *_every(f.body)]
    for tree in trees:
        for call in _calls(tree):
            if call[1] in ("item", "len", "sum"):
                inner = call[2]
                while inner[0] == "call" and inner[1] == "old":
                    inner = inner[2]
                if inner[0] == "name":
                    f.lists.add(inner[1])
    more = True
    while more:                                       # b = a makes b a list too
        more = False

        def look(body):
            nonlocal more
            for s in body:
                if s[0] == "set":
                    for (name, index), value in zip(s[2], s[3]):
                        if index is None and value[0] == "name":
                            one = {name, value[1]}
                            if one & f.lists and not one <= f.lists:
                                f.lists |= one
                                more = True
                elif s[0] == "if":
                    look(s[3])
                    look(s[4])
                elif s[0] == "while":
                    look(s[3])
        look(f.body)


# ---------------------------------------------------------------------------
# Running, and finding out if a formula is true for some values
# ---------------------------------------------------------------------------

def value_of(t, values):
    """A term as an int or tuple, or None if it isn't known. values also has ("old", name) for the values at the start."""
    if t[0] == "name":
        return int(t[1]) if t[1].isdigit() else values.get(t[1])
    name = t[1]
    if name == "old":
        return value_of(t[2], {**values, **{x[1]: v for x, v in values.items() if isinstance(x, tuple)}})
    parts = [value_of(part, values) for part in t[2:]]
    if None in parts:
        return None
    try:
        if name == "item":
            a, i = parts
            return a[i] if 0 <= i < len(a) else None
        if name == "len":
            return len(parts[0])
        if name == "-" and len(parts) == 1:
            return -parts[0]
        if name in ("div", "mod"):
            return (parts[0] // parts[1] if name == "div" else parts[0] % parts[1]) if parts[1] else None
        if name == "+":
            return parts[0] + parts[1]
        if name == "-":
            return parts[0] - parts[1]
        if name == "*":
            return parts[0] * parts[1]
        if name == "^":
            return _power(*parts)
        return BUILT_IN[name][1](*parts) if name in BUILT_IN else None
    except TypeError:                                 # a list where a number should be
        return None


def is_true(tree, values, most=9):
    """Is a formula true for these values? None if that isn't known. "for all" only looks at small numbers, so it can say no but not yes."""
    op = tree[0]
    if op in ("true", "false"):
        return op == "true"
    if op == "not":
        found = is_true(tree[1], values, most)
        return None if found is None else not found
    if op in ("and", "or"):
        unknown = False
        for part in tree[1:]:
            found = is_true(part, values, most)
            if found is (op == "or"):
                return found
            unknown |= found is None
        return None if unknown else op == "and"
    if op == "->":
        return is_true(("or", ("not", tree[1]), tree[2]), values, most)
    if op in ("<->", "xor"):
        found = [is_true(part, values, most) for part in tree[1:]]
        if None in found:
            return None
        result = found[0]
        for other in found[1:]:
            result = (result == other) if op == "<->" else (result != other)
        return result
    if op in ("forall", "exists"):
        sizes = [len(v) if isinstance(v, tuple) else abs(v) for v in values.values() if v is not None]
        near = range(-1, min(max(sizes, default=0), most) + 2)
        if any(is_true(tree[3], {**values, tree[1]: k}, most) is (op == "exists") for k in near):
            return op == "exists"
        return None
    if op not in ("=", "rel"):
        return None
    parts = [value_of(t, values) for t in tree[1 if op == "=" else 2:]]
    if None in parts:
        return None
    if op == "=":
        return parts[0] == parts[1]
    if tree[1] not in ("<", "<=", ">", ">=") or any(isinstance(v, tuple) for v in parts):
        return None
    a, b = parts
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[tree[1]]


class Runner:
    """Runs a function. watch(loop, values) is called whenever a loop looks if it goes on. With checks, everything that is said is checked."""

    def __init__(self, functions, checks=False, watch=None, most=_MOST_STEPS):
        self.functions, self.checks, self.watch, self.left = functions, checks, watch, most

    def call(self, name, inputs, line=None, depth=0):
        f = self.functions[name]
        if depth > 200:
            raise TooLong
        values = dict(zip(f.inputs, inputs))
        values.update({("old", x): v for x, v in list(values.items())})
        if self.checks:
            for number, tree in f.needs:
                if is_true(tree, values) is False:
                    raise Broken(line or number, f"{shown(tree)} doesn't hold when {name} is called" if line else f"{shown(tree)} doesn't hold")
        self.depth = depth
        how, result = self.block(f.body, values)
        if self.checks:
            if how == "return" and result is not None:
                values["result"] = result
            for number, tree in f.promises:
                if is_true(tree, values) is False:
                    raise Broken(number, f"{shown(tree)} doesn't hold at the end")
        return result

    def number(self, t, values, line):
        """The value of a term, with an error if there is none."""
        if t[0] == "name":
            if t[1].isdigit():
                return int(t[1])
            if t[1] not in values:
                raise Broken(line, f"{t[1]} has no value yet")
            return values[t[1]]
        parts = [self.number(part, values, line) for part in t[2:]]
        name = t[1]
        if name in self.functions:
            depth = self.depth
            found = self.call(name, parts, line, depth + 1)
            self.depth = depth
            if found is None:
                raise Broken(line, f"{name} gives nothing back")
            return found
        if name == "item" and not 0 <= parts[1] < len(parts[0]):
            raise Broken(line, f"{shown(t)} isn't there, because {shown(t[3])} is {parts[1]} and there are {len(parts[0])}")
        if name in ("div", "mod") and not parts[1]:
            raise Broken(line, f"{shown(t)} divides by 0")
        fixed = ("call", name, *(("name", "x%d" % k) for k in range(len(parts))))
        found = value_of(fixed, {"x%d" % k: v for k, v in enumerate(parts)})
        if found is None:
            raise Broken(line, f"{shown(t)} has no value")
        return found

    def test(self, tree, values, line):
        """Is a condition of the program true? and, or stop as soon as it is clear."""
        op = tree[0]
        if op == "not":
            return not self.test(tree[1], values, line)
        if op in ("and", "or"):
            return (all if op == "and" else any)(self.test(part, values, line) for part in tree[1:])
        if op in ("true", "false"):
            return op == "true"
        parts = [self.number(t, values, line) for t in tree[1 if op == "=" else 2:]]
        if op == "=":
            return parts[0] == parts[1]
        return {"<": parts[0] < parts[1], "<=": parts[0] <= parts[1], ">": parts[0] > parts[1], ">=": parts[0] >= parts[1]}[tree[1]]

    def block(self, body, values):
        for s in body:
            self.left -= 1
            if self.left < 0:
                raise TooLong
            kind, line = s[:2]
            if kind == "set":
                new = [self.number(t, values, line) for t in s[3]]
                places = [None if index is None else self.number(index, values, line) for _, index in s[2]]
                for (name, index), i, v in zip(s[2], places, new):
                    if index is None:
                        values[name] = v
                    else:
                        a = values.get(name, ())
                        if not 0 <= i < len(a):
                            raise Broken(line, f"{name}[{shown(index)}] isn't there, because {shown(index)} is {i} and there are {len(a)}")
                        values[name] = a[:i] + (v,) + a[i + 1:]
            elif kind == "if":
                how = self.block(s[3] if self.test(s[2], values, line) else s[4], values)
                if how[0]:
                    return how
            elif kind == "while":
                while True:
                    self.left -= 1
                    if self.left < 0:
                        raise TooLong
                    if self.watch:
                        self.watch(s[4], values)
                    if self.checks:
                        for number, tree in s[4].invariants:
                            if is_true(tree, values) is False:
                                raise Broken(number, f"the invariant {shown(tree)} doesn't always hold")
                    if not self.test(s[2], values, line):
                        break
                    how = self.block(s[3], values)
                    if how[0] == "return":
                        return how
                    if how[0] == "break":
                        break
            elif kind == "return":
                return "return", None if s[2] is None else self.number(s[2], values, line)
            elif kind == "assert":
                if is_true(s[2], values) is False:
                    raise Broken(line, f"{shown(s[2])} doesn't hold")
            else:
                return "break", None
        return None, None


# ---------------------------------------------------------------------------

def _gives_something(body):
    """Does it always come to a "return" with a value, if it ends?"""
    if not body:
        return False
    s = body[-1]
    return s[0] == "return" and s[2] is not None or s[0] == "if" and _gives_something(s[3]) and _gives_something(s[4])


def _after_loops(f):
    """In Python the x of "for x in range(n)" is n - 1 after the loop, and here it would be n. So nobody may look at it there."""
    counters = {s[4].counter for s in f.loops()} - {None}

    def look(names, line, inside):
        bad = names & counters - inside
        if bad:
            raise _error(line, f"{min(bad)} is for the loop only. Use another name outside of it")

    def go(body, inside):
        for k, s in enumerate(body):
            counter = next((t[4].counter for t in body[k + 1:k + 3] if t[0] == "while" and t[1] == s[1]), None) if s[0] == "set" else \
                s[4].counter if s[0] == "while" else None
            here = inside | {counter}
            look(set().union(*(_free(("=", t, t)) if t[0] in ("name", "call") else _free(t) for t in _every([s]))) if s[0] not in ("if", "while") else
                 _free(s[2]), s[1], here)
            if s[0] == "set":
                look({name for name, _ in s[2]}, s[1], here)
            elif s[0] == "if":
                go(s[3], inside)
                go(s[4], inside)
            elif s[0] == "while":
                for line, tree in s[4].invariants:
                    look(_free(tree), line, here)
                go(s[3], here)
    go(f.body, set())
    for line, tree in f.promises:
        look(_free(tree), line, set())


def _check_names(functions, theory):
    """Look for names and functions that mean nothing."""
    given = {} if theory is None else {(sign, count) for kind, sign, count in _signs_of(theory) if kind == "function"}
    for f in functions.values():
        inside = _changed(f.body) | set(f.inputs)

        def check(tree, line, program, names):
            for call in _calls(tree):
                name, count = call[1], len(call) - 2
                if name in functions:
                    if not program:
                        raise _error(line, f"{name} is a part of the program, so it can't be used to say what should hold")
                    if not _gives_something(functions[name].body):
                        raise _error(line, f"{name} may come to its end without a \"return\" with a value")
                    if count != len(functions[name].inputs):
                        raise _error(line, f"{name} needs {len(functions[name].inputs)} inputs")
                elif name == "old" and not program:
                    if call[2][0] != "name" or call[2][1] not in f.inputs:
                        raise _error(line, "old is for one of the inputs, as in old(x)")
                elif name in BUILT_IN:
                    if BUILT_IN[name][0] and program:
                        raise _error(line, f"{name} is only for what should hold, and not for the program itself")
                elif name not in ("item", "len", "div", "mod", "+", "-", "*", "^") and (program or (name, count) not in given):
                    raise _error(line, f"{name} isn't known")
            free = _names_of_term(tree) if tree[0] in ("name", "call") else _free(tree)
            unknown = sorted(free - names)
            if unknown:
                raise _error(line, f"{unknown[0]} isn't known")
            if program and tree[0] in ("forall", "exists", "exists!"):
                raise _error(line, "a condition of the program can't have \"for all\" or \"there exists\"")
            if tree[0] == "rel" and tree[1] not in ("<", "<=", ">", ">=") and (program or theory is None):
                raise _error(line, f"{tree[1]} isn't a condition")

        def go(body, loops):
            for s in body:
                if s[0] == "set":
                    for t in s[3] + [index for _, index in s[2] if index is not None]:
                        check(t, s[1], True, inside)
                elif s[0] == "if":
                    check(s[2], s[1], True, inside)
                    go(s[3], loops)
                    go(s[4], loops)
                elif s[0] == "while":
                    check(s[2], s[1], True, inside)
                    if any(call[1] in functions for call in _calls(s[2])):
                        raise _error(s[1], "the condition of a loop can't call a function of the program. Do that before it")
                    for line, tree in s[4].invariants:
                        check(tree, line, False, inside)
                    if s[4].smaller:
                        check(s[4].smaller, s[1], False, inside)
                    go(s[3], loops + 1)
                elif s[0] == "return" and s[2] is not None:
                    check(s[2], s[1], True, inside)
                elif s[0] == "assert":
                    check(s[2], s[1], False, inside)
                elif s[0] == "break" and not loops:
                    raise _error(s[1], "break must be inside a loop")
        for line, tree in f.needs:
            check(tree, line, False, set(f.inputs))
        for line, tree in f.promises:
            check(tree, line, False, inside | {"result"})
        if f.smaller:
            check(f.smaller, f.line, False, set(f.inputs))
        go(f.body, 0)
        _after_loops(f)


def _signs_of(theory):
    from ..proof_system.theories import _signs
    return set().union(*(_signs(t._tree) for t in theory._entries.values()))


class Program:
    """A small program about whole numbers and lists of them, to run it or to prove that it is right.

    Parameters
    ----------
    text : str
        One or more functions, written like Python. The last one is the main one. What should hold is in lines of its own:

        ======================  ======================================================================================
        ``requires x > 0``      what the function needs from its inputs
        ``ensures result > x``  what holds at the end. ``result`` is what it gives back, and ``old(x)`` is the x at the start
        ``invariant i <= n``    what holds each time a loop looks if it goes on. ashmath finds many of these by itself
        ``decreases n - i``     what gets smaller each time but never below 0, so that the loop or function must end
        ``assert x = y``        what holds here
        ======================  ======================================================================================

        The program can have ``=``, ``+=``, ``if``, ``elif``, ``else``, ``while``, ``for x in range(a, b)``, ``break``, ``return`` and
        calls of its own functions, with ``+ - * // %``, ``a[i]``, ``len(a)``, ``abs``, ``max`` and ``min``. What should hold can also have "for all",
        "there exists" and gcd(x, y), factorial(n), fibonacci(n), power(x, n) and sum(a, n), which is the sum of the first n items.
    theory : Theory, optional
        A theory that goes on from ``Theory.integers()``, with more functions and theorems for what should hold.

    Raises
    ------
    ValueError
        If something in the text doesn't work. The message has the number of the line.

    See Also
    --------
    Verification : What verify gives.
    Theory.integers : The theory where the proofs are made.
    TransitionSystem : Checks systems with a limited number of states, also if several things happen at once.

    Notes
    -----
    Numbers have no largest one, as in Python. ``a[i]`` needs ``0 <= i < len(a)``. Lists are
    copied where Python would share them: ``b = a`` and a call of a function make a copy, so a change in one is never seen in the other.

    Examples
    --------
    >>> P = Program('''
    ... def divide(a, b):
    ...     requires a >= 0 and b > 0
    ...     ensures old(a) = b*q + result and 0 <= result < b
    ...     q = 0
    ...     while a >= b:
    ...         a = a - b
    ...         q = q + 1
    ...     return a
    ... ''')
    >>> P(17, 5)
    2
    >>> print(P.verify())
    divide is right, and always ends
    Found for the loop in line 6:
        invariant q*b + a = old(a)
        invariant 0 <= a
        decreases a - b

    Without ``old`` the promise is wrong, because a isn't what it was at the start anymore:

    >>> print(Program(P.text.replace("old(a)", "a")).verify())
    divide is wrong: line 4: a = b*q + result and 0 <= result < b doesn't hold at the end, for a = 1, b = 1
    """

    __slots__ = {"text": "The program as it was written.", "name": "The name of the main function.", "theory": "The theory for what should hold.",
                 "_functions": ""}

    def __init__(self, text, theory=None):
        self.text, self.theory = text, theory
        if theory is not None and theory._numbers != "integers":
            raise ValueError("the theory must go on from Theory.integers()")
        self._functions = read_functions(text)
        _check_names(self._functions, theory)
        self.name = list(self._functions)[-1]

    @property
    def functions(self):
        """The names of its functions."""
        return tuple(self._functions)

    def __call__(self, *inputs):
        """Run the main function. Inputs are whole numbers and lists of them. An ArithmeticError if it doesn't work or doesn't seem to end."""
        f = self._functions[self.name]
        if len(inputs) != len(f.inputs):
            raise TypeError(f"{self.name} needs {len(f.inputs)} inputs")
        given = []
        for name, v in zip(f.inputs, inputs):
            if name in f.lists:
                v = tuple(v)
            if any(isinstance(x, bool) or not isinstance(x, int) for x in (v if isinstance(v, tuple) else [v])):
                raise TypeError(f"{name} must be {'a list of whole numbers' if name in f.lists else 'a whole number'}")
            given.append(v)
        try:
            found = Runner(self._functions, True, most=10**7).call(self.name, given)
        except Broken as error:
            raise ArithmeticError(str(error)) from None
        except TooLong:
            raise ArithmeticError("this takes too many steps") from None
        return list(found) if isinstance(found, tuple) else found

    def verify(self, find=True, seconds=60):
        """Try to prove that every function does what it promises, for all inputs, and that it ends. Gives a `Verification`.

        With find it also looks for invariants, besides those that are written there. It stops looking after about so many seconds."""
        from .verifying import verify
        return verify(self, find, seconds)

    def __str__(self):
        return self.text.strip("\n")

    def __repr__(self):
        names = [f"{f.name}({', '.join(f.inputs)})" for f in self._functions.values()]
        return f"<Program {', '.join(names)}>"
