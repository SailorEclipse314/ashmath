"""Small programs whose types are found without any help."""

import operator
import re

from ..computability_theory.lambda_calculus import _run
from .values import TypingError

__all__ = ["TypedProgram"]

# A program is ("name", x), ("value", v), ("lam", x, body), ("app", f, a), ("let", x, a, body), ("rec", x, a, body), ("if", a, b, c),
# ("pair", a, b), ("list", [parts]), ("both", a, b) or ("either", a, b). The last two don't look at b if a says enough.
#
# A type is a _Unknown, or (name, parts...): ("Int",), ("Bool",), ("List", a), ("*", a, b), ("->", a, b), or ("any", k), which stands for
# every type in a type that was generalized.

_TOKEN = re.compile(r"\s*(->|::|==|!=|<=|>=|[^\W\d]\w*'*|\d+|\S)")
_KEYWORDS = {"let", "rec", "in", "if", "then", "else", "and", "or", "not", "true", "false"}
_LEVELS = [("or",), ("and",), ("==", "!=", "<=", ">=", "<", ">"), ("::",), ("+", "-"), ("*", "/", "%")]

INT, BOOL = ("Int",), ("Bool",)


class _Unknown:
    """A type that isn't known yet. depth is how many "let" there were around the place that needs it."""

    __slots__ = ("found", "depth")

    def __init__(self, depth):
        self.found, self.depth = None, depth


def _arrows(*types):
    result = types[-1]
    for t in types[-2::-1]:
        result = ("->", t, result)
    return result


A, B = ("any", 0), ("any", 1)


def _list_part(which):
    def part(some):
        if not some:
            raise ValueError(f"an empty list has no {which}")
        return some[0] if which == "head" else some[1:]
    return part


def _divided(rule):
    def work(a, b):
        if not b:
            raise ValueError("this divides by 0")
        return rule(a, b)
    return work


def _same(a, b):
    if isinstance(a, _Function):
        raise ValueError("functions can't be compared")
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


# The type, how many inputs, and what it does.
_KNOWN = {
    "+": (_arrows(INT, INT, INT), 2, operator.add), "-": (_arrows(INT, INT, INT), 2, operator.sub),
    "*": (_arrows(INT, INT, INT), 2, operator.mul), "/": (_arrows(INT, INT, INT), 2, _divided(operator.floordiv)),
    "%": (_arrows(INT, INT, INT), 2, _divided(operator.mod)), "<": (_arrows(INT, INT, BOOL), 2, operator.lt),
    "<=": (_arrows(INT, INT, BOOL), 2, operator.le), ">": (_arrows(INT, INT, BOOL), 2, operator.gt),
    ">=": (_arrows(INT, INT, BOOL), 2, operator.ge), "==": (_arrows(A, A, BOOL), 2, _same),
    "!=": (_arrows(A, A, BOOL), 2, lambda a, b: not _same(a, b)), "not": (_arrows(BOOL, BOOL), 1, operator.not_),
    "::": (_arrows(A, ("List", A), ("List", A)), 2, lambda x, some: [x] + some),
    "first": (_arrows(("*", A, B), A), 1, operator.itemgetter(0)), "second": (_arrows(("*", A, B), B), 1, operator.itemgetter(1)),
    "head": (_arrows(("List", A), A), 1, _list_part("head")), "tail": (_arrows(("List", A), ("List", A)), 1, _list_part("tail")),
    "is_empty": (_arrows(("List", A), BOOL), 1, operator.not_)}


class _Function:

    __slots__ = ("name", "body", "around")

    def __init__(self, name, body, around):
        self.name, self.body, self.around = name, body, around


class _Known(_Function):
    """A function from the start that waits for more inputs."""

    __slots__ = ("left", "work", "inputs")

    def __init__(self, left, work, inputs=()):
        self.left, self.work, self.inputs = left, work, inputs


class TypedProgram:
    r"""A program in a small language, where the type of everything is found from how it is used.

    Parameters
    ----------
    text : str
        The program. It can use

        ==============================  =======================================================================
        ``\x y. a``                     a function
        ``f x y``                       a function with its inputs
        ``let x = a in b``              b, where x stands for a. Also ``let f x y = a in b``
        ``let rec f x = a in b``        the same where a can use f itself
        ``if a then b else c``
        ``(a, b)``                      a pair, with ``first`` and ``second``
        ``[a, b, c]``, ``a :: rest``    a list, with ``head``, ``tail`` and ``is_empty``
        ``+ - * / %``                   for whole numbers, where / rounds down
        ``== != < <= > >=``
        ``true false and or not``
        ==============================  =======================================================================

    Raises
    ------
    TypingError
        If the text can't be read.

    See Also
    --------
    TypeTheory : Types that can say anything, but have to be written down.
    LambdaTerm : Only functions. Its type() is the same method for them.

    Notes
    -----
    The type that is found is the most general one: every other type of the program comes from it by putting types in place of a, b and so on
    (Hindley and Milner). What has a name from ``let`` can be used with several types in the same program. An input of a function can't.

    A program with a type never goes wrong by using a number as a function or the like. It can still run forever, divide by 0, or ask for the
    head of an empty list.

    Examples
    --------
    >>> TypedProgram(r"\f g x. f (g x)").type()
    '(a -> b) -> (c -> a) -> c -> b'
    >>> p = TypedProgram('''
    ...     let rec map f some = if is_empty some then [] else f (head some) :: map f (tail some) in
    ...     (map (\\x. x*x) [1, 2, 3], map not [true, false])''')
    >>> p.type(), p.value()
    ('List Int * List Bool', ([1, 4, 9], [False, True]))
    >>> TypedProgram(r"\x. x x").type()
    Traceback (most recent call last):
    ...
    ashmath.type_theory.values.TypingError: in x x, the input has the type a, but a -> b is needed. That type would have to be a part of itself
    """

    __slots__ = {"text": "The text of the program.", "_tree": ""}

    def __init__(self, text):
        if not isinstance(text, str):
            raise TypeError(f"a program is a text, not {type(text).__name__}")
        self.text, self._tree = text, _read(text)

    def type(self):
        """The most general type, as a text. If there is none, this raises a TypingError that says where it goes wrong."""
        try:
            return _type_text(_find(self._tree, {}, 0), {})
        except RecursionError:
            raise TypingError("the program is too deep") from None

    def value(self, steps=1_000_000):
        """What the program gives: an int, a bool, a tuple for a pair, a list, or a text for a function. It is only run if it has a type. After
        so many steps this raises a ValueError."""
        self.type()
        return _shown(_run(_work(self._tree, {}, [steps])))

    def __repr__(self):
        return f"TypedProgram({self.text!r})"

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, TypedProgram) else NotImplemented

    def __hash__(self):
        return hash(_write(self._tree))


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

def _open(t):
    while isinstance(t, _Unknown) and t.found is not None:
        t = t.found
    return t


def _has(t, unknown):
    """Is it inside of the type? Also, all that is unknown in the type now belongs as far outside as this one."""
    t = _open(t)
    if isinstance(t, _Unknown):
        if t is unknown:
            return True
        t.depth = min(t.depth, unknown.depth)
        return False
    return any([_has(part, unknown) for part in t[1:]])


class _Endless(Exception):
    pass


def _same_type(a, b):
    a, b = _open(a), _open(b)
    if a is b:
        return True
    if isinstance(a, _Unknown) or isinstance(b, _Unknown):
        a, b = (a, b) if isinstance(a, _Unknown) else (b, a)
        if _has(b, a):
            raise _Endless
        a.found = b
        return True
    return a[0] == b[0] and all(_same_type(x, y) for x, y in zip(a[1:], b[1:]))


def _need(found, wanted, where):
    try:
        ok, why = _same_type(found, wanted), ""
    except _Endless:
        ok, why = False, ". That type would have to be a part of itself"
    if not ok:
        names = {}
        found = _type_text(found, names)
        raise TypingError(f"in {where()} has the type {found}, but {_type_text(wanted, names)} is needed{why}")


def _for_all(t, depth, names):
    """The type with ("any", k) for each thing in it that nothing outside depends on."""
    t = _open(t)
    if isinstance(t, _Unknown):
        return names.setdefault(t, ("any", len(names))) if t.depth > depth else t
    return (t[0], *(_for_all(part, depth, names) for part in t[1:]))


def _one_of(t, depth, new):
    """The type with something new in place of each ("any", k)."""
    t = _open(t)
    if isinstance(t, _Unknown):
        return t
    if t[0] == "any":
        return new.setdefault(t[1], _Unknown(depth))
    return (t[0], *(_one_of(part, depth, new) for part in t[1:]))


def _find(tree, around, depth):
    """The type of a part of the program. around has the types of the names."""
    kind = tree[0]
    if kind == "value":
        return BOOL if isinstance(tree[1], bool) else INT
    if kind == "name":
        name = tree[1]
        if name in around:
            return _one_of(around[name], depth, {})
        if name in _KNOWN:
            return _one_of(_KNOWN[name][0], depth, {})
        raise TypingError(f"there is nothing with the name {name}")
    if kind == "lam":
        a = _Unknown(depth)
        return ("->", a, _find(tree[2], {**around, tree[1]: a}, depth))
    if kind == "app":
        f, a = _find(tree[1], around, depth), _open(_find(tree[2], around, depth))
        f = _open(f)
        if isinstance(f, _Unknown):
            b = _Unknown(f.depth)
            _need(f, ("->", a, b), lambda: f"{_write(tree)}, the input")
            return b
        if f[0] != "->":
            raise TypingError(f"in {_write(tree)}, {_write(tree[1])} has the type {_type_text(f, {})}, so it isn't a function")
        _need(a, f[1], lambda: f"{_write(tree)}, {_write(tree[2])}")
        return f[2]
    if kind in ("let", "rec"):
        _, name, a, body = tree
        inside = around
        if kind == "rec":
            own = _Unknown(depth + 1)
            inside = {**around, name: own}
        found = _find(a, inside, depth + 1)
        if kind == "rec":
            _need(found, own, lambda: f"the definition of {name}, what it is")
        return _find(body, {**around, name: _for_all(found, depth, {})}, depth)
    if kind == "if":
        _need(_find(tree[1], around, depth), BOOL, lambda: f"{_write(tree)}, {_write(tree[1])}")
        a = _find(tree[2], around, depth)
        _need(_find(tree[3], around, depth), a, lambda: f"{_write(tree)}, {_write(tree[3])}")
        return a
    if kind == "pair":
        return ("*", _find(tree[1], around, depth), _find(tree[2], around, depth))
    if kind == "list":
        a = _Unknown(depth)
        for part in tree[1]:
            _need(_find(part, around, depth), a, lambda: f"{_write(tree)}, {_write(part)}")
        return ("List", a)
    for part in tree[1:]:
        _need(_find(part, around, depth), BOOL, lambda: f"{_write(tree)}, {_write(part)}")
    return BOOL


def _type_text(t, names, strength=0):
    t = _open(t)
    if isinstance(t, _Unknown):
        k = names.setdefault(t, len(names))
        return "abcdefghijklmnopqrstuvwxyz"[k % 26] + (str(k // 26) if k > 25 else "")
    if len(t) == 1:
        return t[0]
    if t[0] == "List":
        text, own = f"List {_type_text(t[1], names, 3)}", 2
    else:
        own = 1 if t[0] == "*" else 0
        text = f"{_type_text(t[1], names, own + 1)} {t[0]} {_type_text(t[2], names, own)}"
    return f"({text})" if own < strength else text


# ---------------------------------------------------------------------------
# Running. These are generators that yield the work they wait for, so that Python's own limit for calls doesn't matter.
# ---------------------------------------------------------------------------

def _work(tree, around, left):
    while True:
        left[0] -= 1
        if left[0] < 0:
            raise ValueError("the program didn't end in so many steps")
        kind = tree[0]
        if kind == "value":
            return tree[1]
        if kind == "name":
            if tree[1] in around:
                return around[tree[1]]
            _, count, work = _KNOWN[tree[1]]
            return _Known(count, work)
        if kind == "lam":
            return _Function(tree[1], tree[2], around)
        if kind == "pair":
            return (yield _work(tree[1], around, left)), (yield _work(tree[2], around, left))
        if kind == "list":
            found = []
            for part in tree[1]:
                found.append((yield _work(part, around, left)))
            return found
        if kind == "if":
            tree = tree[2] if (yield _work(tree[1], around, left)) else tree[3]
        elif kind in ("both", "either"):
            if (yield _work(tree[1], around, left)) != (kind == "both"):
                return kind == "either"
            tree = tree[2]
        elif kind in ("let", "rec"):
            _, name, a, body = tree
            if kind == "rec":
                around = dict(around)              # the function finds itself in here
                around[name] = yield _work(a, around, left)
            else:
                around = {**around, name: (yield _work(a, around, left))}
            tree = body
        else:
            f = yield _work(tree[1], around, left)
            x = yield _work(tree[2], around, left)
            if isinstance(f, _Known):
                inputs = f.inputs + (x,)
                return f.work(*inputs) if f.left == 1 else _Known(f.left - 1, f.work, inputs)
            tree, around = f.body, {**f.around, f.name: x}


def _shown(value):
    if isinstance(value, _Function):
        return "a function" if isinstance(value, _Known) else _write(("lam", value.name, value.body))
    if isinstance(value, tuple):
        return tuple(map(_shown, value))
    return list(map(_shown, value)) if isinstance(value, list) else value


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _read(text):
    tokens, end = [], 0
    text = text.replace("λ", "\\")
    while text[end:].strip():
        found = _TOKEN.match(text, end)
        tokens.append(found[1])
        end = found.end()
    tokens.append("")
    place = 0

    def problem():
        return TypingError(f"didn't expect {tokens[place]!r} in the program" if tokens[place] else "the program ends too early")

    def need(token):
        nonlocal place
        if tokens[place] != token:
            raise problem()
        place += 1

    def is_name():
        token = tokens[place]
        return token[:1] not in ("", "'") and (token[0].isalpha() or token[0] == "_") and token not in _KEYWORDS

    def names():
        nonlocal place
        found = []
        while is_name():
            found.append(tokens[place])
            place += 1
        return found

    def functions(inputs, body):
        for name in inputs[::-1]:
            body = ("lam", name, body)
        return body

    def whole():
        nonlocal place
        token = tokens[place]
        if token == "\\":
            place += 1
            inputs = names()
            if not inputs:
                raise problem()
            need(".")
            return functions(inputs, whole())
        if token == "let":
            place += 1
            kind = "rec" if tokens[place] == "rec" else "let"
            place += kind == "rec"
            own = names()
            if not own or kind == "rec" and len(own) == 1 and tokens[place + 1] != "\\":
                raise TypingError("let rec is only for functions, such as let rec f x = ... in ...") if own else problem()
            need("=")
            a = functions(own[1:], whole())
            need("in")
            return (kind, own[0], a, whole())
        if token == "if":
            place += 1
            a = whole()
            need("then")
            b = whole()
            need("else")
            return ("if", a, b, whole())
        return level(0)

    def level(k):
        nonlocal place
        if k == len(_LEVELS):
            return applied()
        a = level(k + 1)
        while tokens[place] in _LEVELS[k]:
            sign = tokens[place]
            place += 1
            if tokens[place] in ("\\", "if", "let"):
                b = whole()
            else:
                b = level(k if sign == "::" else k + 1)
            a = ({"and": "both", "or": "either"}[sign], a, b) if sign in ("and", "or") else ("app", ("app", ("name", sign), a), b)
        return a

    def applied():
        nonlocal place
        if tokens[place] == "not":
            f = ("name", "not")
            place += 1
            if starts():
                return ("app", f, applied())
            return f
        if tokens[place] == "-" and tokens[place + 1].isdigit():
            place += 2
            return ("value", -int(tokens[place - 1]))
        if not starts():
            raise problem()
        f = single()
        while starts() or tokens[place] in ("\\", "not"):
            if tokens[place] == "not":                             # as an input it is a function like others
                place += 1
                f = ("app", f, ("name", "not"))
            else:
                f = ("app", f, single() if tokens[place] != "\\" else whole())
        return f

    def starts():
        return is_name() or tokens[place] in ("(", "[", "true", "false") or tokens[place].isdigit()

    def single():
        nonlocal place
        token = tokens[place]
        if is_name():
            place += 1
            return ("name", token)
        if token in ("(", "["):
            place += 1
            parts, close = [], {"(": ")", "[": "]"}[token]
            if tokens[place] == "not" and tokens[place + 1] == close:
                parts.append(("name", "not"))
                place += 1
            while tokens[place] != close:
                parts.append(whole())
                if tokens[place] != ",":
                    break
                place += 1
            need(close)
            if token == "[":
                return ("list", tuple(parts))
            if not parts:
                raise TypingError("there is nothing between the brackets")
            tree = parts.pop()                     # (a, b, c) is (a, (b, c))
            while parts:
                tree = ("pair", parts.pop(), tree)
            return tree
        place += 1
        return ("value", int(token)) if token.isdigit() else ("value", token == "true")
    try:
        tree = whole()
    except RecursionError:
        raise TypingError("the program has too many brackets inside each other") from None
    if tokens[place]:
        raise problem()
    return tree


def _write(tree, strength=0):
    """strength is 0 for anything, then one more for each kind of sign, 7 for a function and 8 for its input."""
    kind, own = tree[0], 9
    if kind == "name":
        text = tree[1] if tree[1][0].isalpha() or tree[1][0] == "_" else f"(\\x y. x {tree[1]} y)"
        own = 7 if text == "not" else 9
    elif kind == "value":
        text, own = str(tree[1]).lower(), 9 if tree[1] >= 0 else 7
    elif kind == "lam":
        inputs, own = [], 0
        while tree[0] == "lam":
            inputs.append(tree[1])
            tree = tree[2]
        text = f"\\{' '.join(inputs)}. {_write(tree)}"
    elif kind == "app":
        f, b = tree[1:]
        k = next((k for k, signs in enumerate(_LEVELS) if f[0] == "app" and f[1][0] == "name" and f[1][1] in signs), None)
        if k is None:
            text, own = f"{_write(f, 0 if f == ('name', 'not') else 7)} {_write(b, 8)}", 7
        else:
            own, right = k + 1, f[1][1] == "::"
            text = f"{_write(f[2], own + right)} {f[1][1]} {_write(b, own + (not right))}"
    elif kind in ("both", "either"):
        own = 1 if kind == "either" else 2
        text = f"{_write(tree[1], own)} {'or' if kind == 'either' else 'and'} {_write(tree[2], own + 1)}"
    elif kind == "if":
        text, own = f"if {_write(tree[1])} then {_write(tree[2])} else {_write(tree[3])}", 0
    elif kind == "pair":
        text = f"({_write(tree[1])}, {_write(tree[2])})"
    elif kind == "list":
        text = f"[{', '.join(map(_write, tree[1]))}]"
    else:
        text, own = f"let {'rec ' if kind == 'rec' else ''}{tree[1]} = {_write(tree[2])} in {_write(tree[3])}", 0
    return f"({text})" if own < strength else text
