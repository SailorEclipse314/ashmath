"""Terms of higher-order logic, where functions and sets can be inputs, and "for all" can be about them."""

import re
from itertools import count

from ..type_theory.system_f import _Name
from ..type_theory.values import TypingError

__all__ = ["HigherOrderTerm"]

# ---------------------------------------------------------------------------
# A type is a text such as "o" for statements or "i" for things, or (a, b) for functions from a to b.
#
# A term is ("bound", k) for the variable of the k-th λ around it, ("const", name, type), ("lam", name, type, body), ("app", f, x), or
# ("meta", m) for something that is looked for (see unification.py). The names in "lam" are only for the text, and all count as equal.
# "and", "forall" and so on are constants like any other, and "forall x. P x" is "forall" with the function P as its input. "<->" is "=" for statements.
# ---------------------------------------------------------------------------

_OO = ("o", ("o", "o"))
_SIGNS = {"true": "o", "false": "o", "not": ("o", "o"), "and": _OO, "or": _OO, "->": _OO}
_LOGIC = {*_SIGNS, "=", "forall", "exists"}
TRUE, FALSE, NOT = (("const", name, _SIGNS[name]) for name in ("true", "false", "not"))

_TOKEN = re.compile(r"\s*(<->|<=>|->|=>|!=|&&|\|\||\?\w+|[^\W\dλ][^\Wλ]*'*|\S)")
_WORDS = {"~": "not", "!": "not", "¬": "not", "&": "and", "&&": "and", "∧": "and", "|": "or", "||": "or", "∨": "or",
          "=>": "->", "→": "->", "⇒": "->", "implies": "->", "<=>": "<->", "↔": "<->", "⇔": "<->", "iff": "<->", "True": "true",
          "False": "false", "⊤": "true", "⊥": "false", "∀": "forall", "∃": "exists", "∈": "in", "≠": "!=", "λ": "\\"}
_KEYWORDS = {"not", "and", "or", "true", "false", "in", "forall", "exists"}
_SYMBOLS = {"not": "¬", "and": "∧", "or": "∨", "->": "→", "<->": "↔", "true": "⊤", "false": "⊥", "forall": "∀", "exists": "∃", "!=": "≠",
            "\\": "λ"}


def _negated(t):
    return ("app", NOT, t)


def _joined(sign, a, b):
    return ("app", ("app", ("const", sign, _SIGNS[sign]), a), b)


def _equal(a, b, type):
    return ("app", ("app", ("const", "=", (type, (type, "o"))), a), b)


def _quantified(sign, name, type, body):
    return ("app", ("const", sign, ((type, "o"), "o")), ("lam", _Name(name), type, body))


def _split(t):
    """The head of a term and its inputs."""
    inputs = []
    while t[0] == "app":
        inputs.append(t[2])
        t = t[1]
    return t, inputs[::-1]


def _with(f, inputs):
    for x in inputs:
        f = ("app", f, x)
    return f


# ---------------------------------------------------------------------------
# Working terms out
# ---------------------------------------------------------------------------

def _moved(t, by, k=0):
    """The same at a place with so many more λ around it."""
    op = t[0]
    if op == "bound":
        return ("bound", t[1] + by) if t[1] >= k else t
    if op == "lam":
        return (op, t[1], t[2], _moved(t[3], by, k + 1))
    return (op, _moved(t[1], by, k), _moved(t[2], by, k)) if op == "app" else t


def _put(t, x, k=0):
    """x in the place of variable k, whose λ goes away."""
    op = t[0]
    if op == "bound":
        return _moved(x, k) if t[1] == k else ("bound", t[1] - 1) if t[1] > k else t
    if op == "lam":
        return (op, t[1], t[2], _put(t[3], x, k + 1))
    return (op, _put(t[1], x, k), _put(t[2], x, k)) if op == "app" else t


def _has(t, k):
    """Is variable k in it?"""
    op = t[0]
    if op == "bound":
        return t[1] == k
    if op == "lam":
        return _has(t[3], k + 1)
    return op == "app" and (_has(t[1], k) or _has(t[2], k))


def _simple(t):
    """The normal form, where no function still waits for its input, and \\x. f x is f. What was found for a part that is looked for is put in. Two terms
    that only differ in such steps and in names get the same one."""
    inputs = []
    while True:
        op = t[0]
        if op == "app":
            inputs.append(t[2])
            t = t[1]
        elif op == "lam" and inputs:
            t = _put(t[3], inputs.pop())
        elif op == "meta" and t[1].value is not None:
            t = t[1].value
        else:
            break
    if op == "lam":
        body = _simple(t[3])
        if body[0] == "app" and body[2] == ("bound", 0) and not _has(body[1], 0):
            return _moved(body[1], -1)
        return (op, t[1], t[2], body)
    for x in reversed(inputs):
        t = ("app", t, _simple(x))
    return t


def _type_of(t, around=()):
    """The type. If the parts of the term don't fit, this raises a TypingError."""
    op = t[0]
    if op == "bound":
        return around[-1 - t[1]]
    if op == "const":
        return t[2]
    if op == "meta":
        return t[1].type
    if op == "lam":
        return t[2], _type_of(t[3], around + (t[2],))
    f, x = _type_of(t[1], around), _type_of(t[2], around)
    if isinstance(f, str) or f[0] != x:
        raise TypingError(f"something with the type {_write_type(f)} can't have an input with the type {_write_type(x)}")
    return f[1]


def _constants(t):
    """All constants in it, as (name, type), without those of logic."""
    found, todo = {}, [t]
    while todo:
        t = todo.pop()
        if t[0] == "const" and t[1] not in _LOGIC:
            found[t[1], t[2]] = None
        elif t[0] == "lam":
            todo.append(t[3])
        elif t[0] == "app":
            todo += [t[2], t[1]]
    return list(found)


def _replaced(t, new, k=0):
    """Terms in place of constants. new is a dict from names."""
    op = t[0]
    if op == "const":
        return _moved(new[t[1]], k) if t[1] in new else t
    if op == "lam":
        return (op, t[1], t[2], _replaced(t[3], new, k + 1))
    return (op, _replaced(t[1], new, k), _replaced(t[2], new, k)) if op == "app" else t


# ---------------------------------------------------------------------------
# Reading. Types that aren't written down are found from how things are used.
# ---------------------------------------------------------------------------

class _Open:
    """A type that isn't known yet."""

    __slots__ = ("found",)

    def __init__(self):
        self.found = None


def _seen(t):
    while isinstance(t, _Open) and t.found is not None:
        t = t.found
    return t


def _inside(a, t):
    t = _seen(t)
    return t is a or isinstance(t, tuple) and (_inside(a, t[0]) or _inside(a, t[1]))


def _same_type(a, b):
    a, b = _seen(a), _seen(b)
    if a is b or a == b:
        return True
    if isinstance(a, _Open) or isinstance(b, _Open):
        a, b = (a, b) if isinstance(a, _Open) else (b, a)
        if _inside(a, b):
            return False
        a.found = b
        return True
    return isinstance(a, tuple) and isinstance(b, tuple) and _same_type(a[0], b[0]) and _same_type(a[1], b[1])


def _settled(t):
    """The type, with "i" for what nothing is known about."""
    t = _seen(t)
    return "i" if isinstance(t, _Open) else t if isinstance(t, str) else (_settled(t[0]), _settled(t[1]))


class _Reader:
    """Reads a term. constants has the types of names, and those of new names are found and added to new."""

    def __init__(self, text, constants=None):
        if not isinstance(text, str):
            raise TypeError(f"a term is a text, not {type(text).__name__}")
        self.text, self.constants, self.new = text, constants or {}, {}
        self.tokens, self.place, end = [], 0, 0
        while text[end:].strip():
            found = _TOKEN.match(text, end)
            self.tokens.append(_WORDS.get(found[1], found[1]))
            end = found.end()
        self.tokens.append("")

    @property
    def token(self):
        return self.tokens[self.place]

    def problem(self):
        if not self.token:
            return TypingError(f"{self.text!r} ends too early" if self.text.strip() else "the text is empty")
        return TypingError(f"didn't expect {self.token!r} in {self.text!r}")

    def need(self, token):
        if self.token != token:
            raise self.problem()
        self.place += 1

    def is_name(self):
        token = self.token
        return bool(token) and (token[0].isalpha() or token[0] == "_") and token not in _KEYWORDS

    def name(self):
        if not self.is_name():
            raise self.problem()
        self.place += 1
        return self.tokens[self.place - 1]

    def all(self, type=None):
        """(the term, its type)."""
        try:
            t, found = self.term(0, ())
        except RecursionError:
            raise TypingError("the text has too many brackets inside each other") from None
        if self.token:
            raise self.problem()
        if type is not None:
            self.fits(found, type, t, ())
        return self.settled(t), _settled(found)

    def settled(self, t):
        op = t[0]
        if op == "const":
            return (op, t[1], _settled(t[2]))
        if op == "lam":
            return (op, t[1], _settled(t[2]), self.settled(t[3]))
        return (op, self.settled(t[1]), self.settled(t[2])) if op == "app" else t

    def fits(self, found, wanted, t, around):
        if not _same_type(found, wanted):
            raise TypingError(f"{_write(self.settled(t), tuple(x for x, _ in around))} has the type {_write_type(_settled(found))}, but "
                              f"{_write_type(_settled(wanted))} is needed in {self.text!r}")

    def both(self, sign, a, b, around):
        for t, type in (a, b):
            self.fits(type, "o", t, around)
        if sign == "<->":
            return _equal(a[0], b[0], "o"), "o"
        return _joined(sign, a[0], b[0]), "o"

    def term(self, strength, around):
        """(term, type). strength is 0 for everything, and then one more for <->, ->, or, and, not, and = or in."""
        if strength < 4:
            sign = ("<->", "->", "or", "and")[strength]
            parts = [self.term(strength + 1, around)]
            while self.token == sign:
                self.place += 1
                parts.append(self.term(strength + 1, around))
            if sign == "->":                              # a -> b -> c is a -> (b -> c)
                whole = parts.pop()
                while parts:
                    whole = self.both(sign, parts.pop(), whole, around)
                return whole
            whole = parts[0]
            for part in parts[1:]:
                whole = self.both(sign, whole, part, around)
            return whole
        if self.token == "not":
            self.place += 1
            t, type = self.term(4, around)
            self.fits(type, "o", t, around)
            return _negated(t), "o"
        a, type = self.applied(around)
        if self.token not in ("=", "!=", "in", "not"):
            return a, type
        sign = self.token
        self.place += 1
        if sign == "not":
            self.need("in")
        b, other = self.applied(around)
        if sign in ("=", "!="):
            self.fits(other, type, b, around)
            t = _equal(a, b, type)
        else:
            self.fits(other, (type, "o"), b, around)
            t = ("app", b, a)
        return (_negated(t) if sign in ("!=", "not") else t), "o"

    def applied(self, around):
        f, type = self.single(around)
        while self.token == "(" or self.token == "\\" or self.token[:1] == "?" or self.is_name() or self.token in ("true", "false"):
            x, given = self.single(around)
            type = _seen(type)
            if isinstance(type, _Open):
                wanted, result = _Open(), _Open()
                _same_type(type, (wanted, result))
            elif isinstance(type, str):
                raise TypingError(f"{_write(self.settled(f), tuple(x for x, _ in around))} has the type {type}, so it isn't a function in {self.text!r}")
            else:
                wanted, result = type
            self.fits(given, wanted, x, around)
            f, type = ("app", f, x), result
        return f, type

    def single(self, around):
        token = self.token
        if token == "(":
            self.place += 1
            found = self.term(0, around)
            if self.token == ":":
                self.place += 1
                type = self.type()
                self.fits(found[1], type, found[0], around)
            self.need(")")
            return found
        if token in ("\\", "forall", "exists"):
            self.place += 1
            names = self.names()
            self.need(".")
            body, type = self.term(0, around + tuple(names))
            if token != "\\":
                self.fits(type, "o", body, around + tuple(names))
            for x, given in reversed(names):
                if token == "\\":
                    body, type = ("lam", _Name(x), given, body), (given, type)
                else:
                    body = _quantified(token, x, given, body)
            return body, type
        if token in ("true", "false"):
            self.place += 1
            return ("const", token, "o"), "o"
        if token[:1] == "?" and len(token) > 1:
            self.place += 1
            name = token
        else:
            name = self.name()
        for k, (x, type) in enumerate(reversed(around)):
            if x == name:
                return ("bound", k), type
        type = self.constants.get(name)
        if type is None:
            type = self.new.setdefault(name, _Open())
        return ("const", name, type), type

    def names(self):
        """x y : a, or (x : a) (y : b)."""
        found = []
        while self.token == "(":
            self.place += 1
            found += self.group()
            self.need(")")
        return found or self.group()

    def group(self):
        names = [self.name()]
        while self.token == "," or self.is_name():
            if self.token == ",":
                self.place += 1
            names.append(self.name())
        if self.token == ":":
            self.place += 1
            type = self.type()
            return [(name, type) for name in names]
        return [(name, _Open()) for name in names]

    def type(self):
        if self.token == "(":
            self.place += 1
            a = self.type()
            self.need(")")
        else:
            a = self.name()
        if self.token == "->":
            self.place += 1
            return a, self.type()
        return a


def _read_type(text):
    reader = _Reader(text)
    type = reader.type()
    if reader.token:
        raise reader.problem()
    return type


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _write_type(type):
    if isinstance(type, str):
        return type
    return f"{type[0] if isinstance(type[0], str) else f'({_write_type(type[0])})'} -> {_write_type(type[1])}"


_STRENGTH = {"<->": 0, "->": 1, "or": 2, "and": 3, "not": 4}


def _write(t, around=(), strength=-1, symbols=False):
    """strength is as in _Reader.term, -1 where anything can stand, 5 next to a "=", 6 for a function and 7 for its input."""
    def sign(text):
        return _SYMBOLS.get(text, text) if symbols else text

    def part(t, strength, around=around):
        return _write(t, around, strength, symbols)
    op, own = t[0], 7
    head, inputs = _split(t)
    name = head[1] if head[0] == "const" else None
    if name == "=" and len(inputs) == 2:
        name = "<->" if head[2][0] == "o" else "="
    if op == "bound":
        text = around[-1 - t[1]] if t[1] < len(around) else f"#{t[1]}"
    elif op == "meta":
        text = f"?{t[1].name}"
    elif op == "lam":
        names, type, own = [], t[2], -1
        while t[0] == "lam" and t[2] == type:
            names.append(_new_name(t[1], t[3], around))
            around += (names[-1],)
            t = t[3]
        text = f"{sign(chr(92))}{' '.join(names)} : {_write_type(type)}. {part(t, -1, around)}"
    elif op == "const":
        text = sign(t[1])
        if t[1] in _LOGIC and t[1] not in ("true", "false"):              # without its inputs
            text, own = _write(_spread(t), around, 7, symbols), 7
    elif name in ("forall", "exists") and len(inputs) == 1 and inputs[0][0] != "lam":
        x = ("lam", _Name("x"), head[2][0][0], ("app", _moved(inputs[0], 1), ("bound", 0)))
        return _write(("app", head, x), around, strength, symbols)
    elif name in ("forall", "exists") and len(inputs) == 1:
        names, types, own = [], [], -1
        quantifier = head[1]
        while True:
            _, x, type, t = inputs[0]
            names.append(_new_name(x, t, around))
            types.append(type)
            around += (names[-1],)
            head, inputs = _split(t)
            if head[:2] != ("const", quantifier) or len(inputs) != 1 or inputs[0][0] != "lam":
                break
        if len(set(types)) == 1:
            shown = f"{' '.join(names)} : {_write_type(types[0])}"
        else:
            shown = " ".join(f"({x} : {_write_type(type)})" for x, type in zip(names, types))
        text = f"{sign(quantifier)}{'' if symbols else ' '}{shown}. {part(t, -1, around)}"
    elif name == "not" and len(inputs) == 1:
        inner, more = _split(inputs[0])
        if inner[:2] == ("const", "=") and len(more) == 2 and inner[2][0] != "o":
            text, own = f"{part(more[0], 6)} {sign('!=')} {part(more[1], 6)}", 5
        else:
            text, own = ("¬" if symbols else "not ") + part(inputs[0], 4 if inner[:2] == ("const", "not") or len(more) != 2
                                                            or inner[1] not in _LOGIC else 5), 4
    elif name == "=" and len(inputs) == 2:
        text, own = f"{part(inputs[0], 6)} = {part(inputs[1], 6)}", 5
    elif name in _STRENGTH and len(inputs) == 2:
        own = _STRENGTH[name]
        # Some brackets aren't needed but help: (p and q) or r.
        left, right = ((own + 1, own) if name == "->" else (own, own + 1))
        helps = [5 if _split(x)[0][:2] in (("const", "and"), ("const", "or")) and _split(x)[0][1] != name and name in ("and", "or")
                 and len(_split(x)[1]) == 2 else 0 for x in inputs]
        text = f"{part(inputs[0], max(left, helps[0]))} {sign(name)} {part(inputs[1], max(right, helps[1]))}"
    else:
        own = 6
        text = " ".join([part(head, 6)] + [part(x, 7) for x in inputs]) if head[0] != "const" or head[1] not in _LOGIC else \
            f"({part(_spread(head), -1)}) " + " ".join(part(x, 7) for x in inputs)
    return f"({text})" if own < strength else text


def _spread(t):
    """A sign of logic as a function with all its inputs, such as \\x y. x and y for "and"."""
    type, types = t[2], []
    while isinstance(type, tuple):
        types.append(type[0])
        type = type[1]
    n = len(types)
    body = _with(t, [("bound", n - 1 - k) for k in range(n)])
    if t[1] in ("forall", "exists"):
        body = ("app", t, ("lam", _Name("x"), types[0][0], ("app", ("bound", 1), ("bound", 0))))
    for k in reversed(range(n)):
        body = ("lam", _Name("PQR"[k] if isinstance(types[k], tuple) else "xyz"[k]), types[k], body)
    return body


def _new_name(name, body, around):
    """The name, or another one if it is used inside for something else."""
    used = {x for x, _ in _constants(body)} | set(around)
    name = str(name)
    if name not in used:
        return name
    base = name.rstrip("0123456789")
    return next(f"{base}{k}" for k in count(1) if f"{base}{k}" not in used)


class HigherOrderTerm:
    r"""A term or a statement of higher-order logic, also called simple type theory.

    Parameters
    ----------
    text : str
        The term. It can use

        ================================  ==================================================================
        ``f x y``                         a function with its inputs. ``P x`` also says that x is in the set P
        ``\x y. t``                       a function. ``\x : i. t`` gives the type of x
        ``forall x. A``, ``exists x. A``  for all x, or for at least one. Also ``forall P : i -> o. A``
        ``= !=``, ``x in P``              P is the function that says what is in the set, so this is ``P x``
        ``not and or -> <->``             as in a Proposition. Also ``~ & |`` and the signs of logic
        ================================  ==================================================================

    types : dict, optional
        The types of names, such as ``{"f": "i -> i"}``. All others are found from how they are used.

    Raises
    ------
    TypingError
        If the text can't be read, or its parts don't fit.

    See Also
    --------
    HigherOrderLogic : Proofs of such statements.
    higher_order_unify : What makes two terms the same.
    FirstOrderFormula : Statements where "for all" is only about things.
    LambdaTerm : Functions without types.

    Notes
    -----
    The type o is for statements, which are true or false, and i is for things. Other names can be types too, such as nat. ``i -> o`` is the type of
    functions from things to statements, which are the same as sets of things, and ``(i -> o) -> o`` is the type of sets of sets. This is Church's simple type
    theory.

    The types keep paradoxes away: "the set of all sets that aren't in themselves" would need ``P P``, and no type fits.

    Two terms are equal (``==``) if only the names of what is bound differ. is_equivalent also works them out.

    Examples
    --------
    >>> HigherOrderTerm(r"\P Q x. P x and Q x").type()               # the intersection of two sets
    '(i -> o) -> (i -> o) -> i -> o'
    >>> HigherOrderTerm(r"(\f x. f (f x)) (\x. g x x) a").normal_form()
    HigherOrderTerm('g (g a a) (g a a)')
    >>> HigherOrderTerm("forall x. P x -> exists y. R x y").symbols()
    '∀x : i. P x → (∃y : i. R x y)'
    >>> HigherOrderTerm("P P")
    Traceback (most recent call last):
    ...
    ashmath.type_theory.values.TypingError: P has the type i -> i, but i is needed in 'P P'
    """

    __slots__ = {"_tree": ""}

    def __init__(self, text, types=None):
        if isinstance(text, HigherOrderTerm):
            self._tree = text._tree
        else:
            self._tree = _Reader(text, {name: _read_type(t) for name, t in (types or {}).items()}).all()[0]

    @classmethod
    def _of(cls, tree):
        new = object.__new__(cls)
        new._tree = tree
        return new

    def type(self):
        """The type, as a text."""
        return _write_type(_type_of(self._tree))

    def names(self):
        """The names that aren't bound, with their types, as a dict."""
        return {name: _write_type(type) for name, type in _constants(self._tree)}

    def normal_form(self):
        """The term when every function has been used on its input, and with f in place of ``\\x. f x``."""
        return HigherOrderTerm._of(_simple(self._tree))

    def is_equivalent(self, other):
        """Do both have the same normal form?"""
        other = other if isinstance(other, HigherOrderTerm) else HigherOrderTerm(other, self.names())
        return _simple(self._tree) == _simple(other._tree)

    def replace(self, **terms):
        """Terms in place of names, all at once: t.replace(x="f y"). A term must have the type of its name."""
        types, new = self.names(), {}
        for name, term in terms.items():
            if name not in types:
                continue
            new[name], found = (term._tree, _type_of(term._tree)) if isinstance(term, HigherOrderTerm) else \
                _Reader(term, {x: _read_type(t) for x, t in types.items()}).all(_read_type(types[name]))
            if found != _read_type(types[name]):
                raise TypingError(f"{name} has the type {types[name]}, not {_write_type(found)}")
        return HigherOrderTerm._of(_replaced(self._tree, new))

    def symbols(self):
        """The term as text with the signs of logic."""
        return _write(self._tree, symbols=True)

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, HigherOrderTerm) else NotImplemented

    def __hash__(self):
        return hash(self._tree)

    def __str__(self):
        return _write(self._tree)

    def __repr__(self):
        return f"HigherOrderTerm({str(self)!r})"

    def __reduce__(self):      # for pickle and copy
        return HigherOrderTerm, (str(self), self.names())
