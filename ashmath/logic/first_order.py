"""Statements with "for all" and "there exists", such as "forall x: exists y: x + y = 0"."""

import re

from .reading import _joined

__all__ = ["FirstOrderFormula"]

# ---------------------------------------------------------------------------
# A formula is a tree of tuples like that of a Proposition, with these too:
#     ("forall", x, inside, a)   ("exists", x, inside, a)   ("exists!", x, inside, a)
#         inside is a term, for "forall x in A: ...", or None
#     ("=", s, t)   ("rel", name, t, ...)
# The terms s and t are ("name", x), which is a variable or a constant such as 0,
# or ("call", f, t, ...). Signs such as + and < are names like any other.
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*(<->|<=>|->|=>|!=|<=|>=|==|\*\*|&&|\|\||exists!|∃!|[^\W\d]\w*|\d+|\S)")

_WORDS = {"~": "not", "!": "not", "¬": "not", "&": "and", "&&": "and", "∧": "and", "|": "or", "||": "or", "∨": "or",
          "⊕": "xor", "=>": "->", "→": "->", "⇒": "->", "implies": "->", "<=>": "<->", "↔": "<->", "⇔": "<->",
          "iff": "<->", "True": "true", "False": "false", "⊤": "true", "⊥": "false", "∀": "forall", "∃": "exists", "∃!": "exists!",
          "∈": "in", "∉": "not in", "≠": "!=", "≤": "<=", "≥": ">=", "==": "=", "**": "^", "·": "*"}

_STRENGTH = {"<->": 1, "->": 2, "or": 3, "xor": 4, "and": 5}
_QUANTIFIERS = ("forall", "exists", "exists!")
_COMPARISONS = ("=", "!=", "<", "<=", ">", ">=", "in", "not in")
_KEYWORDS = {"not", "and", "or", "xor", "true", "false", "in", "forall", "exists"}
_SIGNS = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}            # and a minus in front has 3
_SYMBOLS = {"not": "¬", "and": "∧", "or": "∨", "xor": "⊕", "->": "→", "<->": "↔", "true": "⊤", "false": "⊥",
            "forall": "∀", "exists": "∃", "exists!": "∃!", "in": "∈", "not in": "∉", "!=": "≠", "<=": "≤", ">=": "≥"}


def _is_word(token):
    return token.isidentifier() and token not in _KEYWORDS


class _Reader:

    def __init__(self, text):
        self.text, self.tokens, self.place, end = text, [], 0, 0
        while text[end:].strip():
            found = _TOKEN.match(text, end)
            self.tokens.append((_WORDS.get(found[1], found[1]), found[1], found.start(1)))
            end = found.end()
        self.tokens.append(("", "", len(text)))
        self.furthest = 0                             # where the last attempt got stuck

    @property
    def token(self):
        return self.tokens[self.place][0]

    def next(self):
        self.place += 1
        return self.tokens[self.place - 1][0]

    def problem(self):
        self.furthest = max(self.furthest, self.place)
        _, written, at = self.tokens[self.furthest]
        if not written:
            return ValueError(f"{self.text!r} ends too early" if self.text.strip() else "the text is empty")
        return ValueError(f"didn't expect {written!r} at place {at + 1} of {self.text!r}")

    def need(self, *tokens):
        if self.token not in tokens:
            raise self.problem()
        return self.next()

    def whole(self, part):
        try:
            tree = part()
        except RecursionError:
            raise ValueError("the text has too many brackets inside each other") from None
        if self.place < len(self.tokens) - 1:
            raise self.problem()
        return tree

    # ----- formulas -----

    def formula(self, strength=1):
        if strength == 6:
            return self.operand()
        op = next(name for name, s in _STRENGTH.items() if s == strength)
        parts = [self.formula(strength + 1)]
        while self.token == op:
            self.next()
            parts.append(self.formula(strength + 1))
        if len(parts) == 1:
            return parts[0]
        if op == "->":
            tree = parts.pop()
            while parts:
                tree = (op, parts.pop(), tree)
            return tree
        if op == "<->":
            tree = parts[0]
            for part in parts[1:]:
                tree = (op, tree, part)
            return tree
        return _joined(op, parts)

    def operand(self):
        token = self.token
        if token == "not":
            self.next()
            return "not", self.operand()
        if token in ("true", "false"):
            return (self.next(),)
        if token in _QUANTIFIERS:
            return self.quantifier()
        # A bracket can start "(x + y) = z" or "(p and q)", so try the first one.
        start = self.place
        try:
            return self.comparison()
        except ValueError:
            if token != "(":
                raise
        self.place = start + 1
        tree = self.formula()
        self.need(")")
        return tree

    def quantifier(self):
        kind, names = self.next(), []
        while True:
            if not _is_word(self.token):
                raise self.problem()
            names.append(self.next())
            if self.token == ",":
                self.next()
            elif not _is_word(self.token):
                break
        inside = None
        if self.token == "in":
            self.next()
            inside = self.term()
            if inside[0] == "name" and inside[1] in names:
                raise ValueError(f"{inside[1]} can't be inside itself in {self.text!r}")
        self.need(":", ".")
        tree = self.formula()                         # as far to the right as it goes
        if kind == "exists!" and len(names) > 1:
            raise ValueError("exists! takes one variable at a time")
        for name in reversed(names):
            tree = (kind, name, inside, tree)
        return tree

    def comparison(self):
        terms, found = [self.term()], []
        while self.token in _COMPARISONS or self.token == "not" and self.tokens[self.place + 1][0] == "in":
            op = self.next()
            if op == "not":
                self.next()
                op = "not in"
            terms.append(self.term())
            a, b = terms[-2:]
            found.append(("=", a, b) if op == "=" else ("not", ("=", a, b)) if op == "!=" else
                         ("not", ("rel", "in", a, b)) if op == "not in" else ("rel", op, a, b))
        if not found:                                 # P(x, y), or p alone
            term = terms[0]
            if not _is_word(term[1]) or self.token in _SIGNS:
                raise self.problem()
            return ("rel", term[1], *term[2:])
        return _joined("and", found) if len(found) > 1 else found[0]

    # ----- terms -----

    def term(self, strength=1):
        if strength == 3:
            if self.token == "-":
                self.next()
                return "call", "-", self.term(3)
            base = self.thing()
            if self.token == "^":
                self.next()
                return "call", "^", base, self.term(3)
            return base
        tree = self.term(strength + 1)
        while _SIGNS.get(self.token) == strength:
            tree = ("call", self.next(), tree, self.term(strength + 1))
        return tree

    def thing(self):
        token = self.token
        if token == "(":
            self.next()
            tree = self.term()
            self.need(")")
            return tree
        if token.isdigit():
            return "name", self.next()
        if not _is_word(token):
            raise self.problem()
        self.next()
        if self.token != "(":
            return "name", token
        self.next()
        parts = [self.term()]
        while self.token == ",":
            self.next()
            parts.append(self.term())
        self.need(")")
        return ("call", token, *parts)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _write_term(t, around=0):
    if t[0] == "name":
        return t[1]
    name, parts = t[1], t[2:]
    if name not in _SIGNS:
        return f"{name}({', '.join(map(_write_term, parts))})"
    if len(parts) == 1:
        strength, text = 3, "-" + _write_term(parts[0], 3)
    elif name == "^":
        strength, text = 4, f"{_write_term(parts[0], 5)}^{_write_term(parts[1], 3)}"
    else:
        strength = _SIGNS[name]
        text = f"{_write_term(parts[0], strength)}{'*' if name == '*' else f' {name} '}{_write_term(parts[1], strength + 1)}"
    return f"({text})" if strength < around else text


def _write(tree, symbols=False):
    def sign(op):
        return _SYMBOLS.get(op, op) if symbols else op
    op = tree[0]
    if op in ("true", "false"):
        return sign(op)
    if op == "=":
        return f"{_write_term(tree[1])} = {_write_term(tree[2])}"
    if op == "rel":
        if tree[1] in _COMPARISONS:
            return f"{_write_term(tree[2])} {sign(tree[1])} {_write_term(tree[3])}"
        return tree[1] + (f"({', '.join(map(_write_term, tree[2:]))})" if len(tree) > 2 else "")
    if op in _QUANTIFIERS:
        names = [tree[1]]
        while op != "exists!" and tree[3][0] == op and tree[3][2] == tree[2] and tree[3][1] not in names \
                and names[-1] not in _names_of_term(tree[2]) and tree[3][1] not in _names_of_term(tree[2]):
            tree = tree[3]
            names.append(tree[1])
        inside = f" {sign('in')} {_write_term(tree[2])}" if tree[2] else ""
        return f"{sign(op)}{'' if symbols else ' '}{', '.join(names)}{inside}: {_write(tree[3], symbols)}"
    if op == "not":
        a = tree[1]
        if a[0] == "=":
            return f"{_write_term(a[1])} {sign('!=')} {_write_term(a[2])}"
        if a[0] == "rel" and a[1] == "in":
            return f"{_write_term(a[2])} {sign('not in')} {_write_term(a[3])}"
        text = _write(a, symbols)
        return ("¬" if symbols else "not ") + (f"({text})" if a[0] in _STRENGTH or a[0] == "rel" and a[1] in _COMPARISONS else text)
    texts = []
    for part in tree[1:]:
        inner = part
        while inner[0] == "not":                      # a "for all" would take in all that comes after it
            inner = inner[1]
        needed = inner[0] in _QUANTIFIERS or part[0] in _STRENGTH and (
            op not in ("->", "<->") or _STRENGTH[part[0]] <= 2)
        texts.append(f"({_write(part, symbols)})" if needed else _write(part, symbols))
    return f" {sign(op)} ".join(texts)


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

def _names_of_term(t):
    if t is None:
        return set()
    if t[0] == "name":
        return set() if t[1].isdigit() else {t[1]}
    return set().union(*map(_names_of_term, t[2:]))


def _free(tree):
    op = tree[0]
    if op in ("true", "false"):
        return set()
    if op in ("=", "rel"):
        return set().union(*map(_names_of_term, tree[1 if op == "=" else 2:]))
    if op in _QUANTIFIERS:
        return _names_of_term(tree[2]) | _free(tree[3]) - {tree[1]}
    return set().union(*map(_free, tree[1:]))


def _all_names(tree):
    """Every name in it, also those of functions and variables that are bound."""
    if tree is None or isinstance(tree, str):
        return {tree}
    return set().union(*map(_all_names, tree[1:])) if len(tree) > 1 else set()


def _new_name(name, taken):
    base, k = name.rstrip("0123456789"), 1
    while f"{base}{k}" in taken:
        k += 1
    return f"{base}{k}"


def _put_in_term(t, new):
    if t is None:
        return None
    if t[0] == "name":
        return new.get(t[1], t)
    return ("call", t[1], *(_put_in_term(part, new) for part in t[2:]))


def _put(tree, new):
    """With terms in place of free variables. Bound variables get a new name if they are in the way."""
    op = tree[0]
    if op in ("true", "false") or not new:
        return tree
    if op == "=":
        return (op, _put_in_term(tree[1], new), _put_in_term(tree[2], new))
    if op == "rel":
        return ("rel", tree[1], *(_put_in_term(t, new) for t in tree[2:]))
    if op in _QUANTIFIERS:
        _, x, inside, body = tree
        inside = _put_in_term(inside, new)
        new = {name: t for name, t in new.items() if name != x and name in _free(body)}
        coming = set().union(*map(_names_of_term, new.values()))
        if x in coming:
            other = _new_name(x, coming | _all_names(body) | set(new))
            new[x], x = ("name", other), other
        return (op, x, inside, _put(body, new))
    return (op, *(_put(part, new) for part in tree[1:]))


# ---------------------------------------------------------------------------
# Other forms
# ---------------------------------------------------------------------------

def _plain(tree):
    """Only with forall, exists, not, and, or: without ->, <->, xor, exists! and "forall x in A"."""
    op = tree[0]
    if op in ("true", "false", "=", "rel"):
        return tree
    if op in _QUANTIFIERS:
        _, x, inside, body = tree
        if inside is not None:
            within = ("rel", "in", ("name", x), inside)
            if x in _names_of_term(inside):           # "forall x in f(x)": the last x is another one
                other = _new_name(x, _all_names(tree))
                body, x, within = _put(body, {x: ("name", other)}), other, ("rel", "in", ("name", other), inside)
            body = ("->", within, body) if op == "forall" else _joined("and", [within, body])
        body = _plain(body)
        if op == "exists!":
            other = _new_name(x, _all_names(body) | {x})
            same = _joined("or", [("not", _put(body, {x: ("name", other)})), ("=", ("name", other), ("name", x))])
            return "exists", x, None, _joined("and", [body, ("forall", other, None, same)])
        return op, x, None, body
    parts = [_plain(part) for part in tree[1:]]
    if op == "->":
        return _joined("or", [("not", parts[0]), parts[1]])
    if op in ("<->", "xor"):
        result = parts[0]
        for other in parts[1:]:
            a, b = ("not", result), other
            if op == "xor":
                a, result = result, a
            result = _joined("and", [_joined("or", [a, b]), _joined("or", [result, ("not", b)])])
        return result
    return _joined(op, parts) if op != "not" else (op, *parts)


def _inwards(tree, holds=True):
    """A plain formula or its opposite, with every "not" right in front of a comparison or relation."""
    op = tree[0]
    if op == "not":
        return _inwards(tree[1], not holds)
    if op in ("true", "false"):
        return tree if holds else ("false" if op == "true" else "true",)
    if op in ("=", "rel"):
        return tree if holds else ("not", tree)
    if op in _QUANTIFIERS:
        turned = {"forall": "exists", "exists": "forall"}
        return (op if holds else turned[op], tree[1], None, _inwards(tree[3], holds))
    turned = {"and": "or", "or": "and"}
    return _joined(op if holds else turned[op], [_inwards(part, holds) for part in tree[1:]])


def _to_front(tree, taken):
    """The quantifiers of a formula that _inwards made, and the rest. taken has the names that are used."""
    op = tree[0]
    if op in _QUANTIFIERS:
        _, x, _, body = tree
        if x in taken:
            other = _new_name(x, taken | _all_names(body))
            body, x = _put(body, {x: ("name", other)}), other
        taken.add(x)
        front, rest = _to_front(body, taken)
        return [(op, x)] + front, rest
    if op not in ("and", "or"):
        return [], tree
    fronts, rests = zip(*(_to_front(part, taken) for part in tree[1:]))
    front, left = [], [list(f) for f in fronts]
    while any(left):                                  # take the same kind for as long as possible
        kind = front[-1][0] if front and any(f and f[0][0] == front[-1][0] for f in left) else next(f for f in left if f)[0][0]
        for f in left:
            while f and f[0][0] == kind:
                front.append(f.pop(0))
    return front, _joined(op, rests)


class FirstOrderFormula:
    """A statement with "for all" and "there exists", such as ``"forall x: exists y: x + y = 0"``.

    Parameters
    ----------
    text : str or FirstOrderFormula
        The formula. It can use

        - ``forall x: ...`` and ``exists x: ...``, or ∀ and ∃, for one or more variables: ``forall x, y: ...``.
          ``exists! x: ...`` means that there is just one. ``forall x in A: ...`` is only about the x in A
        - ``=  !=  <  <=  >  >=  in  not in`` between terms, and relations with names, like ``P(x, y)``
        - ``+  -  *  /  ^`` and functions with names, like ``f(x)``, in terms
        - ``not  and  xor  or  ->  <->`` as in a Proposition, also as ``~ & |`` and symbols

    Raises
    ------
    ValueError
        If the text isn't a formula.

    See Also
    --------
    Structure : Something the formula can be about, where it is true or false.
    Proposition : Statements without "for all" and "there exists".

    Notes
    -----
    What comes after the colon goes as far to the right as possible, so in ``forall x: P(x) -> q`` it is all of
    ``P(x) -> q``.

    By itself a formula isn't true or false, because its signs can mean anything. A `Structure` gives them a
    meaning. A name without a "for all" or "there exists" is free: a constant, or a variable to give a value for.

    ``~a``, ``a & b`` and ``a | b`` join formulas, and so do a.implies(b) and a.iff(b). ``a == b`` asks if they are
    written the same way.

    Examples
    --------
    >>> f = FirstOrderFormula("forall x: x != 0 -> exists y: x*y = 1")
    >>> f.is_sentence(), f.symbols()
    (True, '∀x: x ≠ 0 → (∃y: x*y = 1)')
    >>> f.negation()
    FirstOrderFormula('exists x: x != 0 and (forall y: x*y != 1)')
    >>> f.prenex()
    FirstOrderFormula('forall x: exists y: x = 0 or x*y = 1')
    >>> Structure(range(5), {"*": lambda a, b: a*b % 5}).holds(f)
    True
    """

    __slots__ = ("_tree",)

    def __init__(self, text):
        if isinstance(text, FirstOrderFormula):
            self._tree = text._tree
        elif isinstance(text, str):
            reader = _Reader(text)
            self._tree = reader.whole(reader.formula)
        else:
            raise TypeError(f"a FirstOrderFormula needs text, not {type(text).__name__}")

    @classmethod
    def _of(cls, tree):
        new = object.__new__(cls)
        new._tree = tree
        return new

    def _with(self, other, op):
        if not isinstance(other, (FirstOrderFormula, str)):
            return NotImplemented
        return FirstOrderFormula._of(_joined(op, [self._tree, FirstOrderFormula(other)._tree]))

    def __and__(self, other):
        return self._with(other, "and")

    def __or__(self, other):
        return self._with(other, "or")

    def __invert__(self):
        return FirstOrderFormula._of(("not", self._tree))

    def implies(self, other):
        """The formula "self -> other"."""
        return FirstOrderFormula._of(("->", self._tree, FirstOrderFormula(other)._tree))

    def iff(self, other):
        """The formula "self <-> other"."""
        return FirstOrderFormula._of(("<->", self._tree, FirstOrderFormula(other)._tree))

    def __bool__(self):
        raise TypeError("a FirstOrderFormula isn't true or false by itself. Ask a Structure if it holds there, and use "
                        "& | ~ in place of and, or, not")

    @property
    def free(self):
        """The names that no "for all" or "there exists" is about, in order. They are variables or constants."""
        return tuple(sorted(_free(self._tree)))

    def is_sentence(self):
        """Has it no free names, except numbers?"""
        return not _free(self._tree)

    def replace(self, terms=None, /, **named):
        """Put terms in place of free variables, all at once: f.replace(x="y + 1"). Bound variables get
        another name if that is needed to keep the meaning."""
        new = {}
        for name, text in {**(terms or {}), **named}.items():
            reader = _Reader(str(text))
            new[name] = reader.whole(reader.term)
        return FirstOrderFormula._of(_put(self._tree, new))

    def negation(self):
        """The opposite, with "not" only in front of relations. "Not for all" becomes "there exists ... not"."""
        return FirstOrderFormula._of(_inwards(_plain(self._tree), False))

    def prenex(self):
        """An equivalent formula with every "for all" and "there exists" in front: the prenex normal form.

        Variables get other names where two would be the same. As usual, it is only equivalent in structures
        that aren't empty."""
        tree = _inwards(_plain(self._tree))
        front, rest = _to_front(tree, set(_free(tree)))
        for op, x in reversed(front):
            rest = (op, x, None, rest)
        return FirstOrderFormula._of(rest)

    def symbols(self):
        """The formula as text with the signs of logic: ``∀x: ∃y: x < y``."""
        return _write(self._tree, symbols=True)

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, FirstOrderFormula) else NotImplemented

    def __hash__(self):
        return hash(self._tree)

    def __str__(self):
        return _write(self._tree)

    def __repr__(self):
        return f"FirstOrderFormula({str(self)!r})"

    def __reduce__(self):      # for pickle and copy
        return FirstOrderFormula, (str(self),)
