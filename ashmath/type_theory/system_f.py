"""Functions that take types as inputs: System F, and F-omega, where types can be functions too."""

import re

from ..automata_theory.words import _count
from ..computability_theory.lambda_calculus import LambdaTerm
from .values import TypingError

__all__ = ["SystemFTerm"]

# Terms:  ("var", k)  ("free", name)  ("lam", name, type, body)  ("app", f, x)  ("tlam", name, kind, body)  ("tapp", t, type)
# Types:  ("tvar", k)  ("tfree", name)  ("->", A, B)  ("all", name, kind, A)  ("fn", name, kind, A)  ("use", F, A)
# Kinds:  "*" for types, and (k, l) for functions from k to l.
# Variables for terms and for types are counted separately, from inside and from 0.

_TOKEN = re.compile(r"\s*(->|→|/\\|[^\W\dλΛ][^\WλΛ]*'*|\d+|\S)")
_KNOWN_TYPES = {"Bool": "forall a. a -> a -> a", "Nat": "forall a. (a -> a) -> a -> a"}
_KNOWN = {
    "TRUE": r"/\a. \x y : a. x", "FALSE": r"/\a. \x y : a. y",
    "SUCC": r"\n : Nat. /\a. \f : a -> a. \x : a. f (n [a] f x)",
    "PLUS": r"\m n : Nat. /\a. \f : a -> a. \x : a. m [a] f (n [a] f x)",
    "TIMES": r"\m n : Nat. /\a. \f : a -> a. m [a] (n [a] f)"}
_FOUND = {}


class SystemFTerm:
    r"""A term of System F or F-omega: a lambda calculus where functions can also take types.

    Parameters
    ----------
    text : str
        The term. It can use

        ===============================  ======================================================================
        ``\x y : A. t``                  a function of x and y, which have the type A. Also ``\(x : A) (y : B). t``
        ``f x y``                        a function with its inputs
        ``/\a. t``                       a function of a type a. ``/\f : * -> *. t`` says its kind. Also Λ
        ``f [A]``                        such a function with its input
        ``0 1 2``                        Church numerals, which have the type Nat
        ``A -> B``                       the type of functions from A to B
        ``forall a. A``                  the type of functions that take a type a. Also ``forall f : * -> *. A``, and ∀
        ``\a : K. A`` and ``F A``        in F-omega: functions from types to types, and their use
        ``* -> *``                       the kind of such functions. ``*`` is the kind of types
        ===============================  ======================================================================

        These are known: the types Bool and Nat, and TRUE, FALSE, SUCC, PLUS and TIMES.
    **names : str or SystemFTerm
        What other names stand for. Each one is read as a term or as a type, depending on where it is.

    Raises
    ------
    TypingError
        If the text can't be read.

    See Also
    --------
    TypedProgram : Types that are found without any help, but are less general.
    TypeTheory : Types that can also depend on values.
    LambdaTerm : No types at all.

    Notes
    -----
    ``/\a. \x : a. x`` is one function for all types, and its type says so: ``forall a. a -> a``. In System F (Girard and Reynolds) such a type can
    also stand for a itself, which goes further than TypedProgram. Numbers, pairs and lists are only functions here: ``Nat`` is
    ``forall a. (a -> a) -> a -> a``.

    In F-omega there are functions from types to types too, such as ``\a : *. a -> a``. Two types are the same if they become the same when such
    functions are worked out.

    Every term with a type has a normal form. So this is no language for all programs, but it has all functions for which the arithmetic of
    second order can prove that they always end.

    Examples
    --------
    >>> SystemFTerm(r"/\a. \x : a. x").type()
    'forall a. a -> a'
    >>> SystemFTerm(r"\x : forall a. a -> a. x [forall a. a -> a] x").type()       # a function that gets itself
    '(forall a. a -> a) -> forall a. a -> a'
    >>> SystemFTerm("PLUS 2 (TIMES 3 4)").to_int()
    14
    >>> pair = r"/\a b. \(x : a) (y : b). /\c. \f : a -> b -> c. f x y"
    >>> Pair = r"\a b : *. forall c. (a -> b -> c) -> c"
    >>> term = SystemFTerm("pair [Nat] [Bool] 3 TRUE", pair=pair)
    >>> term.has_type("Pair Nat Bool", Pair=Pair), SystemFTerm.kind(Pair)
    (True, '* -> * -> *')
    >>> SystemFTerm(r"/\a. \x : a. x x").type()
    Traceback (most recent call last):
    ...
    ashmath.type_theory.values.TypingError: in x x, x has the type a, so it isn't a function
    """

    __slots__ = {"_tree": ""}

    def __init__(self, text, **names):
        if isinstance(text, SystemFTerm):
            self._tree = text._tree
        elif isinstance(text, str):
            self._tree = _Reader(text, names).all("term")
        else:
            raise TypeError(f"a term is a text, not {type(text).__name__}")

    @classmethod
    def _of(cls, tree):
        new = object.__new__(cls)
        new._tree = tree
        return new

    def __call__(self, *inputs):
        """The term with these terms as inputs."""
        tree = self._tree
        for x in inputs:
            tree = ("app", tree, SystemFTerm(x)._tree)
        return SystemFTerm._of(tree)

    # ----- types -----

    def type(self):
        """The type of the term, as a text in its simplest form. If it has none, this raises a TypingError that says where it goes wrong."""
        return _write_type(_type_of(self._tree, (), ()))

    def has_type(self, type, **names):
        """Does it have this type? Names can stand for types, as in the term itself."""
        wanted = _Reader(type, names).all("type")
        if _kind_of(wanted, ()) != "*":
            raise TypingError(f"{type} has the kind {_write_kind(_kind_of(wanted, ()))}, so it isn't the type of a term")
        try:
            return _type_of(self._tree, (), ()) == _simple(wanted)
        except TypingError:
            return False

    @staticmethod
    def kind(type, **names):
        r"""The kind of a type, as a text: ``*`` for an ordinary one, and ``* -> *`` for a function from types to types.

            >>> SystemFTerm.kind(r"\f : * -> *. forall a. f a")
            '(* -> *) -> *'"""
        return _write_kind(_kind_of(_Reader(type, names).all("type"), ()))

    def system(self):
        """The smallest system that it belongs to: "simple types", "System F" or "F-omega"."""
        found, todo = "simple types", [self._tree]
        while todo:
            tree = todo.pop()
            if tree[0] in ("fn", "use") or tree[0] in ("tlam", "all") and tree[2] != "*":
                return "F-omega"
            if tree[0] in ("tlam", "tapp", "all"):
                found = "System F"
            todo += [part for part in tree[1:] if isinstance(part, tuple) and isinstance(part[0], str) and len(part) > 1 and part[0] != "*"]
        return found

    # ----- steps -----

    def step(self):
        """The term after one step, at the place that is furthest to the left. A term in normal form stays as it is."""
        return SystemFTerm._of(_step(self._tree) or self._tree)

    def steps(self, count=20):
        """This term and what it becomes, step by step, as a list. It ends with the normal form, or after so many steps."""
        found = [self]
        for _ in range(_count(count, "count")):
            tree = _step(found[-1]._tree)
            if tree is None:
                break
            found.append(SystemFTerm._of(tree))
        return found

    def normal_form(self):
        """The term when nothing is left to do, with all types in their simplest form. It needs a type, so that there is one."""
        _type_of(self._tree, (), ())
        return SystemFTerm._of(_normal(self._tree))

    def erase(self):
        """The LambdaTerm that is left without the types. It does the same."""
        def of(tree):
            if tree[0] == "lam":
                return ("lam", tree[1], of(tree[3]))
            if tree[0] == "app":
                return ("app", of(tree[1]), of(tree[2]))
            return of(tree[3] if tree[0] == "tlam" else tree[1]) if tree[0] in ("tlam", "tapp") else tree
        return LambdaTerm._of(of(self._tree))

    def to_int(self):
        """The number that a term of the type Nat becomes. For another type this raises a ValueError."""
        if not self.has_type("Nat"):
            raise ValueError("this term doesn't have the type Nat")
        return self.erase().to_int()

    def to_bool(self):
        """True or False, for a term of the type Bool. For another type this raises a ValueError."""
        if not self.has_type("Bool"):
            raise ValueError("this term doesn't have the type Bool")
        return self.erase().to_bool()

    def __eq__(self, other):
        return _plain(self._tree) == _plain(other._tree) if isinstance(other, SystemFTerm) else NotImplemented

    def __hash__(self):
        return hash(_plain(self._tree))

    def __str__(self):
        return _write(self._tree)

    def __repr__(self):
        return f"SystemFTerm({str(self)!r})"


_BINDERS = {"lam": 0, "tlam": 1, "all": 1, "fn": 1}        # what their variable is: 0 for a term, 1 for a type


def _plain(tree):
    """The same without the names of what is bound."""
    if tree[0] in ("var", "free", "tvar", "tfree"):
        return tree
    if tree[0] in _BINDERS:
        return (tree[0], _plain(tree[2]) if tree[0] == "lam" else tree[2], _plain(tree[3]))
    return (tree[0], *map(_plain, tree[1:]))


# ---------------------------------------------------------------------------
# Putting something in
# ---------------------------------------------------------------------------

def _moved(tree, terms, types, k=0, m=0):
    """The same at a place with so many more variables for terms and types around it."""
    op = tree[0]
    if op == "var":
        return ("var", tree[1] + terms) if tree[1] >= k else tree
    if op == "tvar":
        return ("tvar", tree[1] + types) if tree[1] >= m else tree
    if op in ("free", "tfree"):
        return tree
    if op == "lam":
        return (op, tree[1], _moved(tree[2], terms, types, k, m), _moved(tree[3], terms, types, k + 1, m))
    if op in _BINDERS:
        return (op, tree[1], tree[2], _moved(tree[3], terms, types, k, m + 1))
    return (op, *(_moved(part, terms, types, k, m) for part in tree[1:]))


def _put(tree, x, what, k=0, m=0):
    """x in the place of a variable that goes away. what is "var" or "tvar", and k and m are the variables of both kinds in between."""
    op = tree[0]
    if op == what:
        here = k if what == "var" else m
        return _moved(x, k, m) if tree[1] == here else (op, tree[1] - 1) if tree[1] > here else tree
    if op in ("var", "tvar", "free", "tfree"):
        return tree
    if op == "lam":
        return (op, tree[1], _put(tree[2], x, what, k, m), _put(tree[3], x, what, k + 1, m))
    if op in _BINDERS:
        return (op, tree[1], tree[2], _put(tree[3], x, what, k, m + 1))
    return (op, *(_put(part, x, what, k, m) for part in tree[1:]))


class _Name(str):
    """The name of something bound. All are equal, because it makes no difference."""

    __slots__ = ()

    def __eq__(self, other):
        return isinstance(other, _Name) or NotImplemented

    def __ne__(self, other):
        return not isinstance(other, _Name)

    def __hash__(self):
        return 0


def _simple(t):
    """A type where all functions from types to types are worked out. Two types are the same just when this gives the same."""
    op = t[0]
    if op in ("tvar", "tfree"):
        return t
    if op in ("all", "fn"):
        body = _simple(t[3])
        if op == "fn" and body[0] == "use" and body[2] == ("tvar", 0) and not _has(body[1], 0):      # \a. F a is F
            return _moved(body[1], 0, -1)
        return (op, t[1], t[2], body)
    a, b = _simple(t[1]), _simple(t[2])
    return _simple(_put(a[3], b, "tvar")) if op == "use" and a[0] == "fn" else (op, a, b)


def _has(t, k):
    if t[0] == "tvar":
        return t[1] == k
    if t[0] in _BINDERS:
        return _has(t[3], k + 1)
    return t[0] != "tfree" and any(_has(part, k) for part in t[1:])


def _normal(tree):
    op = tree[0]
    if op in ("var", "free"):
        return tree
    if op == "lam":
        return (op, tree[1], _simple(tree[2]), _normal(tree[3]))
    if op == "tlam":
        return (op, tree[1], tree[2], _normal(tree[3]))
    f = _normal(tree[1])
    if op == "app":
        return _normal(_put(f[3], tree[2], "var")) if f[0] == "lam" else (op, f, _normal(tree[2]))
    return _normal(_put(f[3], tree[2], "tvar")) if f[0] == "tlam" else (op, f, _simple(tree[2]))


def _step(tree):
    op = tree[0]
    if op in ("app", "tapp"):
        f, x = tree[1:]
        if f[0] == ("lam" if op == "app" else "tlam"):
            return _put(f[3], x, "var" if op == "app" else "tvar")
        new = _step(f)
        if new is not None:
            return (op, new, x)
        new = _step(x) if op == "app" else None
        return None if new is None else (op, f, new)
    if op in ("lam", "tlam"):
        new = _step(tree[3])
        return None if new is None else (*tree[:3], new)
    return None


# ---------------------------------------------------------------------------
# Kinds and types
# ---------------------------------------------------------------------------

def _kind_of(t, kinds, names=()):
    """The kind of a type. kinds has those of its variables, the innermost one last, and names what they are called."""
    op = t[0]
    if op == "tvar":
        return kinds[-1 - t[1]]
    if op == "tfree":
        return "*"
    if op in ("all", "fn"):
        inside = _kind_of(t[3], kinds + (t[2],), names + (t[1],))
        if op == "fn":
            return t[2], inside
        if inside != "*":
            raise TypingError(f"in {_write_type(t, names)}, what comes after the dot has the kind {_write_kind(inside)}, so it isn't a type")
        return "*"
    a, b = (_kind_of(part, kinds, names) for part in t[1:])
    if op == "->":
        for part, kind in zip(t[1:], (a, b)):
            if kind != "*":
                raise TypingError(f"{_write_type(part, names)} has the kind {_write_kind(kind)}, so it can't be next to an arrow")
        return "*"
    if a == "*" or a[0] != b:
        raise TypingError(f"{_write_type(t[1], names)} has the kind {_write_kind(a)}, so it can't have the input {_write_type(t[2], names)} "
                          f"with the kind {_write_kind(b)}")
    return a[1]


def _type_of(tree, around, kinds, names=(), types=()):
    """The type in its simplest form. around has the type of each variable, and how many variables for types there were at that place. names and types
    are what the variables are called."""
    op = tree[0]
    if op == "var":
        t, depth = around[-1 - tree[1]]
        return _moved(t, 0, len(kinds) - depth)
    if op == "free":
        raise TypingError(f"there is nothing with the name {tree[1]}")
    if op == "lam":
        kind = _kind_of(tree[2], kinds, types)
        if kind != "*":
            raise TypingError(f"{tree[1]} can't have the type {_write_type(tree[2], types)}, which has the kind {_write_kind(kind)}")
        t = _simple(tree[2])
        return "->", t, _type_of(tree[3], around + ((t, len(kinds)),), kinds, names + (tree[1],), types)
    if op == "tlam":
        return "all", tree[1], tree[2], _type_of(tree[3], around, kinds + (tree[2],), names, types + (tree[1],))
    f = _type_of(tree[1], around, kinds, names, types)
    if op == "app":
        x = _type_of(tree[2], around, kinds, names, types)
        where = f"in {_write(tree, names, types)}, "
        if f[0] != "->":
            raise TypingError(f"{where}{_write(tree[1], names, types)} has the type {_write_type(f, types)}, so it isn't a function"
                              + (" of a term. It needs a type in square brackets" if f[0] == "all" else ""))
        if f[1] != x:
            raise TypingError(f"{where}the input has the type {_write_type(x, types)}, but {_write_type(f[1], types)} is needed")
        return f[2]
    kind = _kind_of(tree[2], kinds, types)
    where = f"in {_write(tree, names, types)}, "
    if f[0] != "all":
        raise TypingError(f"{where}{_write(tree[1], names, types)} has the type {_write_type(f, types)}, so it doesn't take a type")
    if f[2] != kind:
        raise TypingError(f"{where}the input has the kind {_write_kind(kind)}, but {_write_kind(f[2])} is needed")
    return _simple(_put(f[3], tree[2], "tvar"))


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _is_name(token):
    return bool(token) and (token[0].isalpha() or token[0] == "_") and token not in ("forall", "Λ")


class _Reader:

    def __init__(self, text, names, busy=()):
        if not isinstance(text, str):
            raise TypeError(f"this must be a text, not {type(text).__name__}")
        self.text, self.names, self.busy, self.tokens, self.place, end = text, names, busy, [], 0, 0
        while text[end:].strip():
            found = _TOKEN.match(text, end)
            token = found[1]
            self.tokens.append({"λ": "\\", "Λ": "/\\", "∀": "forall", "→": "->"}.get(token, token))
            end = found.end()
        self.tokens.append("")

    @property
    def token(self):
        return self.tokens[self.place]

    def problem(self):
        return TypingError(f"didn't expect {self.token!r} in {self.text!r}" if self.token else f"{self.text!r} ends too early")

    def need(self, token):
        if self.token != token:
            raise self.problem()
        self.place += 1

    def name(self):
        if not _is_name(self.token):
            raise self.problem()
        self.place += 1
        return _Name(self.tokens[self.place - 1])

    def all(self, what):
        try:
            tree = self.term((), ()) if what == "term" else self.type(())
        except RecursionError:
            raise TypingError("the text has too many brackets inside each other") from None
        if self.token:
            raise self.problem()
        return tree

    def known(self, name, what, builtin):
        """What a name stands for, or None. It is read as if nothing was around it."""
        if name in self.busy:
            raise TypingError(f"{name} can't be used for what it stands for itself")
        found = self.names.get(str(name))
        if found is None:
            if name not in builtin:
                return None
            if name not in _FOUND:
                _FOUND[str(name)] = _Reader(builtin[name], {}).all(what)
            return _FOUND[str(name)]
        if isinstance(found, SystemFTerm):
            if what == "type":
                raise TypingError(f"{name} is a term, not a type")
            return found._tree
        return _Reader(found, self.names, self.busy + (str(name),)).all(what)

    def groups(self, read, usual=None):
        """Names before a dot, and what comes after their colons: x y : A, or (x : A) (y : B)."""
        found = []
        while self.token == "(":
            self.place += 1
            found += self.group(read, usual)
            self.need(")")
        if not found:
            found = self.group(read, usual)
        self.need(".")
        return found

    def group(self, read, usual):
        names = [self.name()]
        while _is_name(self.token):
            names.append(self.name())
        if self.token != ":" and usual:
            return [(name, usual) for name in names]
        self.need(":")
        after = read()
        return [(name, after) for name in names]

    # ----- terms -----

    def term(self, around, types):
        tree = None
        while self.token not in ("", ")"):
            if self.token == "[":
                if tree is None:
                    raise self.problem()
                self.place += 1
                tree = ("tapp", tree, self.type(types))
                self.need("]")
                continue
            one = self.single(around, types)
            tree = one if tree is None else ("app", tree, one)
        if tree is None:
            raise self.problem()
        return tree

    def single(self, around, types):
        token = self.token
        self.place += 1
        if token == "\\":
            found = self.groups(lambda: self.type(types))
            body = self.term(around + tuple(name for name, _ in found), types)
            for name, t in reversed(found):
                body = ("lam", name, t, body)
            return body
        if token == "/\\":
            found = self.groups(self.kind, "*")
            body = self.term(around, types + tuple(name for name, _ in found))
            for name, kind in reversed(found):
                body = ("tlam", name, kind, body)
            return body
        if token == "(":
            tree = self.term(around, types)
            self.need(")")
            return tree
        if token.isdigit():
            tree = ("var", 0)
            for _ in range(int(token)):
                tree = ("app", ("var", 1), tree)
            a, x = ("tvar", 0), _Name("x")
            return ("tlam", _Name("a"), "*", ("lam", _Name("f"), ("->", a, a), ("lam", x, a, tree)))
        self.place -= 1
        name = str(self.name())
        names = [str(x) for x in around]
        if name in names:
            return ("var", names[::-1].index(name))
        return self.known(name, "term", _KNOWN) or ("free", name)

    # ----- types and kinds -----

    def type(self, types):
        if self.token in ("forall", "\\"):
            op = "all" if self.token == "forall" else "fn"
            self.place += 1
            found = self.groups(self.kind, "*")
            body = self.type(types + tuple(name for name, _ in found))
            for name, kind in reversed(found):
                body = (op, name, kind, body)
            return body
        t = self.type_part(types)
        while self.token == "(" or _is_name(self.token):
            t = ("use", t, self.type_part(types))
        if self.token == "->":
            self.place += 1
            return "->", t, self.type(types)
        return t

    def type_part(self, types):
        if self.token == "(":
            self.place += 1
            t = self.type(types)
            self.need(")")
            return t
        name, names = str(self.name()), [str(x) for x in types]
        if name in names:
            return "tvar", names[::-1].index(name)
        return self.known(name, "type", _KNOWN_TYPES) or ("tfree", name)

    def kind(self):
        if self.token == "(":
            self.place += 1
            k = self.kind()
            self.need(")")
        else:
            self.need("*")
            k = "*"
        if self.token == "->":
            self.place += 1
            return k, self.kind()
        return k


def _write_kind(k):
    if k == "*":
        return "*"
    left = _write_kind(k[0])
    return f"{left if k[0] == '*' else f'({left})'} -> {_write_kind(k[1])}"


def _free_names(tree, kind):
    if tree[0] == kind:
        return {tree[1]}
    if tree[0] in ("var", "tvar", "free", "tfree"):
        return set()
    return set().union(*(_free_names(part, kind) for part in tree[1:] if isinstance(part, tuple) and isinstance(part[0], str) and part[0] != "*"))


def _new(name, body, kind, around):
    """The name, with a ' if it is used for something else."""
    name, used = str(name), _free_names(body, kind) | {str(x) for x in around}
    while name in used:
        name += "'"
    return name


def _write_type(t, types=(), strength=0):
    """strength is 0 for anything, 1 on the left of an arrow, 2 for a function, and 3 for its input."""
    op, own = t[0], 3
    if op == "tvar":
        text = str(types[-1 - t[1]])
    elif op == "tfree":
        text = t[1]
    elif op == "->":
        text, own = f"{_write_type(t[1], types, 1)} -> {_write_type(t[2], types)}", 0
    elif op == "use":
        text, own = f"{_write_type(t[1], types, 2)} {_write_type(t[2], types, 3)}", 2
    else:
        names, kind, own = [], t[2], 0
        while t[0] == op and t[2] == kind:
            names.append(_new(t[1], t[3], "tfree", types))
            types += (names[-1],)
            t = t[3]
        said = "" if kind == "*" and op == "all" else f" : {_write_kind(kind)}"
        text = f"{'forall ' if op == 'all' else chr(92)}{' '.join(names)}{said}. {_write_type(t, types)}"
    return f"({text})" if own < strength else text


def _write(tree, names=(), types=(), strength=0):
    """strength is 0 for anything, 1 for a function, and 2 for its input."""
    op, own = tree[0], 2
    if op == "var":
        text = str(names[-1 - tree[1]])
    elif op == "free":
        text = tree[1]
    elif op == "app":
        text, own = f"{_write(tree[1], names, types, 1)} {_write(tree[2], names, types, 2)}", 1
    elif op == "tapp":
        text, own = f"{_write(tree[1], names, types, 1)} [{_write_type(tree[2], types)}]", 1
    elif op == "lam":
        shown, t, own = [], tree[2], 0
        while tree[0] == "lam" and tree[2] == t:
            shown.append(_new(tree[1], tree[3], "free", names))
            names += (shown[-1],)
            tree = tree[3]
        text = f"\\{' '.join(shown)} : {_write_type(t, types)}. {_write(tree, names, types)}"
    else:
        name, own = _new(tree[1], tree[3], "tfree", types), 0
        said = "" if tree[2] == "*" else f" : {_write_kind(tree[2])}"
        text = f"/\\{name}{said}. {_write(tree[3], names, types + (name,))}"
    return f"({text})" if own < strength else text
