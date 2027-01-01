"""Lambda calculus: everything is a function, and all that happens is putting inputs in."""

import re

from ..automata_theory.words import _count

__all__ = ["LambdaTerm"]

# A term is ("var", k) for the variable of the k-th λ around it, counted from inside and from 0, ("free", name),
# ("lam", name, body) or ("app", f, x). The name in "lam" is only for the text.

_KNOWN = {
    "I": r"\x. x", "K": r"\x y. x", "S": r"\x y z. x z (y z)", "B": r"\x y z. x (y z)", "C": r"\x y z. x z y",
    "Y": r"\f. (\x. f (x x)) (\x. f (x x))", "OMEGA": r"(\x. x x) (\x. x x)",
    "TRUE": r"\x y. x", "FALSE": r"\x y. y", "IF": r"\p x y. p x y", "AND": r"\p q. p q p", "OR": r"\p q. p p q",
    "NOT": r"\p x y. p y x", "SUCC": r"\n f x. f (n f x)", "PLUS": r"\m n f x. m f (n f x)", "TIMES": r"\m n f. m (n f)",
    "POWER": r"\m n. n m", "PRED": r"\n f x. n (\g h. h (g f)) (\u. x) (\u. u)", "MINUS": r"\m n. n PRED m",
    "IS_ZERO": r"\n. n (\x. FALSE) TRUE", "LEQ": r"\m n. IS_ZERO (MINUS m n)", "PAIR": r"\x y f. f x y",
    "FIRST": r"\p. p TRUE", "SECOND": r"\p. p FALSE",
    "FACTORIAL": r"Y (\f n. IS_ZERO n 1 (TIMES n (f (PRED n))))"}
_FOUND = {}


class LambdaTerm:
    r"""A term of the lambda calculus.

    Parameters
    ----------
    text : str
        ``\x. x`` or ``λx. x`` is the function that gives back its input, ``\x y. x`` is short for ``\x. \y. x``, and ``f x y`` means
        ``(f x) y``. A whole number stands for its Church numeral. Some names in capital letters are known: I K S B C Y OMEGA
        TRUE FALSE IF AND OR NOT SUCC PLUS TIMES POWER PRED MINUS IS_ZERO LEQ PAIR FIRST SECOND FACTORIAL.
    **names : str or LambdaTerm
        What other names stand for.

    Raises
    ------
    ValueError
        If the text can't be read.

    See Also
    --------
    TuringMachine, RecursiveFunction : Other ways to compute, which can do the same.
    TypedProgram, SystemFTerm, TypeTheory : Functions with types.
    LambdaMuTerm : Functions that can also jump.
    PiProcess : Programs that run at the same time.

    Notes
    -----
    The only rule is that ``(\x. body) a`` becomes the body with a in the place of x. A term where this can't be done
    anymore is in normal form. Not every term has one, and no method can decide which ones do. The order in which you do the
    steps can't change the result (Church and Rosser), and the way from the left, as here, finds it if there is one.

    Programming languages use other orders: evaluate() stops at a λ, and works out each input before or after it is put in.

    The number n is ``\f x. f (f (... x))`` with n times f. Two terms are equal (``==``) if only the names of their inputs differ. f(a, b)
    is the term f with the inputs a and b, still without any steps.

    Examples
    --------
    >>> LambdaTerm(r"(\x y. y x) a b").normal_form()
    LambdaTerm('b a')
    >>> LambdaTerm("PLUS 2 3").normal_form()
    LambdaTerm('λf x. f (f (f (f (f x))))')
    >>> LambdaTerm("FACTORIAL 4").to_int()
    24
    >>> for term in LambdaTerm("S K K a").steps():
    ...     print(term)
    (λx y z. x z (y z)) (λx y. x) (λx y. x) a
    (λy z. (λx y. x) z (y z)) (λx y. x) a
    (λz. (λx y. x) z ((λx y. x) z)) a
    (λx y. x) a ((λx y. x) a)
    (λy. a) ((λx y. x) a)
    a
    >>> LambdaTerm(r"\f x. f (f x)").type(), LambdaTerm(r"\x. x x").type()
    ('(a -> a) -> a -> a', None)
    """

    __slots__ = {"_tree": ""}

    def __init__(self, text, **names):
        if isinstance(text, LambdaTerm):
            self._tree = text._tree
        elif isinstance(text, bool) or not isinstance(text, (str, int)):
            raise TypeError(f"a term is a text, not {type(text).__name__}")
        elif isinstance(text, int):
            self._tree = _numeral(_count(text, "a number"))
        else:
            self._tree = _read(text, {name: _tree(term) for name, term in names.items()})

    @classmethod
    def _of(cls, tree):
        new = object.__new__(cls)
        new._tree = tree
        return new

    # ----- parts -----

    def __call__(self, *inputs):
        tree = self._tree
        for x in inputs:
            tree = ("app", tree, _tree(x))
        return LambdaTerm._of(tree)

    def free_variables(self):
        """The names that no λ belongs to, as a set."""
        return {t[1] for t in _parts(self._tree) if t[0] == "free"}

    def size(self):
        """How many variables, λ and uses of a function there are in all."""
        return sum(1 for _ in _parts(self._tree))

    def substitute(self, name, term):
        """The term with another one in the place of a free variable. What is free in that one stays free."""
        return LambdaTerm._of(_put_free(self._tree, name, _tree(term), 0))

    def __eq__(self, other):
        return _plain(self._tree) == _plain(other._tree) if isinstance(other, LambdaTerm) else NotImplemented

    def __hash__(self):
        return hash(_plain(self._tree))

    # ----- steps -----

    def is_normal(self):
        """Is there nothing left to do?"""
        return not any(t[0] == "app" and t[1][0] == "lam" for t in _parts(self._tree))

    def step(self, order="normal"):
        """The term after one step, at the place that is furthest to the left. A term where nothing is left to do stays as it is.

        order says which step comes first: "normal" the one furthest to the left, "name" the same but never inside of a λ or an input that
        waits, "value" where an input is worked out before it is put in, also never inside of a λ, and "inside" the innermost one first."""
        return LambdaTerm._of(_ORDERS[_order(order)](self._tree) or self._tree)

    def steps(self, count=20, order="normal"):
        """This term and what it becomes, step by step, as a list. It ends when nothing is left to do, which is the normal form with the usual
        order, or after so many steps. The orders are those of step()."""
        found, step = [self], _ORDERS[_order(order)]
        for _ in range(_count(count, "count")):
            tree = step(found[-1]._tree)
            if tree is None:
                break
            found.append(LambdaTerm._of(tree))
        return found

    def normal_form(self, steps=1_000_000):
        """The term when nothing is left to do. If it isn't found in so many steps, this raises a ValueError: there may be none."""
        return LambdaTerm._of(_run(_normal(self._tree, [_count(steps, "steps")])))

    def evaluate(self, order="value", steps=10_000):
        """What a programming language makes of the term: it stops at a λ, and doesn't look inside. With order="value" each input is worked out
        first (call by value, as in Python), and with "name" it is put in as it is (call by name). If this doesn't end in so many steps, it
        raises a ValueError.

            >>> term = LambdaTerm(r"(\\x y. y) OMEGA a")           # the input OMEGA isn't needed
            >>> term.evaluate("name")
            LambdaTerm('a')
            >>> term.evaluate("value", steps=100)
            Traceback (most recent call last):
            ...
            ValueError: this didn't end in 100 steps. It may never do"""
        tree, step = self._tree, _ORDERS[_order(order)]
        for _ in range(_count(steps, "steps") + 1):
            new = step(tree)
            if new is None:
                return LambdaTerm._of(tree)
            tree = new
        raise ValueError(f"this didn't end in {steps} steps. It may never do")

    def is_equivalent(self, other, steps=1_000_000):
        """Do both have the same normal form?"""
        return self.normal_form(steps) == LambdaTerm._of(_tree(other)).normal_form(steps)

    # ----- numbers and types -----

    def to_int(self):
        """The number whose Church numeral this term becomes. Another term raises a ValueError."""
        tree, n = self.normal_form()._tree, 0
        if tree == ("lam", tree[1], ("var", 0)):              # 1 is \f. f as well
            return 1
        if tree[0] == "lam" and tree[2][0] == "lam":
            tree = tree[2][2]
            while tree[0] == "app" and tree[1] == ("var", 1):
                tree, n = tree[2], n + 1
            if tree == ("var", 0):
                return n
        raise ValueError("this term isn't a number")

    def to_bool(self):
        """True or False, if the term becomes one of them. Another term raises a ValueError. 0 is the same term as FALSE."""
        found = self.normal_form()
        for name, value in (("TRUE", True), ("FALSE", False)):
            if found == LambdaTerm(name):
                return value
        raise ValueError("this term is neither TRUE nor FALSE")

    def type(self):
        """The most general simple type as a text, or None if it has none. a -> b is a function from a to b. A term with a type
        always has a normal form."""
        types, free = _Types(), {}

        def find(tree, around):
            kind = tree[0]
            if kind == "var":
                return around[-1 - tree[1]]
            if kind == "free":
                return free.setdefault(tree[1], types.new())
            if kind == "lam":
                x = types.new()
                y = find(tree[2], around + [x])
                return None if y is None else (x, y)
            f = find(tree[1], around)
            x = None if f is None else find(tree[2], around)
            y = types.new()
            return y if x is not None and types.same(f, (x, y)) else None

        found = find(self._tree, [])
        return None if found is None else types.text(found)

    def combinators(self):
        """A text with only S, K and I and the free variables, for a term that does the same. LambdaTerm can read it."""
        def without(k, tree):
            """A tree that gives this one when it gets the variable k as input. k is a number for each λ."""
            if tree == ("one", k):
                return ("free", "I")
            if not any(t == ("one", k) for t in _parts(tree)):
                return ("app", ("free", "K"), tree)
            _, f, x = tree
            if x == ("one", k) and not any(t == ("one", k) for t in _parts(f)):       # \x. f x is f
                return f
            return ("app", ("app", ("free", "S"), without(k, f)), without(k, x))

        def clean(tree, around):
            if tree[0] == "var":
                return around[-1 - tree[1]]
            if tree[0] == "app":
                return ("app", clean(tree[1], around), clean(tree[2], around))
            if tree[0] == "lam":
                counter[0] += 1
                k = counter[0]
                return without(k, clean(tree[2], around + [("one", k)]))
            return tree
        counter = [0]
        return _write(clean(self._tree, []))

    def __str__(self):
        try:
            return _write(self._tree)
        except RecursionError:
            return f"a term of size {self.size()}"

    def __repr__(self):
        return f"LambdaTerm('{self}')"


class _Types:
    """Simple types, where some aren't known yet. A type is a number for an unknown one, or (a, b) for a -> b."""

    def __init__(self):
        self.known, self.count, self.names = {}, 0, {}

    def new(self):
        self.count += 1
        return self.count

    def seen(self, t):
        while isinstance(t, int) and t in self.known:
            t = self.known[t]
        return t

    def _inside(self, k, t):
        t = self.seen(t)
        return t == k if isinstance(t, int) else self._inside(k, t[0]) or self._inside(k, t[1])

    def same(self, s, t):
        """Make both the same, if that is possible."""
        s, t = self.seen(s), self.seen(t)
        if s == t:
            return True
        if isinstance(s, int) or isinstance(t, int):
            s, t = (s, t) if isinstance(s, int) else (t, s)
            if self._inside(s, t):
                return False
            self.known[s] = t
            return True
        return self.same(s[0], t[0]) and self.same(s[1], t[1])

    def text(self, t):
        t = self.seen(t)
        if isinstance(t, int):
            k = self.names.setdefault(t, len(self.names))
            return "abcdefghijklmnopqrstuvwxyz"[k % 26] + (str(k // 26) if k > 25 else "")
        left = self.text(t[0])
        return f"{left if isinstance(self.seen(t[0]), int) else f'({left})'} -> {self.text(t[1])}"


def _tree(x):
    return x._tree if isinstance(x, LambdaTerm) else LambdaTerm(x)._tree


def _numeral(n):
    tree = ("var", 0)
    for _ in range(n):
        tree = ("app", ("var", 1), tree)
    return ("lam", "f", ("lam", "x", tree))


def _parts(tree):
    """All parts of a term, itself first."""
    todo = [tree]
    while todo:
        tree = todo.pop()
        yield tree
        if tree[0] == "app":
            todo += [tree[2], tree[1]]
        elif tree[0] == "lam":
            todo.append(tree[2])


def _plain(tree):
    """What two terms have in common that only differ in the names of their inputs."""
    return tuple(t[0] if t[0] in ("app", "lam") else t for t in _parts(tree))


# ---------------------------------------------------------------------------
# One step
# ---------------------------------------------------------------------------

def _moved(tree, by, above=0):
    """The same term at a place with so many more λ around it."""
    if tree[0] == "var":
        return ("var", tree[1] + by) if tree[1] >= above else tree
    if tree[0] == "lam":
        return ("lam", tree[1], _moved(tree[2], by, above + 1))
    return ("app", _moved(tree[1], by, above), _moved(tree[2], by, above)) if tree[0] == "app" else tree


def _put(tree, x, k=0):
    """x in the place of variable k, whose λ goes away."""
    if tree[0] == "var":
        return _moved(x, k) if tree[1] == k else ("var", tree[1] - 1) if tree[1] > k else tree
    if tree[0] == "lam":
        return ("lam", tree[1], _put(tree[2], x, k + 1))
    return ("app", _put(tree[1], x, k), _put(tree[2], x, k)) if tree[0] == "app" else tree


def _put_free(tree, name, x, k):
    if tree[0] == "free":
        return _moved(x, k) if tree[1] == name else tree
    if tree[0] == "lam":
        return ("lam", tree[1], _put_free(tree[2], name, x, k + 1))
    return ("app", _put_free(tree[1], name, x, k), _put_free(tree[2], name, x, k)) if tree[0] == "app" else tree


def _step(tree):
    """The term after the first step from the left, or None if there is none."""
    if tree[0] == "app":
        if tree[1][0] == "lam":
            return _put(tree[1][2], tree[2])
        new = _step(tree[1])
        if new is not None:
            return ("app", new, tree[2])
        new = _step(tree[2])
        return None if new is None else ("app", tree[1], new)
    if tree[0] == "lam":
        new = _step(tree[2])
        return None if new is None else ("lam", tree[1], new)
    return None


def _step_by_name(tree):
    """A step only where a function with an input is in front."""
    if tree[0] != "app":
        return None
    if tree[1][0] == "lam":
        return _put(tree[1][2], tree[2])
    new = _step_by_name(tree[1])
    return None if new is None else ("app", new, tree[2])


def _step_by_value(tree, inside=False):
    """A step where the function and then the input are already worked out. inside: also in the body of a function."""
    if tree[0] == "app":
        new = _step_by_value(tree[1], inside)
        if new is not None:
            return ("app", new, tree[2])
        new = _step_by_value(tree[2], inside)
        if new is not None:
            return ("app", tree[1], new)
        return _put(tree[1][2], tree[2]) if tree[1][0] == "lam" else None
    if tree[0] == "lam" and inside:
        new = _step_by_value(tree[2], True)
        return None if new is None else ("lam", tree[1], new)
    return None


_ORDERS = {"normal": _step, "name": _step_by_name, "value": _step_by_value, "inside": lambda tree: _step_by_value(tree, True)}


def _order(name):
    if name not in _ORDERS:
        raise ValueError(f"there is no order {name!r}. There are {', '.join(_ORDERS)}")
    return name


# ---------------------------------------------------------------------------
# All steps: each input is worked out when it is needed, and only once. The functions here are generators that yield
# the work they wait for, so that Python's own limit for calls doesn't matter.
# ---------------------------------------------------------------------------

class _Later:
    """An input that isn't worked out yet: a term and what its variables stand for, or its value."""

    __slots__ = ("tree", "around", "value")

    def __init__(self, tree, around, value=None):
        self.tree, self.around, self.value = tree, around, value


def _run(work):
    """Do the work of a generator, and of all others that it waits for."""
    waiting, result = [work], None
    while waiting:
        try:
            new = waiting[-1].send(result)
        except StopIteration as done:
            waiting.pop()
            result = done.value
        else:
            waiting.append(new)
            result = None
    return result


def _value(tree, around, budget):
    """The term up to its first λ: ("closure", name, body, around), or ("stuck", head, inputs) if a variable is in front.
    around is what the variables stand for, as (first, (second, ...))."""
    inputs = []
    while True:
        kind = tree[0]
        if kind == "app":
            inputs.append(_Later(tree[2], around))
            tree = tree[1]
            continue
        if kind == "lam":
            if not inputs:
                return ("closure", tree[1], tree[2], around)
            budget[0] -= 1
            if budget[0] < 0:
                raise ValueError("no normal form was found in so many steps. There may be none")
            tree, around = tree[2], (inputs.pop(), around)
            continue
        if kind == "free":
            return ("stuck", tree, tuple(inputs[::-1]))
        for _ in range(tree[1]):
            around = around[1]
        later = around[0]
        if later.value is None:
            later.value = yield _value(later.tree, later.around, budget)
            later.tree = later.around = None
        found = later.value
        if not inputs:
            return found
        if found[0] == "stuck":
            return ("stuck", found[1], found[2] + tuple(inputs[::-1]))
        tree, around = ("lam", found[1], found[2]), found[3]


def _normal(tree, budget, around=None, depth=0):
    """The normal form of a term with depth λ around it."""
    value = yield _value(tree, around, budget)
    return (yield _shown(value, budget, depth))


def _shown(value, budget, depth):
    if value[0] == "closure":
        _, name, body, around = value
        mark = _Later(None, None, ("stuck", ("level", depth), ()))
        return ("lam", name, (yield _normal(body, budget, (mark, around), depth + 1)))
    _, head, inputs = value
    tree = ("var", depth - 1 - head[1]) if head[0] == "level" else head
    for later in inputs:
        if later.value is None:
            later.value = yield _value(later.tree, later.around, budget)
            later.tree = later.around = None
        tree = ("app", tree, (yield _shown(later.value, budget, depth)))
    return tree


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _known(name):
    if name not in _FOUND:
        _FOUND[name] = _read(_KNOWN[name], {})
    return _FOUND[name]


def _read(text, names):
    tokens = re.findall(r"[^\W\d]\w*'*|\d+|\S", text.replace("λ", "\\"))
    place = 0

    def problem():
        if place >= len(tokens):
            return ValueError(f"{text!r} ends too early")
        return ValueError(f"didn't expect {tokens[place]!r} in {text!r}")

    def whole(around):
        """Everything up to the end or a closing bracket."""
        nonlocal place
        tree = None
        while place < len(tokens) and tokens[place] != ")":
            if tokens[place] == "\\":
                place += 1
                inputs = []
                while place < len(tokens) and _is_name(tokens[place]):
                    inputs.append(tokens[place])
                    place += 1
                if not inputs or place >= len(tokens) or tokens[place] != ".":
                    raise problem()
                place += 1
                one = whole(around + inputs)
                for name in inputs[::-1]:
                    one = ("lam", name, one)
            else:
                one = single(around)
            tree = one if tree is None else ("app", tree, one)
        if tree is None:
            raise problem()
        return tree

    def single(around):
        nonlocal place
        token = tokens[place]
        if token == "(":
            place += 1
            tree = whole(around)
            if place >= len(tokens):
                raise problem()
        elif token.isdigit():
            tree = _numeral(int(token))
        elif not _is_name(token):
            raise problem()
        elif token in around:
            tree = ("var", around[::-1].index(token))
        elif token in names:
            tree = _moved(names[token], len(around))
        else:
            tree = _known(token) if token in _KNOWN else ("free", token)
        place += 1
        return tree

    tree = whole([])
    if place < len(tokens):
        raise problem()
    return tree


def _is_name(token):
    return token[0].isalpha() or token[0] == "_"


def _write(tree, around=()):
    kind = tree[0]
    if kind == "var":
        return around[-1 - tree[1]]
    if kind == "free":
        return tree[1]
    if kind == "app":
        f, x = _write(tree[1], around), _write(tree[2], around)
        return (f"({f})" if tree[1][0] == "lam" else f) + " " + (f"({x})" if tree[2][0] in ("lam", "app") else x)
    inputs = []
    while tree[0] == "lam":
        # Another name if this one is used inside for something else.
        name, body = tree[1], tree[2]
        used = _names_used(body, around)
        while name in used:
            name += "'"
        inputs.append(name)
        around += (name,)
        tree = body
    return f"λ{' '.join(inputs)}. {_write(tree, around)}"


def _names_used(body, around):
    """The names of the variables in the body that belong to something further outside."""
    found, todo = set(), [(body, 1)]
    while todo:
        tree, depth = todo.pop()
        if tree[0] == "app":
            todo += [(tree[1], depth), (tree[2], depth)]
        elif tree[0] == "lam":
            todo.append((tree[2], depth + 1))
        elif tree[0] == "free":
            found.add(tree[1])
        elif tree[1] >= depth:
            found.add(around[-1 - (tree[1] - depth)])
    return found
