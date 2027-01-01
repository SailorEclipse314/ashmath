"""The lambda-mu calculus: functions that can also jump, which are the proofs of ordinary logic."""

import re

from ..automata_theory.words import _count
from .lambda_calculus import _is_name, _Types, LambdaTerm

__all__ = ["LambdaMuTerm"]

# A term is ("var", k), ("free", name), ("lam", name, body), ("app", f, x) as in lambda_calculus.py, or ("mu", name, label, body) for
# μ name. [label] body. A label is a number, for the label-th μ around the body, counted from inside and from 0, or a text if it is free.
# Variables and labels are counted separately.


class LambdaMuTerm:
    r"""A term of Parigot's lambda-mu calculus.

    Parameters
    ----------
    text : str
        ``\x y. t`` and ``f x y`` as for a LambdaTerm, and ``mu a. [b] t`` or ``μa. [b] t``: give the name a to the place where this is, and then
        send t to the place with the name b.

    Raises
    ------
    ValueError
        If the text can't be read.

    See Also
    --------
    LambdaTerm : The same without jumps.
    IntuitionisticFormula : The logic of the types of ordinary terms.
    Proposition : Ordinary logic.

    Notes
    -----
    ``mu a. [a] t`` is just t. But t can also have a ``mu b. [a] s`` inside. Then everything around that is thrown away, and the result is s: a jump out to
    the place a, like an exception in a programming language, or call/cc.

    There are four steps: a function gets its input. ``(mu a. ...) x`` gives x to everything that is sent to a. ``[b] (mu a. ...)`` gives a the name b.
    And ``mu a. [a] t`` is t if a isn't in t.

    The type of a LambdaTerm is a statement that has a proof in intuitionistic logic. With mu you get all of ordinary logic, such as Peirce's law
    ``((p -> q) -> p) -> p``. A term with a type always has a normal form.

    to_lambda() writes the jumps as ordinary functions, which get as an input what to do with the result ("continuations").

    Examples
    --------
    >>> peirce = LambdaMuTerm(r"\f. mu a. [a] (f (\x. mu b. [a] x))")
    >>> peirce.type()
    '((a -> b) -> a) -> a'
    >>> Proposition("((a -> b) -> a) -> a").is_tautology(), IntuitionisticFormula("((a -> b) -> a) -> a").is_valid()
    (True, False)
    >>> for term in peirce(r"\out. g (out y)").steps():          # g never gets anything, because out jumps away
    ...     print(term)
    (λf. μa. [a] (f (λx. μb. [a] x))) (λout. g (out y))
    μa. [a] ((λout. g (out y)) (λx. μb. [a] x))
    μa. [a] (g ((λx. μb. [a] x) y))
    μa. [a] (g (μb. [a] y))
    """

    __slots__ = {"_tree": ""}

    def __init__(self, text):
        if isinstance(text, (LambdaMuTerm, LambdaTerm)):
            self._tree = text._tree
        elif isinstance(text, str):
            self._tree = _read(text)
        else:
            raise TypeError(f"a term is a text, not {type(text).__name__}")

    @classmethod
    def _of(cls, tree):
        new = object.__new__(cls)
        new._tree = tree
        return new

    def __call__(self, *inputs):
        tree = self._tree
        for x in inputs:
            tree = ("app", tree, LambdaMuTerm(x)._tree)
        return LambdaMuTerm._of(tree)

    def free_variables(self):
        """The names that no λ belongs to, as a set."""
        return {t[1] for t in _parts(self._tree) if t[0] == "free"}

    def free_labels(self):
        """The labels that no μ belongs to, as a set."""
        return {t[2] for t in _parts(self._tree) if t[0] == "mu" and isinstance(t[2], str)}

    def __eq__(self, other):
        return _plain(self._tree) == _plain(other._tree) if isinstance(other, LambdaMuTerm) else NotImplemented

    def __hash__(self):
        return hash(_plain(self._tree))

    # ----- steps -----

    def step(self):
        """The term after one step, at the place that is furthest to the left. A term in normal form stays as it is."""
        return LambdaMuTerm._of(_step(self._tree) or self._tree)

    def is_normal(self):
        """Is there nothing left to do?"""
        return _step(self._tree) is None

    def steps(self, count=20):
        """This term and what it becomes, step by step, as a list. It ends with the normal form, or after so many steps."""
        found = [self]
        for _ in range(_count(count, "count")):
            tree = _step(found[-1]._tree)
            if tree is None:
                break
            found.append(LambdaMuTerm._of(tree))
        return found

    def normal_form(self, steps=10_000):
        """The term when nothing is left to do. If it isn't found in so many steps, this raises a ValueError: there may be none."""
        tree = self._tree
        for _ in range(_count(steps, "steps") + 1):
            new = _step(tree)
            if new is None:
                return LambdaMuTerm._of(tree)
            tree = new
        raise ValueError("no normal form was found in so many steps. There may be none")

    def is_equivalent(self, other, steps=10_000):
        """Do both have the same normal form?"""
        return self.normal_form(steps) == LambdaMuTerm(other).normal_form(steps)

    # ----- types and continuations -----

    def type(self):
        """The most general simple type as a text, or None if it has none. Read as a statement, it is always true in ordinary logic if the term
        has no free names."""
        types, free, free_labels = _Types(), {}, {}

        def find(tree, around, labels):
            kind = tree[0]
            if kind == "var":
                return around[-1 - tree[1]]
            if kind == "free":
                return free.setdefault(tree[1], types.new())
            if kind == "lam":
                x = types.new()
                y = find(tree[2], around + [x], labels)
                return None if y is None else (x, y)
            if kind == "mu":
                a, label = types.new(), tree[2]
                labels = labels + [a]
                found = find(tree[3], around, labels)
                wanted = free_labels.setdefault(label, types.new()) if isinstance(label, str) else labels[-1 - label]
                return a if found is not None and types.same(found, wanted) else None
            f = find(tree[1], around, labels)
            x = None if f is None else find(tree[2], around, labels)
            y = types.new()
            return y if x is not None and types.same(f, (x, y)) else None
        found = find(self._tree, [], [])
        return None if found is None else types.text(found)

    def to_lambda(self):
        """A LambdaTerm that does the same without jumps. Each part of it gets as an input what to do with its result. If a term becomes
        another one, then what this gives for both is equivalent too."""
        def var(name, around):
            return ("var", around[::-1].index(name))

        def of(tree, around, inputs, labels):
            # around has the names of all λ that the new term has here, inputs and labels those for the old λ and μ.
            n = len(around)
            kind = tree[0]
            if kind in ("var", "free"):                                        # \k. x k
                inside = around + [n]
                x = tree if kind == "free" else var(inputs[-1 - tree[1]], inside)
                return ("lam", "k", ("app", x, ("var", 0)))
            if kind == "lam":                                                  # \k. k (\x. M)
                body = of(tree[2], around + [n, n + 1], inputs + [n + 1], labels)
                return ("lam", "k", ("app", ("var", 0), ("lam", tree[1], body)))
            if kind == "app":                                                  # \k. M (\m. m N k)
                f = of(tree[1], around + [n], inputs, labels)
                x = of(tree[2], around + [n, n + 1], inputs, labels)
                return ("lam", "k", ("app", f, ("lam", "m", ("app", ("app", ("var", 0), x), ("var", 1)))))
            labels = labels + [n]                                              # \a. M b
            inside, label = around + [n], tree[2]
            b = ("free", label) if isinstance(label, str) else var(labels[-1 - label], inside)
            return ("lam", tree[1], ("app", of(tree[3], inside, inputs, labels), b))
        return LambdaTerm._of(of(self._tree, [], [], []))

    def __str__(self):
        return _write(self._tree)

    def __repr__(self):
        return f"LambdaMuTerm('{self}')"


def _parts(tree):
    todo = [tree]
    while todo:
        tree = todo.pop()
        yield tree
        if tree[0] == "app":
            todo += [tree[2], tree[1]]
        elif tree[0] in ("lam", "mu"):
            todo.append(tree[-1])


def _plain(tree):
    """What two terms have in common that only differ in the names of their inputs and labels."""
    return tuple(t[0] if t[0] in ("app", "lam") else ("mu", t[2]) if t[0] == "mu" else t for t in _parts(tree))


# ---------------------------------------------------------------------------
# One step
# ---------------------------------------------------------------------------

def _moved(tree, lams, mus, k=0, m=0):
    """The same term at a place with so many more λ and μ around it."""
    kind = tree[0]
    if kind == "var":
        return ("var", tree[1] + lams) if tree[1] >= k else tree
    if kind == "lam":
        return ("lam", tree[1], _moved(tree[2], lams, mus, k + 1, m))
    if kind == "app":
        return ("app", _moved(tree[1], lams, mus, k, m), _moved(tree[2], lams, mus, k, m))
    if kind == "mu":
        label = tree[2]
        if not isinstance(label, str) and label > m:
            label += mus
        return ("mu", tree[1], label, _moved(tree[3], lams, mus, k, m + 1))
    return tree


def _put(tree, x, k=0, m=0):
    """x in the place of variable k, whose λ goes away. m is how many μ there are in between."""
    kind = tree[0]
    if kind == "var":
        return _moved(x, k, m) if tree[1] == k else ("var", tree[1] - 1) if tree[1] > k else tree
    if kind == "lam":
        return ("lam", tree[1], _put(tree[2], x, k + 1, m))
    if kind == "app":
        return ("app", _put(tree[1], x, k, m), _put(tree[2], x, k, m))
    return ("mu", tree[1], tree[2], _put(tree[3], x, k, m + 1)) if kind == "mu" else tree


def _fed(tree, x, k=0, m=-1):
    """Give x to everything that is sent to a μ. It starts with this μ itself, and m is the number of it inside."""
    kind = tree[0]
    if kind == "mu":
        body = _fed(tree[3], x, k, m + 1)
        return ("mu", tree[1], tree[2], ("app", body, _moved(x, k, m + 2)) if tree[2] == m + 1 else body)
    if kind == "lam":
        return ("lam", tree[1], _fed(tree[2], x, k + 1, m))
    return ("app", _fed(tree[1], x, k, m), _fed(tree[2], x, k, m)) if kind == "app" else tree


def _renamed(label, to, m):
    """A label m more μ inside, when the μ with the number m goes away and is called "to" instead."""
    if isinstance(label, str) or label < m:
        return label
    return (to if isinstance(to, str) else to + m) if label == m else label - 1


def _without(tree, to, m=0):
    kind = tree[0]
    if kind == "mu":
        return ("mu", tree[1], _renamed(tree[2], to, m + 1), _without(tree[3], to, m + 1))
    if kind == "lam":
        return ("lam", tree[1], _without(tree[2], to, m))
    return ("app", _without(tree[1], to, m), _without(tree[2], to, m)) if kind == "app" else tree


def _sends(tree, m=0):
    """Is something in it sent to the μ with the number m?"""
    kind = tree[0]
    if kind == "mu":
        return tree[2] == m + 1 or _sends(tree[3], m + 1)
    if kind == "app":
        return _sends(tree[1], m) or _sends(tree[2], m)
    return kind == "lam" and _sends(tree[2], m)


def _step(tree):
    """The term after the first step from the left, or None if there is none."""
    kind = tree[0]
    if kind == "app":
        f, x = tree[1:]
        if f[0] == "lam":
            return _put(f[2], x)
        if f[0] == "mu":
            return _fed(f, x)
        new = _step(f)
        if new is not None:
            return ("app", new, x)
        new = _step(x)
        return None if new is None else ("app", f, new)
    if kind == "lam":
        new = _step(tree[2])
        return None if new is None else ("lam", tree[1], new)
    if kind == "mu":
        _, name, label, body = tree
        if label == 0 and not _sends(body):
            return _without(body, 0)
        if body[0] == "mu":
            return ("mu", name, _renamed(body[2], label, 0), _without(body[3], label))
        new = _step(body)
        return None if new is None else ("mu", name, label, new)
    return None


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _read(text):
    tokens = re.findall(r"[^\W\dλμ][^\Wλμ]*'*|\S", text.replace("λ", "\\")) + [""]
    place = 0

    def problem():
        return ValueError(f"didn't expect {tokens[place]!r} in {text!r}" if tokens[place] else f"{text!r} ends too early")

    def name():
        nonlocal place
        token = tokens[place]
        if not token or not _is_name(token) or token in ("mu", "μ"):
            raise problem()
        place += 1
        return token

    def need(token):
        nonlocal place
        if tokens[place] != token:
            raise problem()
        place += 1

    def whole(around, labels):
        nonlocal place
        tree = None
        while tokens[place] not in ("", ")"):
            token = tokens[place]
            if token == "\\":
                place += 1
                inputs = [name()]
                while tokens[place] != ".":
                    inputs.append(name())
                place += 1
                one = whole(around + inputs, labels)
                for x in inputs[::-1]:
                    one = ("lam", x, one)
            elif token in ("mu", "μ"):
                place += 1
                a = name()
                need(".")
                need("[")
                b = name()
                need("]")
                inside = labels + [a]
                one = ("mu", a, inside[::-1].index(b) if b in inside else b, whole(around, inside))
            elif token == "(":
                place += 1
                one = whole(around, labels)
                need(")")
            else:
                x = name()
                one = ("var", around[::-1].index(x)) if x in around else ("free", x)
            tree = one if tree is None else ("app", tree, one)
        if tree is None:
            raise problem()
        return tree
    tree = whole([], [])
    if tokens[place]:
        raise problem()
    return tree


def _write(tree, around=(), labels=()):
    kind = tree[0]
    if kind == "var":
        return around[-1 - tree[1]]
    if kind == "free":
        return tree[1]
    if kind == "app":
        f, x = _write(tree[1], around, labels), _write(tree[2], around, labels)
        return (f"({f})" if tree[1][0] in ("lam", "mu") else f) + " " + (x if tree[2][0] in ("var", "free") else f"({x})")
    free = {t[1] for t in _parts(tree) if t[0] == "free"} if kind == "lam" else {t[2] for t in _parts(tree) if t[0] == "mu"}
    name = tree[1]
    while name in free or name in (around if kind == "lam" else labels):
        name += "'"
    if kind == "lam":
        inside = _write(tree[2], around + (name,), labels)
        return f"λ{name} {inside[1:]}" if tree[2][0] == "lam" else f"λ{name}. {inside}"
    labels += (name,)
    body, label = _write(tree[3], around, labels), tree[2]
    return f"μ{name}. [{label if isinstance(label, str) else labels[-1 - label]}] " + (
        body if tree[3][0] in ("var", "free") else f"({body})")
