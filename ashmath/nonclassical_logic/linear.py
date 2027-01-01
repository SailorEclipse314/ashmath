"""Linear logic, where everything that is known must be used exactly once, like money."""

import re
from functools import lru_cache
from itertools import product

from .proof_trees import _Wide

__all__ = ["LinearSequent"]

# A formula is ("var", name), one of ("one",) ("bottom",) ("top",) ("zero",), ("~", a), ("!", a), ("?", a), or ("*", a, b), and in the
# same way with "&", "+", "|" and "-o".

_TOKEN = re.compile(r"\s*(\|-|-o\b|[^\W\d]\w*|[01](?!\w)|\S)")
_WORDS = {"⊗": "*", "tensor": "*", "with": "&", "⊕": "+", "plus": "+", "par": "|", "⅋": "|", "⊸": "-o", "¬": "~", "not": "~", "⊢": "|-",
          "1": "one", "0": "zero", "⊤": "top", "⊥": "bottom"}
_STRENGTH = {"-o": 1, "|": 2, "+": 3, "&": 4, "*": 5}
_CONSTANTS = {"one": "1", "zero": "0", "top": "top", "bottom": "bottom"}
_KEYWORDS = {*_STRENGTH, *_CONSTANTS, "~", "!", "?", "|-", ",", "(", ")", ""}


def _read(text):
    tokens, end = [], 0
    while text[end:].strip():
        found = _TOKEN.match(text, end)
        tokens.append(_WORDS.get(found[1], found[1]))
        end = found.end()
    tokens.append("")
    place = 0

    def problem():
        return ValueError(f"didn't expect {tokens[place]!r} in {text!r}" if tokens[place] else f"{text!r} ends too early")

    def single():
        nonlocal place
        token = tokens[place]
        place += 1
        if token in ("~", "!", "?"):
            return (token, single())
        if token in _CONSTANTS:
            return (token,)
        if token == "(":
            tree = level(1)
            if tokens[place] == ")":
                place += 1
                return tree
        elif token not in _KEYWORDS and token.isidentifier():
            return ("var", token)
        else:
            place -= 1
        raise problem()

    def level(strength):
        nonlocal place
        if strength == 6:
            return single()
        sign = next(s for s, k in _STRENGTH.items() if k == strength)
        parts = [level(strength + 1)]
        while tokens[place] == sign:
            place += 1
            parts.append(level(strength + 1))
        if sign == "-o":                                  # a -o b -o c is a -o (b -o c)
            tree = parts.pop()
            while parts:
                tree = (sign, parts.pop(), tree)
            return tree
        tree = parts[0]
        for part in parts[1:]:
            tree = (sign, tree, part)
        return tree

    def several():
        nonlocal place
        found = []
        if tokens[place] in ("|-", ""):
            return found
        while True:
            found.append(level(1))
            if tokens[place] != ",":
                return found
            place += 1
    left = several()
    if tokens[place] == "|-":
        place += 1
        right = several()
    else:
        left, right = [], left
    if tokens[place]:
        raise problem()
    return left, right


def _write(tree, symbols=False):
    op = tree[0]
    if op == "var":
        return tree[1]
    if op in _CONSTANTS:
        return {"top": "⊤", "bottom": "⊥"}.get(op, _CONSTANTS[op]) if symbols else _CONSTANTS[op]
    texts = []
    for part in tree[1:]:
        text = _write(part, symbols)
        simple = part[0] in ("var", "~", "!", "?") or part[0] in _CONSTANTS or op == part[0] == "*" and part is tree[1]
        texts.append(text if simple or op == "-o" and part[0] != "-o" else f"({text})")
    if len(texts) == 1:
        return ("¬" if symbols and op == "~" else op) + texts[0]
    return f" {({'*': '⊗', '+': '⊕', '|': '⅋', '-o': '⊸'}.get(op, op)) if symbols else op} ".join(texts)


# ---------------------------------------------------------------------------
# Looking for a proof. A thing is (side, formula) with the side "left" or "right". What matters is what its rule does:
#
#     "both"      it falls into two things that stay together      * left, | right, -o right
#     "split"     two proofs share the rest between them            * right, | left, -o left
#     "each"      two proofs that both get all of the rest          + left, & right
#     "choose"    one of the two is enough                          + right, & left
#     "drop"      it goes away                                      1 left, bottom right
#     "alone"     done if nothing else is there                     1 right, bottom left
#     "done"      done, whatever else is there                      0 left, top right
#     "never"     no rule                                           top left, 0 right
#     "store"     may be used as often as you like                  ! left, ? right
#     "box"       only with things of that kind                     ! right, ? left
#     "turn"      it goes to the other side                         ~
#
# "both", "each", "drop", "done", "store" and "turn" lose nothing, so they always come first. Then one thing is chosen, and its rules are
# used until it falls into things of the first kind (Andreoli's focusing). That leaves out most of the orders that make no difference.
# ---------------------------------------------------------------------------

_RULES = {("*", "left"): "both", ("*", "right"): "split", ("|", "left"): "split", ("|", "right"): "both", ("-o", "left"): "split",
          ("-o", "right"): "both", ("+", "left"): "each", ("+", "right"): "choose", ("&", "left"): "choose", ("&", "right"): "each",
          ("one", "left"): "drop", ("one", "right"): "alone", ("bottom", "left"): "alone", ("bottom", "right"): "drop",
          ("zero", "left"): "done", ("zero", "right"): "never", ("top", "left"): "never", ("top", "right"): "done",
          ("!", "left"): "store", ("!", "right"): "box", ("?", "left"): "box", ("?", "right"): "store",
          ("~", "left"): "turn", ("~", "right"): "turn", ("var", "left"): "wait", ("var", "right"): "choose me"}
_FIRST = {"both", "each", "drop", "done", "store", "turn"}


def _other(side):
    return "left" if side == "right" else "right"


def _rule(thing):
    return _RULES[thing[1][0], thing[0]]


def _parts(thing):
    side, tree = thing
    if tree[0] == "-o":
        return [(_other(side), tree[1]), (side, tree[2])]
    return [(_other(side) if tree[0] == "~" else side, part) for part in tree[1:]]


@lru_cache(maxsize=100_000)
def _balance(thing):
    """How often each variable is on the right, minus on the left, or None if the thing has parts that needn't be used."""
    side, tree = thing
    if tree[0] == "var":
        return {tree[1]: 1 if side == "right" else -1}
    if tree[0] in ("one", "bottom"):
        return {}
    if tree[0] not in ("*", "|", "-o", "~"):
        return None
    total = {}
    for part in _parts(thing):
        found = _balance(part)
        if found is None:
            return None
        for name, n in found.items():
            total[name] = total.get(name, 0) + n
    return total


class _Search:
    """uses is how often things that may be used again and again can be used on the way to each end of the proof."""

    def __init__(self):
        self.never, self.not_with = set(), {}
        self.stopped = False                               # was something left out because of uses?
        self.looped = False                                # or because it leads back to where it came from?

    def prove(self, stored, rest, new, uses, way):
        """A proof from things that may be used again, things for later, and new things. A proof is (rule, stored, things, proofs)."""
        things = rest + new
        if not new:
            return self.choose(stored, rest, uses, way)
        thing, new = new[-1], new[:-1]
        kind = _rule(thing)
        name = _name(thing)
        if kind not in _FIRST:
            return self.prove(stored, tuple(sorted(rest + (thing,), key=repr)), new, uses, way)
        if kind == "done":
            return (name, stored, things, ())
        parts = tuple(_parts(thing))
        if kind == "each":
            found = []
            for part in parts:
                found.append(self.prove(stored, rest, new + (part,), uses, way))
                if found[-1] is None:
                    return None
            return (name, stored, things, tuple(found))
        if kind == "store":
            found = self.prove(stored | {parts[0]}, rest, new, uses, way)
        else:
            found = self.prove(stored, rest, new + parts, uses, way)
        return found and (name, stored, things, (found,))

    def choose(self, stored, rest, uses, way):
        place = stored, rest
        if place in self.never or uses <= self.not_with.get(place, -1):
            self.stopped |= place not in self.never
            return None
        if place in way:                                   # if there is a proof at all, there is one without this detour
            self.looped = True
            return None
        if not stored and not _in_balance(rest):
            self.never.add(place)
            return None
        before, self.stopped, self.looped = (self.stopped, self.looped), False, False
        way = way | {place}
        for k, thing in enumerate(rest):
            if _rule(thing) != "wait" and thing not in rest[:k]:
                found = self.focus(stored, rest[:k] + rest[k + 1:], thing, uses, way)
                if found:
                    return found
        for thing in sorted(stored, key=repr):
            if _rule(thing) == "wait":
                continue
            if not uses:
                self.stopped = True
                break
            found = self.focus(stored, rest, thing, uses - 1, way)
            if found:
                return ("use " + _write(("!" if thing[0] == "left" else "?", thing[1])), stored, rest, (found,))
        if self.stopped and not self.looped:
            self.not_with[place] = uses
        elif not self.looped:
            self.never.add(place)
        self.stopped |= before[0]
        self.looped |= before[1]
        return None

    def focus(self, stored, rest, thing, uses, way):
        kind, name = _rule(thing), _name(thing)
        things = rest + (thing,)
        if kind in _FIRST or kind == "wait":
            return self.prove(stored, rest, (thing,), uses, way)
        if kind == "choose me":
            needed = ("left", thing[1])
            return ("same", stored, things, ()) if rest == (needed,) or not rest and needed in stored else None
        if kind == "alone":
            return None if rest else (name, stored, things, ())
        if kind == "never":
            return None
        parts = _parts(thing)
        if kind == "box":
            found = None if rest else self.prove(stored, (), (parts[0],), uses, way)
            return found and (name, stored, things, (found,))
        if kind == "choose":
            for part in dict.fromkeys(parts):
                found = self.focus(stored, rest, part, uses, way)
                if found:
                    return (name, stored, things, (found,))
            return None
        for one, two in _splits(rest):
            if not stored and not _in_balance(one + (parts[0],)):
                continue
            a = self.focus(stored, one, parts[0], uses, way)
            b = a and self.focus(stored, two, parts[1], uses, way)
            if b:
                return (name, stored, things, (a, b))
        return None


def _in_balance(things):
    total = {}
    for thing in things:
        found = _balance(thing)
        if found is None:
            return True
        for name, n in found.items():
            total[name] = total.get(name, 0) + n
    return not any(total.values())


def _splits(things):
    """All ways to give some of the things to one proof and the rest to another. Equal things count once."""
    kinds = {}
    for thing in things:
        kinds[thing] = kinds.get(thing, 0) + 1
    for some in product(*(range(n + 1) for n in kinds.values())):
        yield (tuple(t for t, k in zip(kinds, some) for _ in range(k)),
               tuple(t for (t, n), k in zip(kinds.items(), some) for _ in range(n - k)))


def _name(thing):
    side, tree = thing
    return f"{_CONSTANTS.get(tree[0], tree[0])} {side}"


# ---------------------------------------------------------------------------
# Checking a proof, without anything from the search
# ---------------------------------------------------------------------------

def _count(things):
    return sorted(things, key=repr)


def _check(proof):
    """Raise an AssertionError if a step doesn't follow one of the rules."""
    name, stored, things, proofs = proof
    after = [_count(p[2]) for p in proofs]
    if name.startswith("use "):
        ok = any(_write(("!" if t[0] == "left" else "?", t[1])) == name[4:] and after == [_count(things + (t,))] for t in stored)
        same = True
    elif name == "same":
        left = [t for t in things if t[0] == "left"] or [t for t in stored if t[0] == "left" and ("right", t[1]) in things]
        right = [t for t in things if t[0] == "right"]
        ok = not proofs and len(right) == 1 and len(things) <= 2 and ("left", right[0][1]) in left and right[0][1][0] == "var"
        same = True
    else:
        ok, same = False, True
        for k, thing in enumerate(things):
            if _name(thing) != name or ok:
                continue
            kind, parts, rest = _rule(thing), _parts(thing), things[:k] + things[k + 1:]
            if kind in ("both", "drop", "turn"):
                ok = after == [_count(rest + tuple(parts))]
            elif kind == "each":
                ok = after == [_count(rest + (part,)) for part in parts]
            elif kind == "choose":
                ok = after in [[_count(rest + (part,))] for part in parts]
            elif kind == "split":
                ok = len(proofs) == 2 and all(part in p[2] for part, p in zip(parts, proofs)) \
                    and _count(proofs[0][2] + proofs[1][2]) == _count(rest + tuple(parts))
            elif kind == "alone":
                ok = not rest and not proofs
            elif kind == "done":
                ok = not proofs
            elif kind == "box":
                ok = not rest and after == [[parts[0]]]
            elif kind == "store":
                ok = after == [_count(rest)] and proofs[0][1] == stored | {parts[0]}
                same = False
    assert ok, f"{name} is wrong"
    for p in proofs:
        assert not same or p[1] == stored, f"{name} changes what may be used again"
        _check(p)


def _sequent(stored, things):
    sides = {"left": [], "right": []}
    for side, tree in sorted(stored, key=repr):
        sides[side].append(_write(("!" if side == "left" else "?", tree)))
    for side, tree in things:
        sides[side].append(_write(tree))
    return f"{', '.join(sides['left'])} |- {', '.join(sides['right'])}".strip()


class LinearProof(_Wide):
    """A proof in linear logic, from what is proven down to things that are clear. LinearSequent.proof makes them."""

    __slots__ = {"_steps": ""}

    def __init__(self, steps):
        self._steps = steps

    @property
    def rule(self):
        """The rule of the last step, such as "* right" or "use !A"."""
        return self._steps[0]

    @property
    def conclusion(self):
        """What it proves, as a text."""
        return _sequent(self._steps[1], self._steps[2])

    @property
    def parts(self):
        """The proofs that the last step puts together, as a list."""
        return [LinearProof(p) for p in self._steps[3]]

    def __len__(self):
        """How many steps there are in all."""
        return 1 + sum(map(len, self.parts))

    def _lines(self, depth=0):
        yield "  " * depth + self.conclusion, self.rule
        for part in self.parts:
            yield from part._lines(depth + 1)

    def _nodes(self, way=()):
        found = {way: self.conclusion}
        for k, part in enumerate(self.parts):
            found.update(part._nodes(way + (k,)))
        return found

    def _made_by(self):        # for saving plots
        return "ProofTree", (self.conclusion, self.rule, self.parts)

    def __repr__(self):
        lines = list(self._lines())
        width = max(len(text) for text, _ in lines)
        return "\n".join(f"{text.ljust(width)}    {rule}" for text, rule in lines)


class LinearSequent:
    """What follows from what in linear logic, such as ``"coin, coin -o coffee |- coffee"``.

    Parameters
    ----------
    text : str
        Formulas with commas between them, ``|-``, and one or more formulas that should follow. Without ``|-`` nothing is given. A
        formula can have these signs, from the one that goes first to the one that goes last:

        =============  =========  ===================================================================
        ``!A``                    as many A as you like, also none
        ``?A``                    the opposite of that: ``~!~A``
        ``~A``         ``¬A``     the opposite of A: A is needed, or owed
        ``A * B``      ``A ⊗ B``  both together
        ``A & B``                 one of them, and you choose
        ``A + B``      ``A ⊕ B``  one of them, and somebody else chooses
        ``A | B``      ``A ⅋ B``  the opposite of ``~A * ~B``. Also written ``A par B``
        ``A -o B``     ``A ⊸ B``  uses up A and gives B
        =============  =========  ===================================================================

        ``1`` is nothing at all, ``top`` takes everything, ``bottom`` is ``~1``, and ``0`` is ``~top``.

    Raises
    ------
    ValueError
        If the text can't be read.

    See Also
    --------
    IntuitionisticFormula, Proposition : Logics where what is known can be used again.

    Notes
    -----
    In other logics a fact stays true when you have used it. Here everything given must be used exactly once, unless it has a ``!``.

    Without ``!`` and ``?`` there is always an answer, but it can take long. With them no method can always decide (Lincoln,
    Mitchell, Scedrov and Shankar), so there is a limit for how often such things are used, and the answer can be None.

    ``Plot().draw(proof)`` shows a proof as a tree.

    Examples
    --------
    >>> LinearSequent("coin, coin -o coffee |- coffee").is_provable()
    True
    >>> LinearSequent("coin, coin -o coffee, coin -o tea |- coffee * tea").is_provable()
    False
    >>> LinearSequent("coin, !(coin -o coffee & tea) |- coffee & tea").is_provable()
    True
    >>> LinearSequent("A * (B + C) |- (A * B) + (A * C)").proof()
    A * (B + C) |- (A * B) + (A * C)    * left
      A, B + C |- (A * B) + (A * C)     + left
        A, B |- (A * B) + (A * C)       + right
          A, B |- A * B                 * right
            A |- A                      same
            B |- B                      same
        A, C |- (A * B) + (A * C)       + right
          A, C |- A * C                 * right
            A |- A                      same
            C |- C                      same
    """

    __slots__ = {"_left": "", "_right": ""}

    def __init__(self, text):
        if not isinstance(text, str):
            raise TypeError(f"a LinearSequent needs text, not {type(text).__name__}")
        left, right = _read(text)
        self._left, self._right = tuple(left), tuple(right)

    def _look(self, uses):
        if isinstance(uses, bool) or not isinstance(uses, int) or uses < 0:
            raise ValueError("uses must be a whole number, and at least 0")
        things = tuple([("left", t) for t in self._left] + [("right", t) for t in self._right])
        search = _Search()
        for most in range(uses + 1):
            search.stopped = False
            found = search.prove(frozenset(), (), things[::-1], most, frozenset())
            if found:
                _check(found)
                return found
            if not search.stopped:
                return False
        return None

    def is_provable(self, uses=6):
        """Does it follow? True or False if that is certain. None means that no proof was found that uses the things with ``!`` on the left
        or ``?`` on the right at most so many times on the way to each of its ends."""
        found = self._look(uses)
        return bool(found) if found is not None else None

    def proof(self, uses=6):
        """A proof with its rules, or None if none was found. ``print`` shows it from what is proven down to the parts it comes from."""
        found = self._look(uses)
        return LinearProof(found) if found else None

    def one_sided(self):
        """The same with everything on the right: what was given on the left is owed there."""
        new = object.__new__(LinearSequent)
        new._left, new._right = (), tuple([t[1] if t[0] == "~" else ("~", t) for t in self._left]) + self._right
        return new

    def symbols(self):
        """The sequent as text with the signs of logic: ``A, A ⊸ B ⊢ B``."""
        return f"{', '.join(_write(t, True) for t in self._left)} ⊢ {', '.join(_write(t, True) for t in self._right)}".strip()

    def __eq__(self, other):
        return (self._left, self._right) == (other._left, other._right) if isinstance(other, LinearSequent) else NotImplemented

    def __hash__(self):
        return hash((self._left, self._right))

    def __str__(self):
        return f"{', '.join(map(_write, self._left))} |- {', '.join(map(_write, self._right))}".strip()

    def __repr__(self):
        return f"LinearSequent({str(self)!r})"

    def __reduce__(self):      # for pickle and copy
        return LinearSequent, (str(self),)
