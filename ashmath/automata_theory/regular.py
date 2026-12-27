"""Regular expressions, as in formal languages: only letters, choices, one after another, and repeats."""

from .words import _in_order, _letters

__all__ = ["RegularExpression"]

NOTHING = ("nothing",)               # no word at all
EMPTY = ("empty",)                   # the word without letters
_SPECIAL = set("|*+?.()[]{}\\∅ε")


class RegularExpression:
    r"""A regular expression: a short text for a set of words.

    Parameters
    ----------
    text : str
        Letters stand for themselves. ``xy`` is x and then y, ``x|y`` is x or y, ``x*`` any number of x, also none, ``x+`` at
        least one, ``x?`` one or none, ``x{3}`` three, ``x{2,4}`` two to four and ``x{2,}`` two or more. ``[a-cx]`` is one of these
        letters, ``[^ab]`` any other one, and ``.`` any letter. ``ε`` is the word without letters, as is ``()``, and ``∅`` no
        word at all. A backslash takes the meaning from the next sign.
    alphabet : iterable, optional
        All letters, for ``.`` and ``[^ab]``. Without it, these are the letters in the text and in the words that you ask about.

    Raises
    ------
    ValueError
        If the text isn't a regular expression.

    See Also
    --------
    FiniteAutomaton : A machine that accepts the same words.

    Notes
    -----
    A word matches only as a whole. Python's own module re looks for texts in other texts, and has more signs, some of
    which go beyond regular languages.

    ``r | s`` and ``r + s`` are the expressions for either one, and for one after the other.

    Examples
    --------
    >>> r = RegularExpression("(a|b)*abb")
    >>> r.matches("babb"), r.matches("abba")
    (True, False)
    >>> r.automaton().minimal()
    <finite automaton with 4 states over {a, b}>
    >>> r.derivative("a")
    RegularExpression('(a|b)*abb|bb')
    >>> RegularExpression("(a*b*)*").is_equivalent("(a|b)*")
    True
    >>> RegularExpression("a(ba)*").words(3)
    ['a', 'aba', 'ababa']
    """

    __slots__ = {"_tree": "", "_alphabet": "", "_known": ""}

    def __init__(self, text, alphabet=None):
        if isinstance(text, RegularExpression):
            self._tree, self._alphabet = text._tree, text._alphabet
        elif isinstance(text, str):
            self._tree, self._alphabet = _Reader(text).all(), None
        else:
            raise TypeError(f"a regular expression is a text, not {type(text).__name__}")
        if alphabet is not None:
            self._alphabet = tuple(dict.fromkeys(alphabet))
            if not set(_letters_in(self._tree)) <= set(self._alphabet):
                raise ValueError("the text has letters that aren't in the alphabet")
        self._known = {}

    @classmethod
    def _of(cls, tree, alphabet=None):
        new = object.__new__(cls)
        new._tree, new._alphabet, new._known = tree, alphabet and tuple(alphabet), {}
        return new

    @property
    def alphabet(self):
        """All letters, as a tuple."""
        return self._alphabet if self._alphabet is not None else tuple(_in_order(_letters_in(self._tree)))

    def matches(self, word):
        """Is the whole word one of those that it stands for?"""
        word = _letters(word)
        return self._machine(word).accepts(word)

    __contains__ = matches

    def _machine(self, more=()):
        """The automaton, if needed with more letters."""
        letters = self.alphabet
        if self._alphabet is None:
            letters += tuple(_in_order(set(more) - set(letters)))
        if letters not in self._known:
            self._known[letters] = _positions(self._tree, letters)
        return self._known[letters]

    def automaton(self):
        """A `FiniteAutomaton` for the same words. It has a state for each letter in the text, and one more to start.
        minimal() makes it deterministic and as small as possible."""
        return self._machine()

    def words(self, count=10):
        """The first words as a list, the short ones first. count=None gives all of them, if there are finitely many."""
        return self.automaton().words(count)

    def derivative(self, letter):
        """What can come after this letter at the start (Brzozowski's derivative)."""
        letters = set(self.alphabet) | {letter} if self._alphabet is None else set(self.alphabet)
        return RegularExpression._of(_derived(self._tree, letter, letters), self._alphabet)

    def is_equivalent(self, other):
        """Does the other one, or its text, stand for the same words?"""
        other = _expression(other)
        letters = self.alphabet + other.alphabet
        return self._machine(letters).is_equivalent(other._machine(letters))

    def star(self):
        """Any number of these words one after the other, also none."""
        return RegularExpression._of(_repeated(self._tree), self._alphabet)

    def reverse(self):
        """The words read backward."""
        return RegularExpression._of(_backward(self._tree), self._alphabet)

    def _with(self, other, how):
        other = _expression(other)
        letters = None if self._alphabet is None and other._alphabet is None else \
            tuple(dict.fromkeys(self.alphabet + other.alphabet))
        return RegularExpression._of(how(self._tree, other._tree), letters)

    def __or__(self, other):
        return self._with(other, _either)

    def __add__(self, other):
        return self._with(other, _in_a_row)

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, RegularExpression) else NotImplemented

    def __hash__(self):
        return hash(self._tree)

    def __str__(self):
        return _write(self._tree)[0]

    def __repr__(self):
        return f"RegularExpression({str(self)!r})"


def _expression(x):
    if isinstance(x, (str, RegularExpression)):
        return RegularExpression(x)
    raise TypeError(f"this needs a RegularExpression or its text, not {type(x).__name__}")


# ---------------------------------------------------------------------------
# Trees: ("letter", a), ("one", set, is it one of them or any other?), ("or", ...), ("row", ...), ("star", x)
# ---------------------------------------------------------------------------

def _either(*parts):
    """One of these, written shortly."""
    flat = []
    for part in parts:
        flat += [p for p in (part[1:] if part[0] == "or" else (part,)) if p != NOTHING and p not in flat]
    if EMPTY in flat and any(p != EMPTY and _may_be_empty(p) for p in flat):
        flat.remove(EMPTY)
    if EMPTY in flat:                                      # ε|xx* is x*
        for k, p in enumerate(flat):
            if p[0] == "row" and len(p) == 3 and ("star", p[1]) == p[2]:
                flat[k] = p[2]
                flat.remove(EMPTY)
                break
    return NOTHING if not flat else flat[0] if len(flat) == 1 else ("or", *flat)


def _in_a_row(*parts):
    flat = []
    for part in parts:
        if part == NOTHING:
            return NOTHING
        for p in part[1:] if part[0] == "row" else (part,):
            if p != EMPTY and not (flat and p[0] == "star" and flat[-1] == p):          # x*x* is x*
                flat.append(p)
    return EMPTY if not flat else flat[0] if len(flat) == 1 else ("row", *flat)


def _repeated(part):
    if part in (NOTHING, EMPTY):
        return EMPTY
    if part[0] == "star":
        return part
    if part[0] == "or":                                    # (ε|x|y*)* is (x|y)*
        inside = _either(*[p[1] if p[0] == "star" else p for p in part[1:] if p != EMPTY])
        return _repeated(inside) if inside != part else ("star", part)
    return ("star", part)


def _may_be_empty(tree):
    kind = tree[0]
    if kind in ("empty", "star"):
        return True
    return any(map(_may_be_empty, tree[1:])) if kind == "or" else kind == "row" and all(map(_may_be_empty, tree[1:]))


def _letters_in(tree):
    if tree[0] == "letter":
        return [tree[1]]
    if tree[0] == "one":
        return list(tree[1])
    return [a for part in tree[1:] for a in _letters_in(part)]


def _fits(tree, a):
    return a == tree[1] if tree[0] == "letter" else (a in tree[1]) == tree[2]


def _derived(tree, a, letters):
    kind = tree[0]
    if kind in ("letter", "one"):
        return EMPTY if a in letters and _fits(tree, a) else NOTHING
    if kind == "or":
        return _either(*[_derived(p, a, letters) for p in tree[1:]])
    if kind == "star":
        return _in_a_row(_derived(tree[1], a, letters), tree)
    if kind == "row":
        found = NOTHING
        for k, p in enumerate(tree[1:], 1):
            found = _either(found, _in_a_row(_derived(p, a, letters), *tree[k + 1:]))
            if not _may_be_empty(p):
                break
        return found
    return NOTHING


def _backward(tree):
    if tree[0] == "row":
        return ("row", *map(_backward, tree[:0:-1]))
    return (tree[0], *map(_backward, tree[1:])) if tree[0] in ("or", "star") else tree


def _positions(tree, letters):
    """Glushkov's automaton: a state for each place of a letter, which it is in after it has read that letter."""
    from .finite import FiniteAutomaton
    places, after = [None], {}

    def look(tree):
        """(can it be empty?, the places where it can start, and where it can end)"""
        kind = tree[0]
        if kind in ("letter", "one"):
            places.append(tree)
            return False, [len(places) - 1], [len(places) - 1]
        if kind == "or":
            found = list(map(look, tree[1:]))
            return any(f[0] for f in found), [i for f in found for i in f[1]], [i for f in found for i in f[2]]
        if kind == "star":
            _, first, last = look(tree[1])
            for i in last:
                after.setdefault(i, set()).update(first)
            return True, first, last
        if kind == "row":
            empty, first, last = True, [], []
            for part in tree[1:]:
                e, f, l = look(part)
                for i in last:
                    after.setdefault(i, set()).update(f)
                first, last = first + f if empty else first, last + l if e else l
                empty = empty and e
            return empty, first, last
        return kind == "empty", [], []

    empty, first, last = look(tree)
    after[0] = first
    moves = [(i, a, j) for i, some in after.items() for j in some for a in letters if _fits(places[j], a)]
    return FiniteAutomaton._of(len(places), letters, moves, [0], last + [0] * empty)


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _shown(a):
    a = str(a)
    return "\\" + a if a in _SPECIAL else a


def _write(tree):
    """The text, and how strongly it holds together: 0 for |, 1 for a row, 2 for one thing."""
    kind = tree[0]
    if kind == "letter":
        return _shown(tree[1]), 2
    if kind == "one":
        if not tree[1]:
            return ("∅" if tree[2] else "."), 2
        return "[" + "^" * (not tree[2]) + "".join("\\" + c if c in "\\]^-" else c for c in _in_order(map(str, tree[1]))) + "]", 2
    if kind in ("empty", "nothing"):
        return ("ε" if kind == "empty" else "∅"), 2
    if kind == "star":
        return _single(tree[1]) + "*", 2
    if kind == "or":
        if EMPTY in tree:
            rest = tuple(p for p in tree if p != EMPTY)
            return _single(rest[1] if len(rest) == 2 else rest) + "?", 2
        return "|".join(_write(p)[0] for p in tree[1:]), 0
    texts, parts, k = [], tree[1:], 0
    while k < len(parts):
        if k + 1 < len(parts) and parts[k + 1] == ("star", parts[k]):       # xx* is x+
            texts.append(_single(parts[k]) + "+")
            k += 2
            continue
        text, strength = _write(parts[k])
        texts.append(text if strength else f"({text})")
        k += 1
    return "".join(texts), 1 if len(texts) > 1 else 2


def _single(tree):
    text, strength = _write(tree)
    return text if strength == 2 and text[-1] not in "*+?" or len(text) == 1 or text[:-1] == "\\" else f"({text})"


class _Reader:
    """Reads a regular expression."""

    def __init__(self, text):
        self.text, self.place = text, 0

    def problem(self, what=None):
        if what is None:
            what = f"didn't expect {self.text[self.place]!r} at place {self.place + 1}" if self.place < len(self.text) \
                else "it ends too early"
        return ValueError(f"{self.text!r} isn't a regular expression: {what}")

    def peek(self):
        return self.text[self.place] if self.place < len(self.text) else ""

    def take(self):
        if self.place >= len(self.text):
            raise self.problem()
        self.place += 1
        return self.text[self.place - 1]

    def all(self):
        tree = self.choice()
        if self.peek():
            raise self.problem()
        return tree

    def choice(self):
        parts = [self.row()]
        while self.peek() == "|":
            self.take()
            parts.append(self.row())
        return _either(*parts) if len(parts) > 1 else parts[0]

    def row(self):
        parts = []
        while self.peek() and self.peek() not in "|)":
            parts.append(self.repeat())
        return _in_a_row(*parts)

    def repeat(self):
        tree = self.one()
        while self.peek() and self.peek() in "*+?{":
            sign = self.take()
            if sign == "*":
                tree = _repeated(tree)
            elif sign == "+":
                tree = _in_a_row(tree, _repeated(tree))
            elif sign == "?":
                tree = _either(tree, EMPTY)
            else:
                low, high = self.bounds()
                more = [_repeated(tree)] if high is None else [_either(tree, EMPTY)] * (high - low)
                tree = _in_a_row(*[tree] * low + more)
        return tree

    def bounds(self):
        end = self.text.find("}", self.place)
        low, comma, high = self.text[self.place:end].partition(",") if end >= 0 else ("", "", "")
        if not low.strip().isdigit() or high.strip() and not high.strip().isdigit():
            raise self.problem("after { it needs numbers such as {3}, {2,4} or {2,}")
        self.place = end + 1
        low, high = int(low), int(low) if not comma else int(high) if high.strip() else None
        if high is not None and high < low:
            raise self.problem(f"{{{low},{high}}} has the larger number first")
        return low, high

    def one(self):
        sign = self.take()
        if sign == "(":
            tree = self.choice()
            if self.take() != ")":
                raise self.problem("a bracket isn't closed")
            return tree
        if sign == "[":
            return self.letters()
        if sign == "\\":
            return ("letter", self.take())
        if sign == ".":
            return ("one", frozenset(), False)
        if sign in "ε∅":
            return EMPTY if sign == "ε" else NOTHING
        if sign in _SPECIAL:
            self.place -= 1
            raise self.problem()
        return ("letter", sign)

    def letters(self):
        other, found = False, []
        if self.peek() == "^":
            self.take()
            other = True
        while self.peek() != "]":
            low = self.take()
            if low == "\\":
                low = self.take()
            if self.peek() == "-" and self.text[self.place + 1:self.place + 2] not in ("]", ""):
                self.take()
                high = self.take()
                if high == "\\":
                    high = self.take()
                if high < low:
                    raise self.problem(f"{low}-{high} goes backward")
                found += map(chr, range(ord(low), ord(high) + 1))
            else:
                found.append(low)
        self.take()
        if len(found) == 1 and not other:
            return ("letter", found[0])
        return NOTHING if not found and not other else ("one", frozenset(found), not other)
