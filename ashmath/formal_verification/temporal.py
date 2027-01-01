"""Statements about what happens over time, such as "G (asked -> F answered)"."""

import re

from ..logic.reading import _joined, _STRENGTH, _SYMBOLS, _WORDS

__all__ = ["TemporalFormula"]

# ---------------------------------------------------------------------------
# A formula is a tree like that of a Proposition, with these too:
#     ("X", a)   ("F", a)   ("G", a)   ("U", a, b)   ("W", a, b)   ("R", a, b)   ("A", a)   ("E", a)
#
# To find a path where a formula without A and E holds, it is turned into an
# automaton (Gerth, Peled, Vardi and Wolper). Each of its states has a list of
# what must be true now and what must be true from the next step on:
#     a U b   is   b, or a and then a U b again
#     a R b   is   b and a, or b and then a R b again
# "a U b" could be put off forever. So for each one there is a set of states
# where it isn't put off, and a path must come back to each set again and again.
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*(<->|<=>|->|=>|&&|\|\||[^\W\d]\w*|[01](?!\w)|\S)")
_ONE, _TWO = ("X", "F", "G", "A", "E"), ("U", "W", "R")
_KEYWORDS = {"not", "and", "or", "xor", "true", "false", *_ONE, *_TWO}


def _read(text):
    tokens, end = [], 0
    while text[end:].strip():
        found = _TOKEN.match(text, end)
        written, at = found[1], found.start(1)
        if re.fullmatch(r"[AE][XFG]+|[XFG]{2,}", written):       # AG is A G
            tokens += [(c, written, at) for c in written]
        else:
            tokens.append((_WORDS.get(written, written), written, at))
        end = found.end()
    tokens.append(("", "", len(text)))
    place = 0

    def problem():
        _, written, at = tokens[place]
        if not written:
            return ValueError(f"{text!r} ends too early" if text.strip() else "the text is empty")
        return ValueError(f"didn't expect {written!r} at place {at + 1} of {text!r}")

    def operand():
        nonlocal place
        token = tokens[place][0]
        if token == "not" or token in _ONE:
            place += 1
            if token in "AE" and tokens[place][0] == "[":             # A[p U q]
                place += 1
                tree = level(1)
                if tokens[place][0] != "]":
                    raise problem()
                place += 1
                return token, tree
            return token, operand()
        if token == "(":
            place += 1
            tree = level(1)
            if tokens[place][0] != ")":
                raise problem()
        elif token in ("true", "false"):
            tree = (token,)
        elif token.isidentifier() and token not in _KEYWORDS:
            tree = ("var", token)
        else:
            raise problem()
        place += 1
        return tree

    def until():
        nonlocal place
        first = operand()
        if tokens[place][0] in _TWO:                  # p U q U r is p U (q U r)
            op = tokens[place][0]
            place += 1
            return op, first, until()
        return first

    def level(strength):
        nonlocal place
        if strength == 6:
            return until()
        op = next(name for name, s in _STRENGTH.items() if s == strength)
        parts = [level(strength + 1)]
        while tokens[place][0] == op:
            place += 1
            parts.append(level(strength + 1))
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
    try:
        tree = level(1)
    except RecursionError:
        raise ValueError("the text has too many brackets inside each other") from None
    if place < len(tokens) - 1:
        raise problem()
    return tree


def _write(tree, symbols=False):
    op = tree[0]
    if op == "var":
        return tree[1]
    if op in ("true", "false"):
        return _SYMBOLS[op] if symbols else op
    if op in ("not", *_ONE):
        text = _write(tree[1], symbols)
        if tree[1][0] not in ("var", "true", "false", "not", *_ONE):
            text = f"({text})"
        if op == "not":
            return ("¬" if symbols else "not ") + text
        return op + text if op in "AE" and tree[1][0] in ("X", "F", "G") else f"{op} {text}" if text[0] != "(" or op not in "AE" else op + text
    texts = []
    for part in tree[1:]:
        simple = part[0] in ("var", "true", "false", "not", *_ONE)
        needed = not simple and (op in _TWO or part[0] in _TWO or op not in ("->", "<->") or _STRENGTH[part[0]] <= 2)
        texts.append(f"({_write(part, symbols)})" if needed else _write(part, symbols))
    return f" {_SYMBOLS.get(op, op) if symbols else op} ".join(texts)


def _names(tree):
    if tree[0] == "var":
        return {tree[1]}
    return set().union(*(_names(part) for part in tree[1:])) if len(tree) > 1 else set()


def simple(tree, wants=True):
    """The formula, or its opposite, with only and, or, X, U, R, A, E and ("not", variable)."""
    op = tree[0]
    if op in ("true", "false"):
        return ("true",) if (op == "true") == wants else ("false",)
    if op in ("var", "state"):
        return tree if wants else ("not", tree)
    if op == "not":
        return simple(tree[1], not wants)
    if op in ("A", "E"):
        return (op if wants else "AE"[op == "A"], simple(tree[1], wants))
    if op == "X":
        return op, simple(tree[1], wants)
    if op == "F":                                     # true U a
        return simple(("U", ("true",), tree[1]), wants)
    if op == "G":                                     # false R a
        return simple(("R", ("false",), tree[1]), wants)
    if op == "W":                                     # b R (a or b)
        return simple(("R", tree[2], ("or", tree[1], tree[2])), wants)
    if op in ("U", "R"):
        return (op if wants else "UR"[op == "U"], simple(tree[1], wants), simple(tree[2], wants))
    if op == "->":
        return _both("or" if wants else "and", [simple(tree[1], not wants), simple(tree[2], wants)])
    if op in ("<->", "xor"):
        first = tree[1]
        for other in tree[2:-1]:
            first = (op, first, other)
        last, same = tree[-1], (op == "<->") == wants
        return _both("or", [_both("and", [simple(first), simple(last, same)]), _both("and", [simple(first, False), simple(last, not same)])])
    return _both(op if wants else {"and": "or", "or": "and"}[op], [simple(part, wants) for part in tree[1:]])


def _both(op, parts):
    found, end, nothing = [], ("false",) if op == "and" else ("true",), ("true",) if op == "and" else ("false",)
    for part in _joined(op, parts)[1:]:
        if part == end:
            return end
        if part != nothing and part not in found:
            found.append(part)
    return nothing if not found else found[0] if len(found) == 1 else (op, *found)


class Automaton:
    """The states for a simple formula without A and E. State k needs what is in now[k], which are ("var", name) or the opposite, and
    goes to one of next[k]. A path must come back to each of the sets in again. It starts in one of starts."""

    def __init__(self, tree):
        self.now, self.next, self.starts, self.put_off = [], [], [], []
        numbers, todo = {}, []
        self.untils = _untils(tree, [])

        def states_for(wanted):
            """The states where all of this holds, as numbers."""
            found = []
            for now, later, off in _ways(wanted):
                key = now, later, off
                if key not in numbers:
                    numbers[key] = len(self.now)
                    self.now.append(now)
                    self.next.append(None)
                    self.put_off.append(off)
                    todo.append((numbers[key], later))
                if numbers[key] not in found:
                    found.append(numbers[key])
            return found
        self.starts = states_for(frozenset([tree]))
        while todo:
            k, later = todo.pop()
            self.next[k] = states_for(later)
        self.again = [{k for k, off in enumerate(self.put_off) if u not in off} for u in self.untils]
        # Once nothing is needed anymore, anything can come.
        self.free = {k for k, now in enumerate(self.now) if not now and self.next[k] == [k] and not self.put_off[k]}


def _untils(tree, found):
    if tree[0] == "U" and tree not in found:
        found.append(tree)
    if tree[0] not in ("var", "state", "not"):
        for part in tree[1:]:
            _untils(part, found)
    return found


def _ways(wanted):
    """Each way to make all of this true: (what must hold now, what must hold from the next step on, which untils are put off)."""
    done, todo = {}, [(tuple(wanted), frozenset(), frozenset(), frozenset(), frozenset())]
    while todo:
        left, now, later, off, seen = todo.pop()
        if not left:
            done[now, later, off] = None
            continue
        (f, *rest), op = left, left[0][0]
        rest = tuple(rest)
        if f in seen or op == "true":
            todo.append((rest, now, later, off, seen))
            continue
        seen |= {f}
        if op == "false":
            continue
        if op in ("var", "state", "not"):
            if (f[1] if op == "not" else ("not", f)) not in now:
                todo.append((rest, now | {f}, later, off, seen))
        elif op == "and":
            todo.append((f[1:] + rest, now, later, off, seen))
        elif op == "or":
            todo += [((part, *rest), now, later, off, seen) for part in f[:0:-1]]
        elif op == "X":
            todo.append((rest, now, later | {f[1]}, off, seen))
        elif op == "U":
            todo.append(((f[1], *rest), now, later | {f}, off | {f}, seen))
            todo.append(((f[2], *rest), now, later, off, seen))
        else:
            todo.append(((f[2], *rest), now, later | {f}, off, seen))
            todo.append(((f[1], f[2], *rest), now, later, off, seen))
    return [way for way in done if not any(a <= way[0] and b <= way[1] and c <= way[2] and (a, b, c) != way for a, b, c in done)]


class TemporalFormula:
    """A statement about what happens over time in a system, in the logics CTL, LTL or CTL*.

    Parameters
    ----------
    text : str
        The statement. It is made of names and

        =================================  ==================================================================
        ``X p``                            p holds in the next state
        ``F p``                            p holds now or at some later time
        ``G p``                            p holds now and always
        ``p U q``                          q holds at some time, and p holds until then
        ``p W q``                          the same, but q may never come if p holds forever
        ``p R q``                          q holds until p does, also at that time, or forever
        ``A ...``, ``E ...``               for all ways to go on, for at least one way
        ``not and or xor -> <->``          as in a Proposition
        =================================  ==================================================================

        ``AG p`` is short for ``A G p``. X, F, G, U, W, R, A and E can't be names. ``not X F G A E`` only go as far as the next name or bracket,
        and U, W and R go before ``and``.

    Raises
    ------
    ValueError
        If the text isn't such a statement.

    See Also
    --------
    TransitionSystem : Systems for which these are checked.
    ModalFormula : Statements about what must be and what can be.

    Notes
    -----
    Without an A or E in front of everything, it is about all ways to go on. If there is no A and no E at all, this is a formula of LTL. If there
    is one in front of each X, F, G, U, W and R, it is one of CTL.

    Some can only be said in one of them. ``AG EF home`` says that there is always a way home. ``G F home`` says that whatever happens, you
    come home again and again.

    Examples
    --------
    >>> TemporalFormula("G (asked -> F answered)")
    TemporalFormula('G (asked -> F answered)')
    >>> TemporalFormula("AG EF home").logic, TemporalFormula("G F home").logic, TemporalFormula("E G F home").logic
    ('CTL', 'LTL', 'CTL*')
    """

    __slots__ = {"_tree": ""}

    def __init__(self, text):
        if isinstance(text, TemporalFormula):
            self._tree = text._tree
        elif isinstance(text, str):
            self._tree = _read(text)
        else:
            raise TypeError("a TemporalFormula is made from text")

    @property
    def variables(self):
        """The names in it, in order."""
        return sorted(_names(self._tree))

    @property
    def logic(self):
        """``"CTL"``, ``"LTL"`` or ``"CTL*"``, where the last one has both. What has no time in it counts as CTL."""
        def paths(tree):
            return tree[0] in ("A", "E") or any(paths(part) for part in tree[1:] if isinstance(part, tuple))

        def is_ctl(tree):
            if tree[0] in ("A", "E"):
                return tree[1][0] in ("X", "F", "G", "U", "W", "R") and all(map(is_ctl, tree[1][1:]))
            return tree[0] not in ("X", "F", "G", "U", "W", "R") and all(is_ctl(part) for part in tree[1:] if isinstance(part, tuple))
        if is_ctl(self._tree):
            return "CTL"
        return "CTL*" if paths(self._tree) else "LTL"

    def __invert__(self):
        new = object.__new__(TemporalFormula)
        new._tree = self._tree[1] if self._tree[0] == "not" else ("not", self._tree)
        return new

    def __eq__(self, other):
        return self._tree == other._tree if isinstance(other, TemporalFormula) else NotImplemented

    def __hash__(self):
        return hash(self._tree)

    def __str__(self):
        return _write(self._tree, symbols=True)

    def __repr__(self):
        return f"TemporalFormula({_write(self._tree)!r})"
