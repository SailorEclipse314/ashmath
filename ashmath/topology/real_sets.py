"""Point-set topology on the real line, for sets made of finitely many intervals."""

from ..calculus.series import _infinite, inf
from ..core.num import Num

__all__ = ["RealSet"]

# A set is a list of cuts in the line, where it starts, stops, starts, stops, ... A cut is
# (0, x, 0) just before the number x or (0, x, 1) just after it, so [a, b) goes from (0, a, 0)
# to (0, b, 0). These are the two ends of the line:
_START, _END = (-1, 0, 0), (1, 0, 0)


def _end(x, after):
    """The cut just before or after x."""
    if isinstance(x, str):
        x = x.strip()
        if x in ("inf", "+inf", "-inf"):
            x = -inf if x[0] == "-" else inf
        elif "/" in x:
            top, bottom = x.split("/", 1)
            x = Num(top) / Num(bottom)
    if _infinite(x):
        return _END if _infinite(x) > 0 else _START
    x = Num(x)
    if not x.is_real():
        raise ValueError(f"{x} is not a real number")
    return 0, x, after


def _joined(pairs):
    """The cuts of the union of these (start, stop)."""
    cuts = []
    for start, stop in sorted(pairs):
        if cuts and start <= cuts[-1]:
            cuts[-1] = max(cuts[-1], stop)
        else:
            cuts += [start, stop]
    return cuts


class RealSet:
    """A set of real numbers, made of intervals and single points.

    Parameters
    ----------
    *pieces : str or number
        Intervals like "[0, 1)" or "(-inf, 1/3]", and numbers for single points. A round bracket
        leaves the end out, and a square one takes it in.

    Raises
    ------
    ValueError
        If a piece isn't an interval or a real number.

    See Also
    --------
    FiniteSpace : Topological spaces with a few points.
    Interval : Numbers with an error bound, which is something else.

    Notes
    -----
    ``x in S``, ``S | T``, ``S & T`` and ``S - T`` work as for sets. ``S ^ T`` has the numbers in
    only one of them, ``~S`` all other numbers, and ``S <= T`` says if all of S is in T.

    RealSet.interval(0, pi(), "[)") takes ends that aren't text. RealSet() is the empty set. The
    ends are Nums, so pi() and 1/3 are rounded.

    Examples
    --------
    >>> S = RealSet("[0, 1)", "(1, 2]", 5)
    >>> S
    RealSet('[0, 1)', '(1, 2]', '{5}')
    >>> S.closure()
    RealSet('[0, 2]', '{5}')
    >>> S.interior()
    RealSet('(0, 1)', '(1, 2)')
    >>> S.boundary()
    RealSet('{0}', '{1}', '{2}', '{5}')
    >>> S.is_compact(), S.is_connected()
    (False, False)
    >>> S.length()
    Num('2')
    >>> S & RealSet("(0.5, 5]")
    RealSet('(0.5, 1)', '(1, 2]', '{5}')
    """

    def __init__(self, *pieces):
        self._cuts = _joined([pair for p in pieces for pair in self._read(p)])

    @staticmethod
    def _read(piece):
        """The (start, stop) of a piece. There can be several in a text with | between them."""
        if isinstance(piece, RealSet):
            return piece._pairs()
        if not isinstance(piece, str):
            pair = _end(piece, 0), _end(piece, 1)
            if pair[0][0]:
                raise ValueError("inf is not a real number")
            return [pair]
        if "|" in piece:
            return [pair for p in piece.split("|") for pair in RealSet._read(p)]
        text = piece.strip()
        if text[:1] == "{" and text[-1:] == "}":
            return [pair for x in text[1:-1].split(",") if x.strip() for pair in RealSet._read(x)]
        if text[:1] in ("(", "[") and text[-1:] in (")", "]"):
            ends = text[1:-1].split(",")
            if len(ends) != 2:
                raise ValueError(f"an interval needs two ends, like \"[0, 1)\", not {piece!r}")
            return RealSet.interval(ends[0], ends[1], text[0] + text[-1])._pairs()
        pair = _end(text, 0), _end(text, 1)
        if pair[0][0]:
            raise ValueError("inf is not a real number")
        return [pair]

    @classmethod
    def _make(cls, pairs):
        self = object.__new__(cls)
        self._cuts = _joined(pairs)
        return self

    @classmethod
    def interval(cls, lower, upper, brackets="()"):
        """The numbers from lower to upper. brackets is "()", "[]", "[)" or "(]"."""
        if brackets not in ("()", "[]", "[)", "(]"):
            raise ValueError('the brackets must be "()", "[]", "[)" or "(]"')
        start, stop = _end(lower, int(brackets[0] == "(")), _end(upper, int(brackets[1] == "]"))
        if (start[0] and brackets[0] == "[") or (stop[0] and brackets[1] == "]"):
            raise ValueError("inf is not a real number, so it needs a round bracket")
        if start[:2] > stop[:2]:
            raise ValueError("the lower end must come first")
        return cls._make([(start, stop)] if start < stop else [])

    def _pairs(self):
        return list(zip(self._cuts[::2], self._cuts[1::2]))

    # ---- as sets ----

    @staticmethod
    def _other(x):
        return x if isinstance(x, RealSet) else None

    def __contains__(self, x):
        here = _end(x, 0)
        return not here[0] and any(a <= here < b for a, b in self._pairs())

    def __bool__(self):
        """Is there anything in it?"""
        return bool(self._cuts)

    def __eq__(self, other):
        return self._cuts == other._cuts if isinstance(other, RealSet) else NotImplemented

    def __hash__(self):
        return hash(tuple(self._cuts))

    def __or__(self, other):
        if self._other(other) is None:
            return NotImplemented
        return self._make(self._pairs() + other._pairs())

    def __invert__(self):
        cuts = [_START] + self._cuts + [_END]
        return self._make([(a, b) for a, b in zip(cuts[::2], cuts[1::2]) if a != b])

    def __and__(self, other):
        if self._other(other) is None:
            return NotImplemented
        return ~(~self | ~other)

    def __sub__(self, other):
        if self._other(other) is None:
            return NotImplemented
        return self & ~other

    def __xor__(self, other):
        if self._other(other) is None:
            return NotImplemented
        return (self - other) | (other - self)

    def __le__(self, other):
        if self._other(other) is None:
            return NotImplemented
        return not self - other

    def __lt__(self, other):
        if self._other(other) is None:
            return NotImplemented
        return self <= other and self != other

    def __ge__(self, other):
        return NotImplemented if self._other(other) is None else other <= self

    def __gt__(self, other):
        return NotImplemented if self._other(other) is None else other < self

    def _texts(self):
        out = []
        for a, b in self._pairs():
            if not a[0] and not b[0] and a[1] == b[1]:
                out.append(f"{{{a[1]}}}")
            else:
                left = "(-inf" if a[0] else f"{'(' if a[2] else '['}{a[1]}"
                right = "inf)" if b[0] else f"{b[1]}{']' if b[2] else ')'}"
                out.append(f"{left}, {right}")
        return out

    def __str__(self):
        return " | ".join(self._texts()) or "{}"

    def __repr__(self):
        return f"RealSet({', '.join(map(repr, self._texts()))})"

    # ---- topology ----

    def interior(self):
        """The largest open set in it."""
        pairs = [(a if a[0] else (0, a[1], 1), b if b[0] else (0, b[1], 0)) for a, b in self._pairs()]
        return self._make([(a, b) for a, b in pairs if a < b])

    def closure(self):
        """The smallest closed set with it inside."""
        return self._make([(a if a[0] else (0, a[1], 0), b if b[0] else (0, b[1], 1))
                           for a, b in self._pairs()])

    def boundary(self):
        """The points with numbers from the set and from outside it as close as you like."""
        return self.closure() - self.interior()

    def limit_points(self):
        """The points with other points of the set as close as you like."""
        return self.interior().closure()

    def isolated_points(self):
        """The points of the set with no others near them."""
        return self - self.limit_points()

    def is_open(self):
        """Has every number in it some room on both sides?"""
        return self == self.interior()

    def is_closed(self):
        """Does it have all of its boundary?"""
        return self == self.closure()

    def is_dense(self):
        """Is there some of it near every real number?"""
        return self.closure()._cuts == [_START, _END]

    def is_bounded(self):
        """Is there a limit to how large its numbers are, on both sides?"""
        return not self._cuts or not (self._cuts[0][0] or self._cuts[-1][0])

    def is_compact(self):
        """Does every cover by open sets have a finite part that still covers it? For real
        numbers that means closed and bounded (the Heine-Borel theorem)."""
        return self.is_closed() and self.is_bounded()

    def components(self):
        """The separate pieces, from left to right, each a RealSet."""
        return [self._make([pair]) for pair in self._pairs()]

    def is_connected(self):
        """Is it in one piece? (The empty set has none, so it doesn't count.)"""
        return len(self._cuts) == 2

    def _bound(self, cut):
        return cut[1] if not cut[0] else inf if cut[0] > 0 else -inf

    @property
    def lower(self):
        """The infimum: the largest number that nothing in the set is below."""
        if not self._cuts:
            raise ValueError("the empty set has no lower end")
        return self._bound(self._cuts[0])

    @property
    def upper(self):
        """The supremum: the smallest number that nothing in the set is above."""
        if not self._cuts:
            raise ValueError("the empty set has no upper end")
        return self._bound(self._cuts[-1])

    def length(self):
        """The lengths of all its pieces together, which can be inf."""
        if not self.is_bounded():
            return inf
        return sum((b[1] - a[1] for a, b in self._pairs()), Num(0))
