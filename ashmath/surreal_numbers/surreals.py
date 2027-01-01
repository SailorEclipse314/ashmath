"""Surreal numbers in Conway's normal form."""

import re
from functools import total_ordering

from ..core.fraction import Fraction
from ..core.num import Num
from ..ordinal_theory.ordinals import Ordinal, omega
from . import signs as expansions

__all__ = ["Surreal"]

MOST_STEPS = 100                        # of a division, before it is taken to go on forever


@total_ordering
class Surreal:
    """A surreal number: a fraction, an ordinal, or something like w - 1, w/2, 1/w or w^(1/2).

    Parameters
    ----------
    value : int, Fraction, Ordinal, str or Surreal, optional
        A number, or text like ``"w^2*3 - w/2 + 1/3"``. The letter w stands for omega, and ω works too. Text like
        ``"{0, 1 | 2}"`` is the simplest number between two sets, as in `Surreal.between`.

    Raises
    ------
    ValueError
        If the text isn't a surreal number.

    See Also
    --------
    Ordinal : The ordinals with their usual arithmetic, where the order matters.
    Num : Real numbers with any number of digits.

    Notes
    -----
    Conway makes all numbers out of nothing. On day 0 there is only 0, which is { | }. On each later day, a new number
    goes into every gap: 1 and -1 on day 1, then 2, 1/2, -1/2 and -2. On day w come all other real numbers, w itself, and
    1/w, which is above 0 and below all fractions. And it goes on through all ordinals. birthday says when a number comes.

    Numbers are kept as a sum of ``w^y * r``, where the exponents y are surreal numbers again and get smaller. The sum must
    be finite, and each r is a fraction. So sqrt(2) and 1/(w + 1) are surreal numbers, but not here. divide gives the first
    terms of the second one.

    ``+`` and ``*`` don't depend on the order, unlike those for ordinals: 1 + w is the same as w + 1. For ordinals they are
    the same as natural_sum and natural_product. ``w**y`` is Conway's power of omega.

    Examples
    --------
    >>> w = Surreal("w")
    >>> w - 1 < w < w + 1, 1/w > 0, 1/w < Fraction(1, 1000000)
    (True, True, True)
    >>> (w + 1) * (w - 1)
    Surreal('w^2 - 1')
    >>> Surreal.between([0, 1], [2]), Surreal("{0 | 1/w}")
    (Surreal('3/2'), Surreal('1/2*w^(-1)'))
    >>> (w/2).birthday(), (w/2).sign_expansion()
    (Ordinal('w*2'), [('+', Ordinal('w')), ('-', Ordinal('w'))])
    >>> Surreal("w^(1/2)")**2 == w
    True
    """

    __slots__ = {"terms": "The pairs (exponent, coefficient), the largest exponent first. An epsilon number is its own exponent.",
                 "_epsilon": "The Ordinal, if it is an epsilon number, or None."}

    def __init__(self, value=0):
        self._epsilon = None
        if isinstance(value, str):
            value = _Reader(value).value
        if isinstance(value, tuple):
            self.terms = value
            return
        found = _surreal(value)
        if found is None:
            raise TypeError(f"can't make a Surreal from {type(value).__name__}. It needs whole numbers, fractions or ordinals")
        self.terms, self._epsilon = found.terms, found._epsilon

    # ----- making them -----

    @classmethod
    def between(cls, left=(), right=()):
        """The simplest number above all in `left` and below all in `right`, which Conway writes as {left | right}.

        Each is a list of numbers, or a single one. The simplest is the one with the earliest birthday.

        >>> Surreal.between(), Surreal.between([3]), Surreal.between([1], [Fraction(5, 4)])
        (Surreal('0'), Surreal('4'), Surreal('9/8'))
        >>> Surreal.between(omega), Surreal.between(5, omega)
        (Surreal('w + 1'), Surreal('6'))
        """
        left, right = ([_needed(x) for x in (side if isinstance(side, (list, tuple, set, frozenset)) else [side])]
                       for side in (left, right))
        low, high = max(left, default=None), min(right, default=None)
        if low is not None and high is not None and low >= high:
            raise ValueError(f"{low} on the left isn't below {high} on the right, so no number is between them")
        if (low is None or low < 0) and (high is None or high > 0):
            return cls(0)
        if low is None or low < 0:
            return -cls.between([] if high is None else [-high], [] if low is None else [-low])
        return _from_pieces(expansions.simplest(low._pieces(), None if high is None else high._pieces()))

    @classmethod
    def from_signs(cls, signs):
        """The number with this sign expansion: text such as "++-", or a list of pairs of a sign and a length, as
        sign_expansion gives it. + goes up and - goes down, each time to the simplest number there.

        >>> Surreal.from_signs("++-"), Surreal.from_signs([("+", 1), ("-", omega)])
        (Surreal('3/2'), Surreal('w^(-1)'))
        """
        pieces = [(s, 1) for s in signs] if isinstance(signs, str) else list(signs)
        if any(s not in ("+", "-") for s, _ in pieces):
            raise ValueError("each sign must be + or -")
        return _from_pieces([(s, Ordinal(x)) for s, x in pieces])

    @classmethod
    def born_by(cls, day):
        """All numbers with a birthday up to this whole number, in order. There are ``2**(day + 1) - 1`` of them.

        >>> [str(x) for x in Surreal.born_by(2)]
        ['-2', '-1', '-1/2', '0', '1/2', '1', '2']
        """
        if isinstance(day, bool) or not isinstance(day, int) or day < 0:
            raise ValueError("day must be a whole number of 0 or more")
        if day > 16:
            raise ValueError("that is more than 200,000 numbers")
        texts = [""]
        for _ in range(day):
            texts = [""] + [s + text for s in "+-" for text in texts]
        return sorted(cls(expansions.to_fraction(text)) for text in texts)

    # ----- what it is -----

    def is_real(self):
        """Is it a real number, so here a fraction?"""
        return not self.terms or len(self.terms) == 1 and not self.terms[0][0].terms

    def is_infinite(self):
        """Is it above all whole numbers, or below all negative ones?"""
        return bool(self.terms) and self.terms[0][0] > 0

    def is_infinitesimal(self):
        """Is it closer to 0 than every fraction? 0 itself counts too."""
        return not self.terms or self.terms[0][0] < 0

    def is_ordinal(self):
        """Is it an ordinal?"""
        return self._epsilon is not None or all(
            r > 0 and r.denominator == 1 and y.is_ordinal() for y, r in self.terms)

    def is_omnific_integer(self):
        """Is it one of Conway's omnific integers? They are the whole numbers among the surreal numbers, and w/2 is one too."""
        return all(y > 0 or not y.terms and r.denominator == 1 for y, r in self.terms)

    def ordinal(self):
        """The same as an Ordinal, or a ValueError if it isn't one."""
        if self._epsilon is not None:
            return self._epsilon
        if not self.is_ordinal():
            raise ValueError(f"{self} isn't an ordinal")
        return Ordinal(tuple((y.ordinal(), int(r)) for y, r in self.terms))

    def real_part(self):
        """The fraction among its terms, or 0. For a number that isn't infinite, it is the closest real number.

        >>> Surreal("w + 1/3 - 1/w").real_part()
        Fraction(1, 3)
        """
        return next((r for y, r in self.terms if not y.terms), Fraction(0))

    def floor(self):
        """The largest omnific integer that isn't above it.

        >>> Surreal("w/2 + 5/2").floor(), Surreal("3 - 1/w").floor()
        (Surreal('1/2*w + 2'), Surreal('2'))
        """
        whole = self.real_part().__floor__()
        found = Surreal(tuple(t for t in self.terms if t[0] > 0)) + whole
        return found if found <= self else found - 1

    # ----- signs and birthdays -----

    def _pieces(self):
        if self._epsilon is not None:
            return [("+", self._epsilon)]
        return expansions.of_terms([(y._pieces(), r) for y, r in self.terms])

    def birthday(self):
        """The day on which it is made, as an Ordinal. This is how many signs its sign expansion has.

        >>> [str(Surreal(x).birthday()) for x in ("3/4", "1/3", "w - 1", "1/w", "w^(1/2)")]
        ['3', 'w', 'w + 1', 'w', 'w^2']
        """
        return expansions.length(self._pieces())

    def sign_expansion(self):
        """The way to it from 0, as a list of pairs of a sign and an Ordinal that says how often it comes. At each step, + goes to
        the simplest number above and - to the simplest one below, among those that are still possible.

        Fractions such as 1/3 need endlessly many changes, which raises a ValueError. For them, signs gives the first ones.

        >>> Surreal("3/4").sign_expansion()
        [('+', Ordinal('1')), ('-', Ordinal('1')), ('+', Ordinal('1'))]
        """
        pieces = self._pieces()
        if any(sign == expansions.Repeat for sign, _ in pieces):
            raise ValueError(f"the signs of {self} change endlessly often. signs(n) gives the first n")
        return pieces

    def signs(self, count=20):
        """The first signs of its sign expansion as text, at most `count`.

        >>> Surreal("1/3").signs(10), Surreal("5/4").signs(), Surreal("1/w").signs(5)
        ('+--+-+-+-+', '++--', '+----')
        """
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a whole number of 0 or more")
        return "".join(sign * int(x) for sign, x in self._first(count))

    def _first(self, count):
        """The first signs as runs."""
        pieces = []
        for sign, x in expansions.prefix(self._pieces(), Ordinal(count)):
            pieces += x if sign == expansions.Repeat else [(sign, x)]
        return pieces

    def options(self, count=10):
        """Two lists, left and right, with {left | right} as this number: the numbers that come before it on its way from 0, below and
        above it. They are all of them if the birthday is at most `count`, and otherwise the first ones.

        >>> Surreal("3/4").options()
        ([Surreal('0'), Surreal('1/2')], [Surreal('1')])
        >>> Surreal("w").options(4)[0]
        [Surreal('0'), Surreal('1'), Surreal('2'), Surreal('3')]
        """
        text, left, right = self.signs(count), [], []
        for k, sign in enumerate(text):
            (left if sign == "+" else right).append(Surreal(expansions.to_fraction(text[:k])))
        return left, right

    # ----- comparing -----

    def __eq__(self, other):
        other = _surreal(other)
        if other is None:
            return NotImplemented
        return self is other or _compare(self, other) == 0

    def __lt__(self, other):
        other = _surreal(other)
        return NotImplemented if other is None else _compare(self, other) < 0

    def __hash__(self):
        if self.is_real():
            return hash(self.real_part())
        return hash(self.ordinal()) if self.is_ordinal() else hash(self.terms)

    def __bool__(self):
        return bool(self.terms)

    # ----- arithmetic -----

    def __add__(self, other):
        other = _surreal(other)
        return NotImplemented if other is None else _collected(self.terms + other.terms)

    __radd__ = __add__

    def __neg__(self):
        return Surreal(tuple((y, -r) for y, r in self.terms))

    def __pos__(self):
        return self

    def __abs__(self):
        return -self if self < 0 else self

    def __sub__(self, other):
        other = _surreal(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        other = _surreal(other)
        return NotImplemented if other is None else other + -self

    def __mul__(self, other):
        other = _surreal(other)
        if other is None:
            return NotImplemented
        return _collected([(y + z, r * s) for y, r in self.terms for z, s in other.terms])

    __rmul__ = __mul__

    def divide(self, other, terms=5):
        """The first terms of self / other, as a Surreal. The quotient is exact if it has no more terms than that.

        >>> Surreal(1).divide(Surreal("w + 1"), 3)
        Surreal('w^(-1) - w^(-2) + w^(-3)')
        """
        if isinstance(terms, bool) or not isinstance(terms, int) or terms < 1:
            raise ValueError("terms must be a whole number of 1 or more")
        return _divided(self, _needed(other), terms)[0]

    def __truediv__(self, other):
        other = _surreal(other)
        if other is None:
            return NotImplemented
        quotient, rest = _divided(self, other, MOST_STEPS)
        if rest:
            raise ValueError(f"({self})/({other}) has endlessly many terms. divide gives the first ones")
        return quotient

    def __rtruediv__(self, other):
        other = _surreal(other)
        return NotImplemented if other is None else other / self

    def __pow__(self, other):
        other = _surreal(other)
        if other is None:
            return NotImplemented
        if other.is_real() and other.real_part().denominator == 1:
            n = int(other.real_part())
            if n < 0:
                return 1 / self ** -n
            result, square = Surreal(1), self
            while n:
                if n & 1:
                    result = result * square
                n >>= 1
                if n:
                    square = square * square
            return result
        if len(self.terms) != 1 or self < 0:
            raise ValueError("only a single term above 0, such as w^2*4, can have a power that isn't a whole number")
        y, r = self.terms[0]
        if r != 1:
            r = _exact_power(r, other.real_part()) if other.is_real() else None
            if r is None:
                raise ValueError(f"{self} to the power of {other} needs a coefficient that isn't a fraction")
        return _monomial(y * other, r)

    def __rpow__(self, other):
        other = _surreal(other)
        return NotImplemented if other is None else other ** self

    # ----- text -----

    def __str__(self):
        text = ""
        for y, r in self.terms:
            size = abs(r)
            if not y.terms:
                part = str(size)
            else:
                part = str(y._epsilon) if y._epsilon is not None else "w" if y == 1 else \
                    f"w^{y}" if re.fullmatch(r"\w+", str(y)) else f"w^({y})"
                part = part if size == 1 else f"{size}*{part}"
            text += (" - " if r < 0 else " + ") + part if text else ("-" if r < 0 else "") + part
        return text or "0"

    def __repr__(self):
        return f"Surreal('{self}')"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _surreal(x):
    """x as a Surreal, or None if it isn't a kind of number that has an exact one."""
    if isinstance(x, Surreal):
        return x
    if isinstance(x, Ordinal):
        if x.arguments:
            new = object.__new__(Surreal)
            new._epsilon, new.terms = x, ()
            new.terms = ((new, Fraction(1)),)
            return new
        return Surreal(tuple((_surreal(e), Fraction(c)) for e, c in x.terms))
    if isinstance(x, Num) and x.is_integer():
        x = int(x)
    if isinstance(x, bool) or not isinstance(x, (int, float, Fraction)):
        return None
    try:
        x = Fraction(x)
    except (ValueError, OverflowError):
        return None
    return Surreal(((Surreal(()), x),) if x else ())


def _needed(x):
    found = Surreal(x) if isinstance(x, str) else _surreal(x)
    if found is None:
        raise TypeError(f"this needs a surreal number, not {type(x).__name__}")
    return found


def _monomial(y, r=Fraction(1)):
    """w^y * r."""
    return y if y._epsilon is not None and r == 1 else Surreal(((y, r),))


def _exact_power(r, power):
    """r ** power for fractions, if that is a fraction again, or None."""
    parts = []
    for n in (r.numerator, r.denominator):
        low, high = 1, 1 << n.bit_length() // power.denominator + 1
        while low < high:                                 # the root of n, rounded down
            middle = (low + high + 1) // 2
            low, high = (middle, high) if middle ** power.denominator <= n else (low, middle - 1)
        if low ** power.denominator != n:
            return None
        parts.append(low)
    return Fraction(*parts) ** power.numerator


def _collected(terms):
    """The sum of these terms, in any order."""
    found = {}
    for y, r in terms:
        found[y] = found.get(y, 0) + r
    kept = tuple((y, found[y]) for y in sorted(found, reverse=True) if found[y])
    return _monomial(*kept[0]) if len(kept) == 1 else Surreal(kept)


def _compare(x, y):
    """-1, 0 or 1."""
    if x is y:
        return 0
    if x._epsilon is not None and y._epsilon is not None:
        return (x._epsilon > y._epsilon) - (x._epsilon < y._epsilon)
    for (a, r), (b, s) in zip(x.terms, y.terms):
        order = _compare(a, b)
        if order:                                         # the larger exponent decides, by the sign of its coefficient
            return (1 if r > 0 else -1) if order > 0 else (-1 if s > 0 else 1)
        if r != s:
            return 1 if r > s else -1
    n = min(len(x.terms), len(y.terms))
    if len(x.terms) > n:
        return 1 if x.terms[n][1] > 0 else -1
    if len(y.terms) > n:
        return -1 if y.terms[n][1] > 0 else 1
    return 0


def _divided(x, y, steps):
    """(the first terms of x/y, what is left of x)"""
    if not y.terms:
        raise ZeroDivisionError("a surreal number can't be divided by 0")
    found = []
    (z, s), rest = y.terms[0], x
    while rest.terms and len(found) < steps:
        a, r = rest.terms[0]
        term = _monomial(a - z, r / s)
        found += term.terms
        rest = rest - term * y
    return _collected(found), rest


def _from_pieces(pieces):
    pieces = expansions.joined(pieces)
    if len(pieces) < 2:
        size = _surreal(pieces[0][1]) if pieces else Surreal(0)
        return -size if pieces and pieces[0][0] == "-" else size
    return _collected([(_from_pieces(y), r) for y, r in expansions.to_terms(pieces)])


class _Reader:
    """Reads text, from loosest to tightest: + and -, then * and /, then a minus in front, then ^."""

    def __init__(self, text):
        self.text = text
        self.tokens = re.findall(
            r"\d+\.\d+|\d+|(?:phi|φ|veblen)\s*\([^()]*(?:\([^()]*\)[^()]*)*\)|(?:epsilon|zeta|Gamma|[eεζΓ])_?(?:[\d₀-₉]+|w|\([^()]*\))"
            r"|omega|[wω]|\*\*|\S", text)
        self.value = self.total()
        if self.tokens:
            self.fail()

    def fail(self):
        raise ValueError(f"{self.text!r} isn't a surreal number")

    def next(self, *signs):
        """Takes the next token if it is one of these."""
        return self.tokens.pop(0) if self.tokens and self.tokens[0] in signs else ""

    def total(self):
        value = self.product()
        while True:
            sign = self.next("+", "-")
            if not sign:
                return value
            value = value + self.product() if sign == "+" else value - self.product()

    def product(self):
        value = self.signed()
        while True:
            sign = self.next("*", "·", "/")
            if not sign:
                return value
            value = value / self.signed() if sign == "/" else value * self.signed()

    def signed(self):
        if self.next("-"):
            return -self.signed()
        base = self.one()
        return base ** self.signed() if self.next("^", "**") else base

    def one(self):
        if not self.tokens:
            self.fail()
        if self.next("("):
            value = self.total()
            if not self.next(")"):
                self.fail()
            return value
        if self.next("{"):
            left = self.numbers("|")
            return Surreal.between(left, self.numbers("}"))
        token = self.tokens.pop(0)
        if token[0].isdigit():
            return Surreal(Fraction(token))
        if token in ("w", "ω", "omega"):
            return Surreal(omega)
        if len(token) > 1:
            return Surreal(Ordinal(token))
        self.fail()

    def numbers(self, end):
        if self.next(end):
            return []
        found = [self.total()]
        while self.next(","):
            found.append(self.total())
        if not self.next(end):
            self.fail()
        return found
