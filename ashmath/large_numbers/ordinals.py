"""Ordinals below epsilon_0, for the levels of the fast-growing hierarchy."""

import re
from functools import total_ordering

from ..core.num import Num

__all__ = ["Ordinal", "omega"]


@total_ordering
class Ordinal:
    """An ordinal below epsilon_0: the whole numbers, then w, w + 1, ..., w*2, ..., w**2, ..., w**w, ...

    Parameters
    ----------
    value : int, str or Ordinal, optional
        A whole number of 0 or more, or text like ``"w^2*3 + w + 1"``. The letter w stands for omega,
        and ω works too.

    Raises
    ------
    ValueError
        If the text isn't an ordinal, or the number is below 0.

    See Also
    --------
    omega : The first ordinal after all whole numbers.
    fast_growing : Uses them as levels.

    Notes
    -----
    They are kept in Cantor normal form, a sum of powers of omega that get smaller. ``+``, ``*`` and
    ``**`` are the usual ones for ordinals, where the order matters: 1 + omega is omega, but omega + 1
    is larger. The base of ``**`` must be omega, or the exponent a whole number.

    Examples
    --------
    >>> omega + 1 > omega
    True
    >>> 1 + omega
    Ordinal('w')
    >>> (omega + 1) * 2
    Ordinal('w*2 + 1')
    >>> Ordinal("w^w + w^2*3") == omega**omega + omega**2 * 3
    True
    """

    __slots__ = {"terms": "The pairs (exponent, coefficient) of the powers of omega, the largest first."}

    def __init__(self, value=0):
        if isinstance(value, Ordinal):
            terms = value.terms
        elif isinstance(value, str):
            terms = _read(value).terms
        elif isinstance(value, tuple):
            terms = value
        else:
            if isinstance(value, Num) and value.is_integer():
                value = int(value)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"can't make an Ordinal from {type(value).__name__}")
            if value < 0:
                raise ValueError("an ordinal can't be below 0")
            terms = ((Ordinal(()), value),) if value else ()
        self.terms = terms

    def _key(self):
        return tuple((e._key(), c) for e, c in self.terms)

    def __eq__(self, other):
        other = _ordinal(other)
        return NotImplemented if other is None else self.terms == other.terms

    def __lt__(self, other):
        other = _ordinal(other)
        return NotImplemented if other is None else self._key() < other._key()

    def __hash__(self):
        return hash(int(self) if self.is_finite() else self.terms)

    def __int__(self):
        if not self.is_finite():
            raise ValueError(f"{self} isn't finite")
        return self.terms[0][1] if self.terms else 0

    def is_finite(self):
        """Is it a whole number?"""
        return not self.terms or not self.terms[0][0].terms

    def is_limit(self):
        """Is it a limit, so neither 0 nor one more than another ordinal?"""
        return bool(self.terms) and bool(self.terms[-1][0].terms)

    def step(self, n):
        """Step n of the sequence that goes up to this limit (the Wainer hierarchy).

        For w it is n, for w**(a + 1) it is w**a * n, and for w**a with a limit a it is w**(step n of a).
        For a sum, only the last term changes."""
        if not self.is_limit():
            raise ValueError(f"{self} isn't a limit")
        *rest, (exponent, c) = self.terms
        rest = Ordinal(tuple(rest) + (((exponent, c - 1),) if c > 1 else ()))
        if exponent.is_limit():
            return rest + _power(exponent.step(n))
        return rest + _power(exponent._before()) * n

    def _before(self):
        """The ordinal one below, for one that isn't a limit."""
        *rest, (exponent, c) = self.terms
        return Ordinal(tuple(rest) + (((exponent, c - 1),) if c > 1 else ()))

    def _coefficients(self):
        """The coefficients of 1, w, w**2, ... or None from w**w on."""
        if not all(e.is_finite() for e, _ in self.terms):
            return None
        found = {int(e): c for e, c in self.terms}
        if found and max(found) > 1000:
            return None
        return tuple(found.get(i, 0) for i in range(max(found) + 1)) if found else ()

    def __add__(self, other):
        other = _ordinal(other)
        if other is None:
            return NotImplemented
        if not other.terms:
            return self
        first, c = other.terms[0]
        kept = [t for t in self.terms if t[0] > first]
        c += sum(d for e, d in self.terms if e == first)
        return Ordinal(tuple(kept) + ((first, c),) + other.terms[1:])

    def __radd__(self, other):
        other = _ordinal(other)
        return NotImplemented if other is None else other + self

    def __mul__(self, other):
        other = _ordinal(other)
        if other is None:
            return NotImplemented
        if not self.terms:
            return self
        result = Ordinal(0)
        first, c = self.terms[0]
        for exponent, d in other.terms:
            if exponent.terms:
                result = result + Ordinal(((first + exponent, d),))
            else:
                result = result + Ordinal(((first, c * d),) + self.terms[1:])
        return result

    def __rmul__(self, other):
        other = _ordinal(other)
        return NotImplemented if other is None else other * self

    def __pow__(self, other):
        other = _ordinal(other)
        if other is None:
            return NotImplemented
        if self == omega:
            return _power(other)
        if not other.is_finite():
            raise ValueError("only omega can have an infinite exponent")
        result = Ordinal(1)
        for _ in range(int(other)):
            result = result * self
        return result

    def __str__(self):
        parts = []
        for exponent, c in self.terms:
            if not exponent.terms:
                parts.append(str(c))
                continue
            text = str(exponent)
            power = "w" if text == "1" else "w^" + (text if re.fullmatch(r"\w+", text) else f"({text})")
            parts.append(power + (f"*{c}" if c > 1 else ""))
        return " + ".join(parts) or "0"

    def __repr__(self):
        return f"Ordinal('{self}')"


def _ordinal(x):
    if isinstance(x, Ordinal):
        return x
    if isinstance(x, int) and not isinstance(x, bool) and x >= 0:
        return Ordinal(x)
    return None


def _power(exponent):
    return Ordinal(((exponent, 1),))


#: The first ordinal after all whole numbers.
omega = _power(Ordinal(1))


def _read(text):
    tokens = re.findall(r"\d+|[wω]|\*\*|\S", text)
    place = 0

    def peek():
        return tokens[place] if place < len(tokens) else ""

    def take():
        nonlocal place
        place += 1
        return tokens[place - 1] if place <= len(tokens) else ""

    def total():
        result = product()
        while peek() == "+":
            take()
            result = result + product()
        return result

    def product():
        result = power()
        while peek() in ("*", "·"):
            take()
            result = result * power()
        return result

    def power():
        base = one()
        if peek() in ("^", "**"):
            take()
            return base ** power()
        return base

    def one():
        token = take()
        if token.isdigit():
            return Ordinal(int(token))
        if token in ("w", "ω"):
            return omega
        if token in ("(", "{"):
            result = total()
            if take() == {"(": ")", "{": "}"}[token]:
                return result
        raise ValueError(f"{text!r} isn't an ordinal")

    result = total()
    if place < len(tokens):
        raise ValueError(f"{text!r} isn't an ordinal")
    return result
