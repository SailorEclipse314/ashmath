"""Ordinals: the whole numbers, and what comes after all of them, up to the small Veblen ordinal."""

import re
from functools import total_ordering

from ..core.num import Num

__all__ = ["Ordinal", "omega", "veblen"]


@total_ordering
class Ordinal:
    """An ordinal: the whole numbers, then w, w + 1, ..., w*2, ..., w**2, ..., w**w, ..., epsilon_0, and so on.

    Parameters
    ----------
    value : int, str or Ordinal, optional
        A whole number of 0 or more, or text like ``"w^2*3 + w + 1"``. The letter w stands for omega,
        and ω works too. ``"e_0"`` and ``"epsilon_0"`` are the same, ``"zeta_0"`` and ``"Gamma_0"`` are larger, and ``"veblen(w, 0)"``
        or ``"phi(w, 0)"`` is a value of `veblen`.

    Raises
    ------
    ValueError
        If the text isn't an ordinal, or the number is below 0.

    See Also
    --------
    omega : The first ordinal after all whole numbers.
    veblen : Epsilon numbers and larger ones.
    Cardinal : Sizes of sets, which can be infinite too.
    fast_growing : Uses ordinals as levels.

    Notes
    -----
    They are kept in Cantor normal form, a sum of powers of omega that get smaller. ``+``, ``*`` and
    ``**`` are the usual ones for ordinals, where the order matters: 1 + omega is omega, but omega + 1
    is larger. natural_sum and natural_product don't depend on the order.

    a - b is what you must add to b to get a, so b + (a - b) is a. ``a // b`` and ``a % b`` are the q and r
    with a = b*q + r, where r is below b. ``a.log(b)`` is the largest c with ``b**c <= a``, and ``a.in_base(b)`` writes a with powers of b.

    There are ordinals for everything below the small Veblen ordinal, which is far above epsilon_0
    and still countable. They can also be levels of `fast_growing`.

    Examples
    --------
    >>> omega + 1 > omega
    True
    >>> 1 + omega
    Ordinal('w')
    >>> (omega + 1) * 2
    Ordinal('w*2 + 1')
    >>> 2**omega, (omega + 1)**omega
    (Ordinal('w'), Ordinal('w^w'))
    >>> divmod(omega**2 + omega*3 + 5, omega + 1)
    (Ordinal('w + 3'), Ordinal('4'))
    >>> Ordinal("w^w + w^2*3") == omega**omega + omega**2 * 3
    True
    >>> omega**Ordinal("e_0") == Ordinal("e_0")
    True
    >>> Ordinal("w^w*3 + 5").log(), Ordinal("w^w*3 + 5").log(2)
    (Ordinal('w'), Ordinal('w^2 + 1'))
    """

    __slots__ = {"terms": "The pairs (exponent, coefficient) of the powers of omega, the largest first. An epsilon number "
                          "is its own exponent.",
                 "arguments": "The inputs of veblen, if it is an epsilon number, or None.",
                 "_hash": "Its hash, once it is needed."}

    def __init__(self, value=0):
        self.arguments = None
        if isinstance(value, Ordinal):
            terms, self.arguments = value.terms, value.arguments
        elif isinstance(value, str):
            value = _read(value)
            terms, self.arguments = value.terms, value.arguments
        elif isinstance(value, tuple):
            terms = value
            if len(terms) == 1 and terms[0][1] == 1:         # w to the power of an epsilon number is that number
                self.arguments = terms[0][0].arguments
        else:
            if isinstance(value, Num) and value.is_integer():
                value = int(value)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"can't make an Ordinal from {type(value).__name__}")
            if value < 0:
                raise ValueError("an ordinal can't be below 0")
            terms = ((Ordinal(()), value),) if value else ()
        self.terms = terms

    @classmethod
    def from_base(cls, n, base):
        """Write n in a base, the exponents too, and so on, and then put omega where the base is.

        100 = 3**(3 + 1) + 2*3**2 + 1 gives w^(w + 1) + w^2*2 + 1. It is what Goodstein's theorem uses."""
        for x, what, least in ((n, "n", 0), (base, "base", 2)):
            if isinstance(x, bool) or not isinstance(x, int):
                raise TypeError(f"{what} must be a whole number, not {type(x).__name__}")
            if x < least:
                raise ValueError(f"{what} must be {least} or more")
        terms, exponent = [], 0
        while n:
            n, digit = divmod(n, base)
            if digit:
                terms.append((cls.from_base(exponent, base), digit))
            exponent += 1
        return cls(tuple(terms[::-1]))

    def __eq__(self, other):
        other = _ordinal(other)
        if other is None:
            return NotImplemented
        if self is other:
            return True
        if self.arguments or other.arguments:
            return self.arguments == other.arguments
        return self.terms == other.terms

    def __lt__(self, other):
        other = _ordinal(other)
        return NotImplemented if other is None else _compare(self, other) < 0

    def __hash__(self):
        try:
            return self._hash
        except AttributeError:
            self._hash = hash(int(self) if self.is_finite() else self.arguments or self.terms)
            return self._hash

    def __reduce__(self):                               # without the hash, which can differ the next time
        return _restored, (self.terms if not self.arguments else None, self.arguments)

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

    def is_successor(self):
        """Is it one more than another ordinal?"""
        return bool(self.terms) and not self.is_limit()

    def is_indecomposable(self):
        """Is it a power of omega? These are the ones that aren't a sum of two smaller ones."""
        return len(self.terms) == 1 and self.terms[0][1] == 1

    def is_epsilon_number(self):
        """Is it the same as omega to the power of itself?"""
        return self.arguments is not None

    def predecessor(self):
        """The ordinal one below. A limit and 0 have none, so for them it raises a ValueError."""
        if not self.is_successor():
            raise ValueError(f"no ordinal is one below {self}")
        return self._before()

    def cofinality(self):
        """The length of the shortest sequence that goes up to it: omega for a limit, 1 for one more than another
        ordinal, and 0 for 0. All limits here are countable, so it is never more than omega."""
        return omega if self.is_limit() else Ordinal(int(bool(self.terms)))

    def step(self, n):
        """Step n of the sequence that goes up to this limit (the Wainer hierarchy).

        For w it is n, for w**(a + 1) it is w**a * n, and for w**a with a limit a it is w**(step n of a).
        For a sum, only the last term changes. For epsilon_0 the steps are 0, 1, w, w^w, w^w^w and so on, and other
        values of veblen have sequences like it."""
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"n must be a whole number, not {type(n).__name__}")
        if n < 0:
            raise ValueError("n must be 0 or more")
        if not self.is_limit():
            raise ValueError(f"{self} isn't a limit")
        *rest, (exponent, c) = self.terms
        rest = Ordinal(tuple(rest) + (((exponent, c - 1),) if c > 1 else ()))
        if exponent.arguments:
            return rest + _veblen_step(exponent.arguments, n)
        if exponent.is_limit():
            return rest + _power(exponent.step(n))
        return rest + _power(exponent._before()) * n

    def steps(self, count):
        """The first steps of the sequence that goes up to this limit, as a list. See step.

        >>> Ordinal("veblen(w, 0)").steps(3)
        [Ordinal('1'), Ordinal('e_0'), Ordinal('phi(2, 0)')]
        """
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a whole number of 0 or more")
        return [self.step(n) for n in range(count)]

    def log(self, base=None):
        """The largest c with ``base**c <= self``. The base is omega if you leave it out.

        >>> Ordinal("w^5 + w").log(Ordinal("w^2"))
        Ordinal('2')
        """
        base = omega if base is None else _needed(base)
        if base < 2:
            raise ValueError("the base must be 2 or more")
        if not self.terms:
            raise ValueError("0 has no logarithm")
        exponent, c = self.terms[0]
        if base.is_finite():
            power, k = 0, int(base)                     # k**(w*e) is w**e
            while c >= k:
                c, power = c // k, power + 1
            return omega * exponent + power
        found = exponent // base.terms[0][0]
        return found._before() if found.is_successor() and base ** found > self else found

    def in_base(self, base):
        """The pairs (c, d) with self = base**c * d + ... + base**c' * d', where c goes down and each d is from 1 to below the base.
        With base omega these are the terms.

        >>> Ordinal("w^3 + w*2 + 5").in_base(Ordinal("w + 1"))
        [(Ordinal('2'), Ordinal('w')), (Ordinal('1'), Ordinal('2')), (Ordinal('0'), Ordinal('4'))]
        """
        base, rest, found = _needed(base), self, []
        while rest.terms:
            c = rest.log(base)
            d, rest = divmod(rest, base ** c)
            found.append((c, d))
        return found

    def _before(self):
        """The ordinal one below, for one that isn't a limit."""
        *rest, (exponent, c) = self.terms
        return Ordinal(tuple(rest) + (((exponent, c - 1),) if c > 1 else ()))

    def natural_sum(self, other):
        """Hessenberg's sum: the powers of omega are added like those of x in a polynomial, so the order doesn't
        matter. (w + 1).natural_sum(w) is w*2 + 1."""
        return _collected(self.terms + _needed(other).terms)

    def natural_product(self, other):
        """Hessenberg's product, like that of two polynomials. The order doesn't matter here either."""
        return _collected([(a.natural_sum(b), c * d) for a, c in self.terms for b, d in _needed(other).terms])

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
        kept = len(self.terms)
        while kept:                                     # the terms get smaller, so only the last ones can go
            e, d = self.terms[kept - 1]
            order = _compare(e, first)
            if order > 0:
                break
            if not order:
                c += d
            kept -= 1
        return Ordinal(self.terms[:kept] + ((first, c),) + other.terms[1:])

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

    def __sub__(self, other):
        other = _ordinal(other)
        if other is None:
            return NotImplemented
        if other > self:
            raise ValueError(f"{other} is larger than {self}, so nothing can be left")
        k = 0
        while k < len(other.terms) and self.terms[k] == other.terms[k]:
            k += 1
        left = self.terms[k:]
        if k < len(other.terms) and left[0][0] == other.terms[k][0]:
            left = ((left[0][0], left[0][1] - other.terms[k][1]),) + left[1:]
        return Ordinal(left)

    def __rsub__(self, other):
        other = _ordinal(other)
        return NotImplemented if other is None else other - self

    def __divmod__(self, other):
        other = _ordinal(other)
        if other is None:
            return NotImplemented
        if not other.terms:
            raise ZeroDivisionError("an ordinal can't be divided by 0")
        quotient, rest = Ordinal(0), self
        first, d = other.terms[0]
        while rest >= other:
            exponent, c = rest.terms[0]
            if exponent > first:
                quotient += Ordinal(((exponent - first, c),))
                rest = Ordinal(rest.terms[1:])
            else:
                times = c // d
                if other * times > rest:
                    times -= 1
                quotient, rest = quotient + times, rest - other * times
        return quotient, rest

    def __rdivmod__(self, other):
        other = _ordinal(other)
        return NotImplemented if other is None else divmod(other, self)

    def __floordiv__(self, other):
        found = self.__divmod__(other)
        return found if found is NotImplemented else found[0]

    def __rfloordiv__(self, other):
        found = self.__rdivmod__(other)
        return found if found is NotImplemented else found[0]

    def __mod__(self, other):
        found = self.__divmod__(other)
        return found if found is NotImplemented else found[1]

    def __rmod__(self, other):
        found = self.__rdivmod__(other)
        return found if found is NotImplemented else found[1]

    def __pow__(self, other):
        other = _ordinal(other)
        if other is None:
            return NotImplemented
        if self == omega:
            return _power(other)
        if self < 2:
            return self if other.terms else Ordinal(1)
        # The limit part of the exponent gives a power of omega, and the finite part is ordinary multiplying.
        limit = Ordinal(tuple(t for t in other.terms if t[0].terms))
        result, n = Ordinal(1), int(other - limit)
        if limit.terms:
            if self.is_finite():                 # 2**(w*a) is w**a
                limit = Ordinal(tuple((e._before() if e.is_finite() else e, c) for e, c in limit.terms))
            else:
                limit = self.terms[0][0] * limit
            result = _power(limit)
        base = self
        while n:
            if n & 1:
                result = result * base
            n >>= 1
            if n:
                base = base * base
        return result

    def __rpow__(self, other):
        other = _ordinal(other)
        return NotImplemented if other is None else other ** self

    def __str__(self):
        parts = []
        if self.arguments:
            *before, last = self.arguments
            if before == [1]:
                text = str(last)
                return "e_" + (text if re.fullmatch(r"\w", text) or text.isdigit() else f"({text})")
            return f"phi({', '.join(map(str, self.arguments))})"
        for exponent, c in self.terms:
            if not exponent.terms:
                parts.append(str(c))
                continue
            text = str(exponent)
            power = text if exponent.arguments else "w" if text == "1" else "w^" + (text if re.fullmatch(r"\w+", text) else f"({text})")
            parts.append(power + (f"*{c}" if c > 1 else ""))
        return " + ".join(parts) or "0"

    def __repr__(self):
        return f"Ordinal('{self}')"


def _restored(terms, arguments):
    return veblen(*arguments) if arguments else Ordinal(terms)


def _ordinal(x):
    if isinstance(x, Ordinal):
        return x
    if isinstance(x, int) and not isinstance(x, bool) and x >= 0:
        return Ordinal(x)
    return None


def _needed(x):
    found = _ordinal(x)
    if found is None:
        raise TypeError(f"this needs an ordinal, not {type(x).__name__}")
    return found


def _power(exponent):
    """w**exponent. An epsilon number is that already."""
    return exponent if exponent.arguments else Ordinal(((exponent, 1),))


def _collected(terms):
    """The sum of these terms in any order, where equal powers come together."""
    found = {}
    for exponent, c in terms:
        found[exponent] = found.get(exponent, 0) + c
    return Ordinal(tuple((e, found[e]) for e in sorted(found, reverse=True)))


def _compare(a, b):
    """-1, 0 or 1 for a < b, a = b and a > b."""
    if a is b:
        return 0
    if a.arguments and b.arguments:
        i, order = _first_difference(a.arguments, b.arguments)
        if not order:
            return 0
        low, high = (a, b) if order < 0 else (b, a)
        # low is below high, unless one of its later inputs is that large already
        later = low.arguments[max(len(low.arguments) - i, 0):]
        return order if all(_compare(x, high) < 0 for x in later) else -order
    for (e, c), (f, d) in zip(a.terms, b.terms):
        order = _compare(e, f) or (c > d) - (c < d)
        if order:
            return order
    return (len(a.terms) > len(b.terms)) - (len(a.terms) < len(b.terms))


def _first_difference(a, b):
    """How many inputs come after the first ones that differ, and which one is larger there. The last ones belong
    together, and what is missing in front is 0."""
    n = max(len(a), len(b))
    zero = Ordinal(())
    a, b = (zero,) * (n - len(a)) + tuple(a), (zero,) * (n - len(b)) + tuple(b)
    for k, (x, y) in enumerate(zip(a, b)):
        order = _compare(x, y)
        if order:
            return n - 1 - k, order
    return 0, 0


def veblen(*arguments):
    """Veblen's function phi, which gives epsilon numbers and much larger ordinals.

    Parameters
    ----------
    *arguments : Ordinal, int or str
        One or more ordinals. Zeros in front don't matter.

    Returns
    -------
    Ordinal
        The value.

    Raises
    ------
    ValueError
        If there are no inputs.

    See Also
    --------
    Ordinal : Has the arithmetic, and step gives a sequence that goes up to a limit.
    fast_growing : Its levels can be these ordinals.

    Notes
    -----
    phi(a) is w**a. phi(1, a) is epsilon_a: these are the ordinals with w**x = x, in order. phi(2, a) are those with
    phi(1, x) = x, and so on. phi(1, 0, a) are those with phi(x, 0) = x, and the first of them is Gamma_0, the
    Feferman-Schütte ordinal. More inputs go on in the same way. What you can write with any number of
    them is below the small Veblen ordinal.

    The text of an ordinal shows phi(1, a) as e_a. In a text you can also write Gamma_a for phi(1, 0, a).

    Examples
    --------
    >>> veblen(1, 0)
    Ordinal('e_0')
    >>> [str(veblen(1, 0).step(n)) for n in range(5)]
    ['0', '1', 'w', 'w^w', 'w^(w^w)']
    >>> veblen(1, 0) < veblen(1, 1) < veblen(2, 0) < veblen(1, 0, 0) < veblen(1, 0, 0, 0)
    True
    >>> veblen(1, veblen(2, 0)) == veblen(2, 0)
    True
    >>> str(veblen(1, 0)**veblen(1, 0) + 1)
    'w^(w^(e_0*2)) + 1'
    """
    if not arguments:
        raise ValueError("veblen needs at least one ordinal")
    given = [Ordinal(x) if isinstance(x, str) else _needed(x) for x in arguments]
    while len(given) > 1 and not given[0].terms:
        del given[0]
    if len(given) == 1:
        return _power(given[0])
    after = next(k for k, x in enumerate(reversed(given)) if x.terms)      # the zeros at the end
    last = given[len(given) - 1 - after]
    if last.arguments:
        # It can be a value of phi with a larger input further in front. Then it stays the same.
        i, order = _first_difference(last.arguments, given)
        if order > 0 and i > after and all(x < last for x in given[max(len(given) - i, 0):len(given) - 1 - after]):
            return last
    new = object.__new__(Ordinal)
    new.arguments = tuple(given)
    new.terms = ((new, 1),)
    return new


def _quick_step(a, n):
    """Step n on the way to a limit, or None if that would be too long to write out."""
    end = a
    while end.is_limit():
        end = end.terms[-1][0]
        if end.arguments:
            return a.step(n) if n <= 30 else None
    return a.step(n)


def _veblen_step(arguments, n):
    """Step n on the way to this value of veblen, which has at least two inputs."""
    *front, last = arguments
    if last.is_limit():
        return veblen(*front, last.step(n))
    k = max(k for k, x in enumerate(front) if x.terms)
    before, changed, zeros = front[:k], front[k], front[k + 1:]
    # Below the value there is room for one less at `changed`, and anything after it. start is the first thing there.
    start = veblen(*front, last._before()) + 1 if last.terms else Ordinal(0)
    if changed.is_limit():
        if not last.terms:
            return veblen(*before, changed.step(n), *zeros, last)
        return veblen(*before, changed.step(n), start, *[Ordinal(0)] * len(zeros))
    value = start
    for _ in range(n):
        value = veblen(*before, changed._before(), value, *[Ordinal(0)] * len(zeros))
    return value


#: The first ordinal after all whole numbers.
omega = _power(Ordinal(1))


_LOWERED = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_NAMED = {"e": (1,), "ε": (1,), "epsilon": (1,), "ζ": (2,), "zeta": (2,), "Γ": (1, 0), "Gamma": (1, 0)}


def _read(text):
    """The ordinal of a text."""
    plain = re.sub("_?([₀-₉]+)", lambda m: "_" + m.group(1).translate(_LOWERED), text)
    tokens = re.findall(r"\d+|omega|veblen|phi|epsilon|zeta|Gamma|[wωφeεζΓ]|\*\*|\S", plain)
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
        if token in ("w", "ω", "omega"):
            return omega
        if token in _NAMED and take() == "_":
            return veblen(*_NAMED[token], one())
        if token in ("phi", "φ", "veblen") and take() == "(":
            arguments = [total()]
            while peek() == ",":
                take()
                arguments.append(total())
            if take() == ")":
                return veblen(*arguments)
        if token in ("(", "{"):
            result = total()
            if take() == {"(": ")", "{": "}"}[token]:
                return result
        raise ValueError(f"{text!r} isn't an ordinal")

    result = total()
    if place < len(tokens):
        raise ValueError(f"{text!r} isn't an ordinal")
    return result
