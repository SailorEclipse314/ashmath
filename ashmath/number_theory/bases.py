"""Numbers written in any base, also with your own digits."""

from ..core.integers import _digits
from ..core.num import Num
from ..core.precision import _whole_number

__all__ = ["Base"]

_USUAL = "0123456789abcdefghijklmnopqrstuvwxyz"
_MOST_DIGITS = 10000              # after the point, when looking for a repeating part


# ---------------------------------------------------------------------------
# There are four kinds of base:
#   whole      2, 10, -2, ...    exact, also for fractions
#   gaussian   -1 + i, ...       exact, for complex numbers with whole parts
#   real       golden_ratio()    with Num, so rounded
#   mixed      [24, 60, 60]      or a function: each place has its own size
# Inside, a number is a list of digit values, the highest place first.
# ---------------------------------------------------------------------------

class Base:
    """A way to write numbers: a base and its digits.

    Parameters
    ----------
    base : number, list of int, or callable
        - A whole number, which can be negative: 2, 16, -2.
        - A complex number with whole parts, such as ``-1 + I``.
        - Another real number above 1, such as golden_ratio().
        - For places of different sizes, a list like ``[24, 60, 60]`` for hours, minutes and
          seconds, or a function that gives the size of place 0, 1, 2, ... counted from the
          right. What doesn't fit in the places of a list goes in one more place in front.
    digits : str, list or dict, optional
        - Text or a list of texts: the symbols for 0, 1, 2, ...
        - A list of whole numbers: the values of the digits.
        - A dict: the value of each symbol, like ``{"T": -1, "0": 0, "1": 1}``.

        If you leave it out they are 0 to 9 and then a to z. Above base 36, and for places of
        different sizes, each digit is written as an ordinary number, with : in between.

    Raises
    ------
    ValueError
        If the base can't be used, or these digits don't fit it. A whole base b needs ``abs(b)``
        digits that all leave a different remainder when you divide by b.

    See Also
    --------
    NumberSystem : Your own rules for + and ``*``.
    continued_fraction : Another way to write a number.

    Notes
    -----
    write(x) gives the text and read(text) goes back. digits(n) and from_digits(list) do the same
    with the values of the digits.

    In a whole base fractions are exact, and brackets show what repeats: ``0.(3)`` is 1/3. This needs
    digits whose values have no gaps and include 0. With other digits, and in the bases that aren't
    one number or are complex, only whole numbers can be written.

    With negative digits or a negative base there is no minus sign, because negative numbers don't
    need one.

    Examples
    --------
    >>> Base(2).write(10), Base(16).read("ff")
    ('1010', 255)
    >>> Base(3).write(QQ(1, 2)), Base(3).read("0.(1)")
    ('0.(1)', 1/2)
    >>> Base(16).write(pi(), places=10)
    '3.243f6a8886'

    Balanced ternary, with the digits -1, 0 and 1:

    >>> B = Base(3, {"T": -1, "0": 0, "1": 1})
    >>> B.write(5), B.write(-5)
    ('1TT', 'T11')

    The columns of a spreadsheet, which have no 0:

    >>> Base(26, dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", range(1, 27)))).write(703)
    'AAA'

    Unusual bases, and seconds as hours, minutes and seconds:

    >>> Base(-2).write(-3), Base(-1 + I).write(2 + 3*I), Base(golden_ratio()).write(5)
    ('1101', '1011', '1000.1001')
    >>> Base([24, 60, 60]).write(3723)
    '1:2:3'
    """

    def __init__(self, base, digits=None):
        self.sizes = None
        if callable(base) or isinstance(base, (list, tuple)):
            if digits is not None:
                raise ValueError("places of different sizes have no digits of their own")
            if not callable(base):
                base = [_whole_number(b, "Base") for b in base]
                if not base or min(base) < 2:
                    raise ValueError("give at least one size, and each must be 2 or more")
            self._kind, self.base, self.sizes = "mixed", None, base
            self._symbols, self._separator = None, ":"
            return
        base = Num(base)
        if base.is_integer():
            self._kind, base = "whole", int(base)
            if abs(base) < 2:
                raise ValueError("a whole base must be 2 or more, or -2 or less")
            count = abs(base)
        elif not base.is_real():
            if not (base.real.is_integer() and base.imag.is_integer()):
                raise ValueError("a complex base must have whole parts")
            self._kind = "gaussian"
            self._parts = a, b = int(base.real), int(base.imag)
            count = a * a + b * b
            if count < 2:
                raise ValueError("a complex base must be larger than 1")
        else:
            if base <= 1:
                raise ValueError("a base that isn't whole must be above 1")
            self._kind, count = "real", int(base) + 1
        self.base = base
        self._read_digits(digits, count)
        values = set(self._symbols)
        if self._kind == "real":
            fits = values == set(range(count))
            need = f"the digits 0 to {count - 1}"
        else:
            fits = len(values) == count == len({self._remainder(d) for d in values})
            need = f"{count} digits that all leave different remainders"
        if not fits:
            raise ValueError(f"base {base} needs {need}")
        if self._kind == "whole":
            low, high = min(values), max(values)
            self._fractions = 0 in values and high - low == count - 1
            # everything of the form 0.xyz... is from low/size to high/size
            b = count
            self._hull = (low, high, b - 1) if base > 0 else (
                low - high * b, high - low * b, b * b - 1)

    def _read_digits(self, digits, count):
        numbers = False                                   # are the symbols just the values?
        if digits is None:
            numbers = count > len(_USUAL)
            pairs = [(str(d) if numbers else _USUAL[d], d) for d in range(count)]
        elif isinstance(digits, dict):
            pairs = [(s, _whole_number(d, "a digit")) for s, d in digits.items()]
        elif all(isinstance(s, str) for s in digits):
            pairs = [(s, d) for d, s in enumerate(digits)]
        else:
            values = [_whole_number(d, "a digit") for d in digits]
            numbers = not all(0 <= d < len(_USUAL) for d in values)
            pairs = [(str(d) if numbers else _USUAL[d], d) for d in values]
        self._symbols = {d: s for s, d in pairs}
        self._meaning = {s: d for s, d in pairs}
        if not len(pairs) == len(self._symbols) == len(self._meaning):
            raise ValueError("two digits are the same")
        self._separator = "" if all(len(s) == 1 for s in self._meaning) else ":"
        self._signs = not any(d < 0 for d in self._symbols)
        if not numbers:
            for s in self._meaning:
                if not isinstance(s, str) or not s or any(
                        c in ".:()" or c.isspace() or c == "-" and self._signs for c in s):
                    raise ValueError(f"{s!r} can't be a digit")

    # -- whole numbers: lists of digits --
    def _remainder(self, z):
        """What is the same for two numbers just if the base divides their difference."""
        if self._kind == "whole":
            return z % abs(self.base)
        (a, b), (x, y) = self._parts, z if isinstance(z, tuple) else (z, 0)
        n = a * a + b * b                                 # z times the conjugate of the base
        return (x * a + y * b) % n, (y * a - x * b) % n

    def _whole(self, n):
        """The digits of a whole number, or None if it can't be written."""
        digit = {self._remainder(d): d for d in self._symbols}
        out, seen = [], set()
        if self._kind == "whole":
            b = self.base
            small = 2 * max(abs(d) for d in self._symbols) + 2
            while n:
                if abs(n) <= small:                       # from here on it can go in circles
                    if n in seen:
                        return None
                    seen.add(n)
                d = digit[n % abs(b)]
                out.append(d)
                n = (n - d) // b
        else:
            a, b = self._parts
            size = a * a + b * b
            while n != (0, 0):
                if n in seen:
                    return None
                seen.add(n)
                d = digit.get(self._remainder(n))
                if d is None:
                    return None
                out.append(d)
                x, y = n[0] - d, n[1]
                n = (x * a + y * b) // size, (y * a - x * b) // size
        return out[::-1] or ([0] if 0 in self._symbols else None)

    def _mixed(self, n):
        out, k = [], 0
        sizes = self.sizes
        while n:
            if callable(sizes):
                size = _whole_number(sizes(k), "the size of a place")
                if size < 2:
                    raise ValueError(f"the size of place {k} must be 2 or more, not {size}")
            elif k < len(sizes):
                size = sizes[-1 - k]
            else:
                out.append(n)
                break
            n, d = divmod(n, size)
            out.append(d)
            k += 1
        return out[::-1] or [0]

    def _signed(self, n):
        """(is there a minus sign, digits) for a whole number"""
        if self._kind == "mixed":
            return n < 0, self._mixed(abs(n))
        out = self._whole(n)
        if out is None and self._kind == "whole" and self._signs:
            found = self._whole(-n)
            if found is not None:
                return True, found
        if out is None:
            shown = n if self._kind == "whole" else Num(*n)
            raise ValueError(f"{shown} can't be written with these digits")
        return False, out

    def _read_number(self, x, what):
        """x as a whole number, or a pair of them for a complex base"""
        if self._kind == "gaussian":
            x = Num(x)
            if not (x.real.is_integer() and x.imag.is_integer()):
                raise ValueError(f"{what} needs a complex number with whole parts here")
            return int(x.real), int(x.imag)
        from ..abstract_algebra.rings import RingElement
        return _whole_number(int(x) if isinstance(x, RingElement) else x, what)

    def digits(self, n):
        """The values of the digits of a whole number, the highest place first. The number must
        not need a minus sign."""
        if self._kind == "real":
            raise ValueError("digits is for a base that is whole, complex or has several sizes")
        minus, out = self._signed(self._read_number(n, "digits"))
        if minus:
            raise ValueError(f"{n} needs a minus sign")
        return out

    def from_digits(self, digits):
        """The number with these values of the digits, the highest place first."""
        digits = [_whole_number(d, "from_digits") for d in digits]
        if self._kind != "mixed":
            for d in digits:
                if d not in self._symbols:
                    raise ValueError(f"{d} is not one of the digits")
            return self._sum(digits)
        total, weight, sizes = 0, 1, self.sizes
        for k, d in enumerate(reversed(digits)):
            size = sizes(k) if callable(sizes) else sizes[-1 - k] if k < len(sizes) else None
            if d < 0 or size is not None and d >= size:
                raise ValueError(f"{d} is too large for its place" if d > 0
                                 else "a digit can't be negative here")
            if size is None and k > len(sizes):
                raise ValueError(f"there are at most {len(sizes) + 1} places")
            total += d * weight
            weight *= size or 1
        return total

    def _sum(self, digits):
        total = 0
        for d in digits:
            total = total * self.base + d
        return total

    # -- text --
    def _join(self, digits):
        return self._separator.join(
            str(d) if self._symbols is None else self._symbols[d] for d in digits)

    def _split(self, text):
        out = []
        for s in text.split(":") if self._separator else text:
            if self._symbols is None:
                if not (s.isascii() and s.isdigit()):
                    raise ValueError(f"{s!r} is not a digit here")
                out.append(int(s))
                continue
            d = next((self._meaning[t] for t in (s, s.lower(), s.upper()) if t in self._meaning),
                     None)
            if d is None:
                raise ValueError(f"{s!r} is not a digit here")
            out.append(d)
        return out

    def _text(self, minus, whole, after=(), repeat=()):
        text = "-" * minus + self._join(whole)
        if after or repeat:
            text += "." + self._join(after)
        if repeat:
            text += (self._separator if after else "") + f"({self._join(repeat)})"
        return text

    def write(self, x, places=None):
        """The number as text.

        A fraction in a whole base is written exactly, with the part that repeats in brackets.
        With places= it is rounded to that many digits after the point instead. You need that for
        numbers like pi() that go on without repeating.

        In a base that isn't whole, places= cuts off the rest."""
        if places is not None:
            places = _whole_number(places, "places")
            if places < 0:
                raise ValueError("places must be 0 or more")
        if self._kind == "real":
            return self._write_real(Num(x), places)
        if self._kind != "whole":
            return self._text(*self._signed(self._read_number(x, "write")))
        p, q = _fraction_of(x)
        if q == 1:
            return self._text(*self._signed(p))
        if not self._fractions:
            raise ValueError("fractions need digits whose values have no gaps and include 0")
        if places is not None:
            return self._rounded(x, p, q, places)
        if isinstance(x, Num) and _digits(x._re[0]) >= Num.precision - 5:
            raise ValueError("this number was rounded, so its digits don't end or repeat. "
                             "Say how many you want with places=")
        for minus in (False, True) if self._signs else (False,):
            found = self._exactly(-p if minus else p, q)
            if found:
                return self._text(minus, *found)
        raise ValueError(f"{x} can't be written with these digits")

    def _rounded(self, x, p, q, places):
        b = self.base
        if isinstance(x, Num) and _digits(x._re[0]) >= Num.precision - 5 \
                and abs(b) ** places * abs(p) > 10 ** (Num.precision - 1) * q:
            raise ValueError(f"{Num.precision} digits aren't enough for {places} places. "
                             "Increase Num.precision")
        top = p * b ** places
        n = (2 * abs(top) + q) // (2 * q)                 # to the nearest
        minus, out = self._signed(n if top >= 0 else -n)
        out = [0] * (places + 1 - len(out)) + out
        whole, after = out[:len(out) - places], out[len(out) - places:]
        while after and not after[-1]:
            after.pop()
        return self._text(minus, whole, after)

    def _choose(self, p, q, among):
        """The n in among with p/q - n in the hull. If there are two, the one that leaves
        nothing, or the smaller one."""
        low, high, size = self._hull
        fits = [n for n in among if low * q <= (p - n * q) * size <= high * q]
        return min(fits, key=lambda n: (p != n * q, abs(n)), default=None)

    def _exactly(self, p, q):
        """(whole part, digits after the point, digits that repeat) of p/q, or None"""
        n = self._choose(p, q, range(p // q - 1, p // q + 3))
        whole = None if n is None else self._whole(n)
        if whole is None:
            return None
        out, places, r = [], {}, p - n * q
        while r:
            if r in places:
                return whole, out[:places[r]], out[places[r]:]
            if len(out) == _MOST_DIGITS:
                raise ValueError(f"there is no end or repeat in the first {_MOST_DIGITS} digits. "
                                 "Say how many you want with places=")
            places[r] = len(out)
            r *= self.base
            near = r // q
            d = self._choose(r, q, [d for d in range(near - 1, near + 3) if d in self._symbols])
            out.append(d)
            r -= d * q
        return whole, out, ()

    def _write_real(self, x, places):
        """Always the largest digit that fits, from the highest place on."""
        if not x.is_real():
            raise ValueError("this base is for real numbers")
        old = Num.precision
        tiny = Num(10) ** (4 - old) * max(abs(x), Num(1))     # smaller is only rounding
        Num.precision = old + 10
        try:
            rest, b, k = abs(x), self.base, 0
            while b ** (k + 1) <= rest + tiny:
                k += 1
            out, most = [], len(self._symbols) - 1
            whole = k + 1
            while k >= 0 or rest > tiny and (places is None or -k <= places):
                size = b ** k
                d = min(int((rest + tiny) / size), most)
                out.append(d)
                rest, k = rest - d * size, k - 1
            # A real end comes long before the digits run out.
            if rest <= tiny and size < tiny * 10 ** (old // 3) and (places is None or -k <= places):
                raise ValueError(
                    "this doesn't end. Say how many digits you want with places=" if places is None
                    else f"{old} digits aren't enough for {places} places. Increase Num.precision")
        finally:
            Num.precision = old
        while len(out) > whole and not out[-1]:
            out.pop()
        return self._text(x < 0 and any(out), out[:whole], out[whole:])

    def read(self, text):
        """The number that this text means in this base: an int, or an element of QQ for a
        fraction. In a base that isn't whole it is a Num."""
        minus, body = False, "".join(text.split())
        first = body.split(":")[0] if self._separator else body[:1]
        if body[:1] == "-" and (self._symbols is None or self._signs) \
                and first not in (self._meaning if self._symbols else ()):
            minus, body = True, body[1:]
        body, point, after = body.partition(".")
        after, bracket, repeat = after.partition("(")
        if not body and not after and not repeat or bracket and (
                repeat[-1:] != ")" or len(repeat) < 2):
            raise ValueError(f"not a number: {text!r}")
        if point and self._kind not in ("whole", "real"):
            raise ValueError("in this base there are only whole numbers")
        if self._separator and bracket:
            after = after[:-1] if after[-1:] == ":" else after
        whole, after, repeat = (self._split(s) if s else [] for s in
                                (body, after, repeat[:-1]))
        if self._kind == "mixed":
            value = self.from_digits(whole)
        elif self._kind == "real":
            if repeat:
                raise ValueError("nothing repeats exactly in a base that isn't whole")
            value = self._sum(whole + after) / Num(self.base) ** len(after)
        else:
            value = self._sum(whole + after)
            if after or repeat:
                from ..abstract_algebra.rings import QQ
                b = self.base
                value = QQ(value)
                if repeat:
                    value += QQ(self._sum(repeat)) / (b ** len(repeat) - 1)
                value /= b ** len(after)
                value = int(value) if value.denominator() == 1 else value
        return -value if minus else value

    def __repr__(self):
        if self._kind == "mixed":
            return "Base(with a function)" if callable(self.sizes) else f"Base({self.sizes})"
        text = f"Base({self.base}"
        if [self._symbols.get(d) for d in range(len(self._symbols))] \
                not in (list(_USUAL[:len(self._symbols)]),
                        [str(d) for d in range(len(self._symbols))]):
            text += ", digits " + " ".join(self._symbols[d] for d in sorted(self._symbols))
        return text + ")"


def _fraction_of(x):
    """(p, q) with x = p/q"""
    from ..abstract_algebra.rings import QQ
    if isinstance(x, bool):
        raise TypeError("write needs a number")
    x = QQ(x)
    return x.numerator(), x.denominator()
