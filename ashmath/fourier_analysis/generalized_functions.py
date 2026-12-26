"""Generalized functions (distributions): spikes, steps, waves and 1/t, with exact Fourier transforms.

An ordinary function has a Fourier transform only if its integral settles. For cos(t), 1 or a step it doesn't, but
as generalized functions they have one, which is made of spikes and of 1/w.

All of them are sums of numbers times K(t - a) e**(i b t), where K is one of

    power   t**k                    (with a = 0)
    sign    sign(t) t**k
    pole    1/t**k, k = 1, 2, ...   (the principal value, and the finite part for k > 1)
    spike   the k-th derivative of Dirac's delta (with b = 0)

The Fourier transform of each one is another one of them, so nothing has to be integrated.
"""

import re

from ..calculus.derivatives import derivative
from ..calculus.integrals import integral
from ..calculus.series import inf
from ..core.expressions import _text, _trace
from ..core.functions import exp
from ..core.num import I, Num
from ..core.precision import _nice, _round_to, _whole_number
from ..number_theory.combinatorics import binomial, factorial
from ..transforms.fourier_series import _written

__all__ = ["GeneralizedFunction", "dirac_delta", "unit_step", "pulse", "principal_value"]

_KINDS = ("power", "sign", "pole", "spike")


def _real(x, what):
    x = Num(x)
    if not x.is_real():
        raise ValueError(f"{what} must be real")
    return x


class GeneralizedFunction:
    """A function that can also have spikes, steps and poles, with its exact Fourier transform.

    Parameters
    ----------
    f : function or number
        A sum of products of powers of t, exp(i b t), cos, sin, abs(t - a) and 1/(t - a)**k. For steps and spikes
        there are unit_step, pulse and dirac_delta, and you can add and multiply all of these.

    Raises
    ------
    ValueError
        If f isn't made of these pieces. For most other functions fourier_transform finds the answer.

    See Also
    --------
    dirac_delta, unit_step, pulse, principal_value : Some to start with.
    fourier_transform : For ordinary functions. It takes these too.
    SchwartzSpace : The functions that they act on.

    Notes
    -----
    G(t) is the value at a place where it has one, and ``G.pair(f)`` is the integral of G times f. A product of two
    of them exists only if they aren't both singular at the same place: delta times delta raises an error.

    1/t stands for the principal value, where the two sides of 0 cancel out. Long numbers are shown with 10 digits, but
    all of them are kept.

    Examples
    --------
    A wave has two frequencies, and nothing else:

    >>> GeneralizedFunction(lambda t: cos(3*t)).fourier_transform()
    <generalized function of w: pi()*delta(w - 3) + pi()*delta(w + 3)>
    >>> GeneralizedFunction(1).fourier_transform()
    <generalized function of w: 2*pi()*delta(w)>
    >>> GeneralizedFunction(abs).derivative(2)
    <generalized function of t: 2*delta(t)>
    """

    def __init__(self, f, var="t"):
        if isinstance(f, GeneralizedFunction):
            terms = f._terms
        elif callable(f) and not isinstance(f, Num):
            tree = _trace(f)[0]
            if tree is None:
                raise ValueError("this function can't be written as a formula. For steps there are unit_step and pulse")
            terms = _read(tree)._terms
        else:
            terms = {("power", 0, Num(0), Num(0)): Num(f)}
        self._set(terms, var)

    def _set(self, terms, var):
        """Keep the terms that aren't just rounding errors."""
        size = max((abs(c) for c in terms.values()), default=Num(0))
        digits = Num.precision
        self._terms = {key: v for key, c in terms.items() for v in [_round_to(c, size, digits)]
                       if abs(v) > size * Num(10) ** (5 - digits)}
        self._var = var

    @classmethod
    def _make(cls, terms, var="t"):
        """From a list of (kind, k, a, b, number)."""
        found = {}
        for kind, k, a, b, c in terms:
            for key, v in _tidied(kind, k, Num(a), Num(b), Num(c)):
                found[key] = found.get(key, Num(0)) + v
        self = object.__new__(cls)
        self._set(found, var)
        return self

    def _each(self):
        return [key + (c,) for key, c in self._terms.items()]

    # -- arithmetic --
    @staticmethod
    def _other(x):
        if isinstance(x, GeneralizedFunction):
            return x
        if callable(x) and not isinstance(x, Num):
            return GeneralizedFunction(x)
        try:
            return GeneralizedFunction(Num(x))
        except (TypeError, ValueError):
            return None

    def __add__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._make(self._each() + other._each(), self._var)
    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._make([t for x in self._each() for y in other._each() for t in _times(x, y)], self._var)
    __rmul__ = __mul__

    def __truediv__(self, c):
        c = Num(c)
        return self._make([t[:4] + (t[4] / c,) for t in self._each()], self._var)

    def __pow__(self, n):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            return NotImplemented
        out = GeneralizedFunction(1, self._var)
        for _ in range(n):
            out = out * self
        return out

    def __eq__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        size = max([abs(c) for c in self._terms.values()] + [Num(0)])
        return all(abs(c) <= size * Num(10) ** (8 - Num.precision) for c in (self - other)._terms.values())

    __hash__ = None

    # -- what you can ask --
    def __call__(self, t):
        t, total = _real(t, "t"), Num(0)
        for kind, k, a, b, c in self._each():
            x = t - a
            if not x and kind in ("spike", "pole"):
                raise ValueError(f"it has no value at {t}")
            if kind != "spike":
                sign = 1 if x > 0 else -1 if x < 0 else 0
                value = x ** k if kind == "power" else sign * x ** k if kind == "sign" else 1 / x ** k
                total += c * value * (exp(I * b * t) if b else 1)
        return total

    def spikes(self):
        """Where it has spikes, and how large: a list of (place, order, number). Order 0 is delta, and
        order 1 its derivative."""
        return sorted((a, k, c) for (kind, k, a, _), c in self._terms.items() if kind == "spike")

    def pair(self, f):
        """The integral of this times f(t) over all t, for a smooth f that dies away, to 15 digits.
        This is what a generalized function is: a number for each such f."""
        total = Num(0)
        for kind, k, a, b, c in self._each():
            def g(t, b=b):
                return f(t) * exp(I * b * t) if b else f(t)
            if kind == "power":
                v = integral(-inf, inf, lambda t: t ** k * g(t))
            elif kind == "sign":
                v = integral(0, inf, lambda t: t ** k * (g(a + t) - (-1) ** k * g(a - t)))
            elif kind == "spike":
                v = (-1) ** k * (derivative(f, k)(a) if k else f(a))
            else:                              # 1/t**k is a derivative of 1/t
                h = derivative(g, k - 1) if k > 1 else g
                v = integral(0, inf, lambda t: (h(a + t) - h(a - t)) / t) / factorial(k - 1)
            total += c * Num(v)
        return total

    def derivative(self, n=1):
        """The derivative, where a jump becomes a spike. n is how often."""
        out = self
        for _ in range(_whole_number(n, "n")):
            terms = []
            for kind, k, a, b, c in out._each():
                if b:
                    terms.append((kind, k, a, b, I * b * c))
                if kind == "spike":
                    terms.append((kind, k + 1, a, b, c))
                elif kind == "pole":
                    terms.append((kind, k + 1, a, b, -k * c))
                elif k:
                    terms.append((kind, k - 1, a, b, k * c))
                elif kind == "sign":           # the spike comes with e**(i b t)
                    terms.append(("spike", 0, a, b, 2 * c))
            out = self._make(terms, self._var)
        return out

    def shift(self, a):
        """The same moved to the right by a: G(t - a)."""
        a, terms = _real(a, "a"), []
        for kind, k, place, b, c in self._each():
            terms.append((kind, k, place + a, b, c * (exp(-I * b * a) if b else 1)))
        return self._make(terms, self._var)

    def mirror(self):
        """The same with the other direction of time: G(-t)."""
        return self._make([(kind, k, -a, -b, c * (-1) ** (k + (kind == "sign"))) for kind, k, a, b, c in self._each()],
                          self._var)

    def convolve(self, other):
        """The convolution with another one or with a function, if one of the two is made of spikes. delta
        changes nothing, delta(t - a) moves by a, and the derivative of delta gives the derivative."""
        spikes, rest = self, self._other(other)
        if any(kind != "spike" for kind, *_ in spikes._terms):
            spikes, rest = rest, spikes
        if any(kind != "spike" for kind, *_ in spikes._terms):
            raise ValueError("one of the two must be made of spikes")
        out = self._make([], self._var)
        for _, k, a, _, c in spikes._each():
            out = out + rest.derivative(k).shift(a) * c
        return out

    def fourier_transform(self):
        """The integral of this times e**(-i w t) over all t, as a generalized function of w."""
        terms = []
        for kind, k, a, b, c in self._each():
            if kind == "spike":                # (i w)**k e**(-i a w)
                terms.append(("power", k, 0, -a, c * I ** k))
                continue
            c = c * exp(I * a * b) if a and b else c
            if kind == "power":
                terms.append(("spike", k, b, 0, c * 2 * Num.pi() * I ** k))
            elif kind == "sign":
                terms.append(("pole", k + 1, b, -a, c * 2 * factorial(k) * (-I) ** (k + 1)))
            else:
                terms.append(("sign", k - 1, b, -a, c * Num.pi() * (-I) ** k / factorial(k - 1)))
        return self._make(terms, "w" if self._var != "w" else "t")

    def inverse_fourier_transform(self):
        """The generalized function of t whose Fourier transform this is."""
        out = self.fourier_transform().mirror() / (2 * Num.pi())
        out._var = "t"
        return out

    def __repr__(self):
        key = {kind: i for i, kind in enumerate(_KINDS)}
        parts = [_term_text(*t, self._var) for t in
                 sorted(self._each(), key=lambda t: (key[t[0]], -t[1], abs(t[2]), abs(t[3]), -t[2], -t[3]))]
        text = " + ".join(parts).replace("+ -", "- ") or "0"
        return f"<generalized function of {self._var}: {text}>"


def _tidied(kind, k, a, b, c):
    """c K(t - a) e**(i b t) in the one form that is kept: (key, number) for each piece."""
    zero = Num(0)
    if kind == "power" and a:                  # multiply (t - a)**k out
        for j in range(k + 1):
            yield ("power", j, zero, b), c * binomial(k, j) * (-a) ** (k - j)
    elif kind == "spike" and b:                # Leibniz' rule, the other way around
        turn = exp(I * b * a) if a else Num(1)
        for j in range(k + 1):
            yield ("spike", j, a, zero), c * turn * binomial(k, j) * (-I * b) ** (k - j)
    else:
        yield (kind, k, a, b), c


def _times(x, y):
    """The product of two terms, as a list of terms."""
    if _KINDS.index(x[0]) > _KINDS.index(y[0]):
        x, y = y, x
    kind, k, a, b, c = x
    other, j, d, e, f = y
    b, c = b + e, c * f
    if kind == "sign":
        if other != "sign":
            if a == d:
                raise ValueError(f"a jump times a {other} at the same place has no meaning")
            if other == "pole":
                raise ValueError("a step times 1/t isn't one of the generalized functions here")
            c = c if d > a else -c             # then it's a power around the spike
        elif a == d:
            return [("power", k + j, a, b, c)]
        else:                                  # sign*sign is 1 but for the stretch between
            if a > d:
                a, d, k, j = d, a, j, k
            whole = [("power", 0, 0, b, c), ("sign", 0, a, b, -c), ("sign", 0, d, b, c)]
            for place, power in ((a, k), (d, j)):
                for _ in range(power):
                    whole = [t for w in whole for t in _times_t(w, place)]
            return whole
    elif kind != "power":
        if a != d and kind == other == "spike":
            return []                          # they never meet
        raise ValueError("the product of two generalized functions that are singular has no meaning"
                         if a == d else "this product isn't one of the generalized functions here")
    terms = [key + (v,) for key, v in _tidied(other, j, d, b, c)]
    for _ in range(k):
        terms = [t for w in terms for t in _times_t(w, a)]
    return terms


def _times_t(term, place=0):
    """(t - place) times a term."""
    kind, k, a, b, c = term
    gap = a - place                            # t - place = (t - a) + gap
    out = [(kind, k, a, b, c * gap)] if gap else []
    if kind == "spike":
        if k:
            out.append((kind, k - 1, a, b, -k * c))
        if b:
            raise ValueError("a spike is kept without a wave")
    elif kind == "pole":
        out.append((kind, k - 1, a, b, c) if k > 1 else ("power", 0, 0, b, c))
    else:
        out.append((kind, k + 1, a, b, c))
    return out


def _straight(G):
    """(m, n) if G is m*t + n, or None."""
    if any(kind != "power" or k > 1 or b for kind, k, _, b in G._terms):
        return None
    return tuple(G._terms.get(("power", k, Num(0), Num(0)), Num(0)) for k in (1, 0))


def _read(t):
    """A formula as a GeneralizedFunction."""
    make, op, args = GeneralizedFunction._make, t.op, t.args
    if op == "x":
        return make([("power", 1, 0, 0, 1)])
    if op == "c":
        return GeneralizedFunction(args[0])
    if op in ("pi", "e"):
        return GeneralizedFunction(getattr(Num, op)())
    if op == "neg":
        return -_read(args[0])
    if op == "f":
        inside = _straight(_read(args[1]))
        if inside is not None:
            m, n = inside
            if not m:
                from ..core import functions
                return GeneralizedFunction(abs(n) if args[0] == "abs" else getattr(functions, args[0])(n))
            if args[0] == "abs" and m.is_real() and n.is_real():
                return make([("sign", 1, -n / m, 0, abs(m))])
            w = m / I if args[0] == "exp" else m
            if w.is_real() and args[0] in ("exp", "cos", "sin"):
                if args[0] == "exp":
                    return make([("power", 0, 0, w, exp(n))])
                up, down = exp(I * n), exp(-I * n)
                if args[0] == "cos":
                    return make([("power", 0, 0, w, up / 2), ("power", 0, 0, -w, down / 2)])
                return make([("power", 0, 0, w, up / (2 * I)), ("power", 0, 0, -w, -down / (2 * I))])
    elif op in ("+", "-", "*"):
        a, b = _read(args[0]), _read(args[1])
        return a + b if op == "+" else a - b if op == "-" else a * b
    elif op == "/":
        below = _straight(_read(args[1]))
        k = 1
        if below is None and args[1].op == "**":
            below, power = _straight(_read(args[1].args[0])), _straight(_read(args[1].args[1]))
            k = int(power[1]) if power and not power[0] and power[1].is_integer() and power[1] > 0 else None
        if below is not None and k:
            m, n = below
            if not m:
                return _read(args[0]) / n ** k
            if m.is_real() and n.is_real():
                return _read(args[0]) * make([("pole", k, -n / m, 0, 1 / m ** k)])
    elif op == "**":
        power = _straight(_read(args[1]))
        if power is not None and not power[0] and power[1].is_integer():
            n, below = int(power[1]), _straight(_read(args[0]))
            if n >= 0:
                return _read(args[0]) ** n
            if below and below[0] and below[0].is_real() and below[1].is_real():
                return make([("pole", -n, -below[1] / below[0], 0, below[0] ** n)])
    raise ValueError("this isn't a sum of products of powers of t, waves, abs(t - a) and 1/(t - a)")


# ---- Text ----

def _short(text):
    """Long numbers with 10 digits."""
    return re.sub(r"Num\('(-?[\d.]+(?:e[+-]?\d+)?)'\)", lambda m: f"{Num(m[1]):.10}", text)


def _number_text(v):
    """The number in front of a term as text."""
    digits = Num.precision - 8
    v = Num(*[p if abs(p) > abs(v) * Num(10) ** -digits else 0 for p in (v.real, v.imag)])
    parts = [_short(_text(_written(p, digits), [])[0]) for p in (v.real, v.imag)]
    if not v.imag:
        return parts[0]
    imaginary = {"1": "I", "-1": "-I"}.get(parts[1]) or (parts[1] + "*I" if "/" not in parts[1]
                                                         else parts[1].replace("/", "*I/", 1))
    return imaginary if not v.real else f"({parts[0]} + {imaginary})".replace("+ -", "- ")


def _term_text(kind, k, a, b, c, var):
    """One term as text."""
    def place(x, digits=Num.precision - 8):
        return _short(_text(_nice(abs(x), digits), [])[0])
    inside = var if not a else f"{var} {'-' if a > 0 else '+'} {place(a)}"
    grouped = var if not a else f"({inside})"
    factors, below = [], ""
    if kind == "spike":
        factors.append(("delta" + "'" * k if k < 4 else f"delta^({k})") + f"({inside})")
    elif kind == "pole":
        below = "/" + grouped + (f"**{k}" if k > 1 else "")
    else:
        if k:
            factors.append(grouped + (f"**{k}" if k > 1 else ""))
        if kind == "sign":
            factors.append(f"sign({inside})")
    if b:
        size = place(b)
        factors.append(f"exp({'-' if b < 0 else ''}{'' if size == '1' else size + '*'}I*{var})")
    number = _number_text(c)
    if factors and number in ("1", "-1"):
        return number[:-1] + "*".join(factors) + below
    if factors and "/" in number and not number.startswith("("):
        top, bottom = number.split("/", 1)     # 1/2 times x is x/2
        top = {"1": "", "-1": "-"}.get(top, top + "*")
        return top + "*".join(factors) + "/" + (bottom if not below else f"({bottom}*{below[1:]})")
    if below and "/" in number and not number.startswith("("):
        top, bottom = number.split("/", 1)
        return f"{top}/({bottom}*{below[1:]})"
    return "*".join([number] + factors) + below


# ---- Some to start with ----

def dirac_delta(a=0, order=0):
    """Dirac's delta: a spike at one place whose integral is 1.

    Parameters
    ----------
    a : number, optional
        Where the spike is.
    order : int, optional
        1 for its derivative, 2 for the second one, and so on.

    Returns
    -------
    GeneralizedFunction
        The spike. Paired with a function f it gives f(a).

    Raises
    ------
    ValueError
        If a isn't real, or order is negative.

    See Also
    --------
    unit_step : Its derivative is this.
    dirac_measure : The same as a measure.

    Examples
    --------
    >>> dirac_delta(2).pair(lambda t: t**3)
    Num('8')
    >>> dirac_delta().fourier_transform()                 # all frequencies, equally strong
    <generalized function of w: 1>
    >>> GeneralizedFunction(lambda t: t) * dirac_delta(order=1)
    <generalized function of t: -delta(t)>
    """
    order = _whole_number(order, "order")
    if order < 0:
        raise ValueError("order must be 0 or more")
    return GeneralizedFunction._make([("spike", order, _real(a, "a"), 0, 1)])


def unit_step(a=0):
    """The step from 0 to 1 at one place, Heaviside's function.

    Parameters
    ----------
    a : number, optional
        Where the step is.

    Returns
    -------
    GeneralizedFunction
        0 before a, 1 after it, and 1/2 at a.

    Raises
    ------
    ValueError
        If a isn't real.

    See Also
    --------
    pulse : Up and down again.
    dirac_delta : Its derivative.

    Examples
    --------
    >>> unit_step().derivative()
    <generalized function of t: delta(t)>
    >>> unit_step().fourier_transform()
    <generalized function of w: -I/w + pi()*delta(w)>
    """
    return GeneralizedFunction._make([("power", 0, 0, 0, Num(1) / 2), ("sign", 0, _real(a, "a"), 0, Num(1) / 2)])


def pulse(lower=-1, upper=1):
    """The function that is 1 between two places and 0 outside.

    Parameters
    ----------
    lower, upper : number, optional
        Where it begins and ends.

    Returns
    -------
    GeneralizedFunction
        The pulse. It is 1/2 at both ends.

    Raises
    ------
    ValueError
        If lower isn't below upper.

    See Also
    --------
    unit_step : Only up.

    Examples
    --------
    >>> F = pulse(-1, 1).fourier_transform()
    >>> round(F(2) - sin(2), 45)
    Num('0')

    A pulse times a wave, which no table has:

    >>> G = pulse(0, 1) * cos
    >>> round(abs(G.fourier_transform()(3) - integral(0, 1, lambda t: cos(t)*exp(-3*I*t))), 14)
    Num('0')
    """
    lower, upper = _real(lower, "lower"), _real(upper, "upper")
    if not lower < upper:
        raise ValueError("lower must be below upper")
    half = Num(1) / 2
    return GeneralizedFunction._make([("sign", 0, lower, 0, half), ("sign", 0, upper, 0, -half)])


def principal_value(a=0, power=1):
    """1/(t - a) as a generalized function, where the two sides of a cancel out.

    Parameters
    ----------
    a : number, optional
        Where it blows up.
    power : int, optional
        For ``1/(t - a)**power``, which is a derivative of 1/(t - a) times a number (Hadamard's finite part).

    Returns
    -------
    GeneralizedFunction
        The function.

    Raises
    ------
    ValueError
        If a isn't real, or power is below 1.

    See Also
    --------
    hilbert_transform : The convolution with 1/(pi t).

    Examples
    --------
    >>> principal_value().fourier_transform()
    <generalized function of w: -pi()*I*sign(w)>
    >>> principal_value().pair(lambda t: exp(-(t - 1)**2))
    Num('1.90744218824176')
    """
    power = _whole_number(power, "power")
    if power < 1:
        raise ValueError("power must be 1 or more")
    return GeneralizedFunction._make([("pole", power, _real(a, "a"), 0, 1)])
