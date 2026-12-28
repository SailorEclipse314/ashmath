"""Special functions inside proofs, and with intervals.

Each rule below writes a special function with four that cpp/special_series.cpp
has proven error bounds for:
    rgamma       1/gamma(z), which is never infinite
    loggamma     ln(gamma(z)), without jumps except at the negative numbers
    zeta         (s - 1) * zeta(s, a) for a > 0, which is never infinite
    zeta_without_pole     zeta(s, a) - 1/(s - 1), which isn't either
    hyper        hypergeometric series, where |z| < 1 if there are as many a as b + 1
"""

from functools import wraps
from inspect import signature

from ..core.state import _proving, _proving_complex
from ..core.num import I, Num
from ..core.arithmetic import _round
from ..core.interval import DOWN, UP, Interval
from ..core.complex_interval import ComplexInterval
from ..core.functions import exp, ln, pi, sin, cos, sqrt
from ..core.steps import _ends, _made, _reading, _Symbol, _Tape
from ..core.taylor import _is_none, _Taylor

__all__ = []

RULES = {}               # name -> (rule, which argument is the variable)


def _rule(*names, variable=0):
    def add(f):
        for name in names:
            RULES[name] = f, variable
        return f
    return add


# ---------------------------------------------------------------------------
# Numbers that go with a function, like the order of a Bessel function
# ---------------------------------------------------------------------------

def _fixed(x):
    if isinstance(x, _Taylor):
        raise TypeError("only the main argument can vary inside a proof. The others, such as "
                        "the order of a Bessel function, must be numbers")
    return ComplexInterval(x)


def _whole(x):
    """x as an int, or None if it isn't a whole number."""
    x = _fixed(x)
    return int(x.midpoint.real) if x.width == 0 and x.midpoint.is_integer() else None


def _over(top, bottom):
    return ComplexInterval(top) / bottom


def _hyper(z, a, b):
    return z._special("hyper", a, b)


def _rgamma(z):
    return z._special("rgamma")


def _rgamma_at(z, x):
    """1/gamma(x) for a number x. z only says where to write that down."""
    return _rgamma(z._other(_fixed(x)))


def _symmetric(f):
    """For a rule that uses i, though the function is real for real numbers."""
    @wraps(f)
    def rule(z, *rest):
        before = z.tape.mirrored
        result = f(z, *rest)
        z.tape.mirrored = before
        return result
    return rule


# ---------------------------------------------------------------------------
# Gamma and zeta
# ---------------------------------------------------------------------------

@_rule("gamma")
def _gamma(z):
    return 1 / _rgamma(z)


@_rule("loggamma")
def _loggamma(z):
    return z._special("loggamma")


@_rule("beta")
def _beta(a, b):
    some = a if isinstance(a, _Symbol) else b
    a, b = some._other(a), some._other(b)
    return _rgamma(a + b) / (_rgamma(a) * _rgamma(b))


@_rule("polygamma", variable=1)
def _polygamma(m, z):
    """With r = 1/gamma: psi = -r'/r, and if a derivative of it is P/r**n, the
    next one is (P'*r - n*P*r') / r**(n+1). A term of P is a list of how often
    r, r', r'', ... are multiplied."""
    m = _whole(m)
    if m is None or not 0 <= m <= 12:
        raise TypeError("polygamma needs a whole number from 0 to 12 inside a proof")
    terms = {(0, 1): -1}
    for n in range(1, m + 1):
        new = {}

        def add(powers, amount):
            new[tuple(powers)] = new.get(tuple(powers), 0) + amount
        for powers, amount in terms.items():
            for k, times in enumerate(powers):
                if times:
                    after = list(powers) + [0]
                    after[k] -= 1
                    after[k + 1] += 1
                    after[0] += 1
                    add(after[:-1] if not after[-1] else after, amount * times)
            after = list(powers)
            after[1] += 1
            add(after, -n * amount)
        terms = new
    r = [z._special("rgamma", derivative=k) for k in range(m + 2)]
    total = 0
    for powers, amount in terms.items():
        if amount:
            term = z._other(amount)
            for k, times in enumerate(powers):
                if times:
                    term = term * r[k] ** times
            total = term + total
    return total / r[0] ** (m + 1)


@_rule("lower_gamma", variable=1)
def _lower_gamma(s, x, regularized=False):
    s = _fixed(s)
    result = x ** s * _hyper(-x, [s], [s + 1]) / s
    return result * _rgamma_at(x, s) if regularized else result


@_rule("upper_gamma", variable=1)
def _upper_gamma(s, x, regularized=False):
    if regularized:
        return 1 - _lower_gamma(s, x, True)
    return 1 / _rgamma_at(x, s) - _lower_gamma(s, x)


@_rule("incomplete_beta")
def _incomplete_beta(x, a, b, regularized=False):
    a, b = _fixed(a), _fixed(b)
    result = x ** a * _hyper(x, [a, 1 - b], [a + 1]) / a
    return result / _beta(x._other(a), b) if regularized else result


@_rule("zeta")
def _zeta(s):
    return _hurwitz_zeta(s, 1)


@_rule("hurwitz_zeta")
def _hurwitz_zeta(s, a=1):
    a = _fixed(a)
    if not (a.is_real() and a.real.lower > 0):
        raise TypeError("hurwitz_zeta needs a > 0 inside a proof")
    return s._special("zeta", [a]) / (s - 1)


@_rule("dirichlet_eta")
def _dirichlet_eta(s):
    # (1 - 2**(1-s)) * zeta(s), in a form that isn't 0 * infinity at s = 1
    return s._special("zeta", [1]) * ln(2) * _hyper((1 - s) * ln(2), [1], [2])


@_rule("dirichlet_beta")
def _dirichlet_beta(s):
    return _dirichlet_l(s, [0, 1, 0, -1])


@_rule("dirichlet_l")
def _dirichlet_l(s, chi):
    chi = [_fixed(c) for c in chi]
    n = len(chi)
    if not n:
        raise TypeError("chi needs at least one value")
    total = sum(chi)
    has_pole = not (total.width == 0 and total == 0)
    result = s._other(0)
    for j in range(1, n + 1):
        c = chi[j % n]
        if not (c.width == 0 and c == 0):
            kind = "zeta" if has_pole else "zeta_without_pole"
            result = result + c * s._special(kind, [_over(j, n)])
    return n ** -s * (result / (s - 1) if has_pole else result)


@_rule("xi")
def _xi(s):
    return s._special("zeta", [1]) * exp(-s / 2 * ln(pi())) / _rgamma(s / 2 + 1)


@_rule("siegeltheta")
@_symmetric
def _siegeltheta(t):
    quarter, half = _over(1, 4), I * t / 2
    return (_loggamma(quarter + half) - _loggamma(quarter - half)) / (2 * I) - t / 2 * ln(pi())


@_rule("siegelz", "siegelz_rs")
@_symmetric
def _siegelz(t):
    return exp(I * _siegeltheta(t)) * _zeta(_over(1, 2) + I * t)


@_rule("polylog", variable=1)
def _polylog(s, z):
    s = _whole(s)
    if s is None or not 0 <= s <= 50:
        raise TypeError("polylog needs a whole number s from 0 to 50 inside a proof")
    if s == 0:
        return z / (1 - z)
    if s == 1:
        return -ln(1 - z)
    return z * _hyper(z, [1] * (s + 1), [2] * s)


# ---------------------------------------------------------------------------
# Hypergeometric, Bessel, Airy and elliptic functions
# ---------------------------------------------------------------------------

@_rule("hyper", variable=2)
def _hyper_function(a, b, z):
    return _hyper(z, [_fixed(x) for x in a], [_fixed(x) for x in b])


def _bessel(nu, z, sign):
    nu, n = _fixed(nu), _whole(nu)
    if n is not None and n < 0:
        return _bessel(-n, z, sign) * (sign ** n if sign < 0 else 1)
    power = (z / 2) ** (nu if n is None else n)
    return power * _hyper(sign * z ** 2 / 4, [], [nu + 1]) * _rgamma_at(z, nu + 1)


@_rule("besselj", variable=1)
def _besselj(nu, z):
    return _bessel(nu, z, -1)


@_rule("besseli", variable=1)
def _besseli(nu, z):
    return _bessel(nu, z, 1)


def _not_whole(nu, name):
    if _whole(nu) is not None:
        raise TypeError(f"{name} doesn't work with a whole order inside a proof yet")
    return _fixed(nu)


@_rule("bessely", variable=1)
def _bessely(nu, z):
    nu = _not_whole(nu, "bessely")
    return (_besselj(nu, z) * cos(pi() * nu) - _besselj(-nu, z)) / sin(pi() * nu)


@_rule("besselk", variable=1)
def _besselk(nu, z):
    nu = _not_whole(nu, "besselk")
    return (_besseli(-nu, z) - _besseli(nu, z)) * (pi() / (2 * sin(pi() * nu)))


def _airy(z, derivative):
    """The two parts of the Airy functions: Ai is the first minus the second, and
    Bi is sqrt(3) times their sum."""
    n, third = _whole(derivative), _over(1, 3)
    x = z ** 3 / 9
    first = _rgamma_at(z, 2 * third) * exp(-2 * third * ln(3))
    second = _rgamma_at(z, third) * exp(-third * ln(3))
    if n == 0:
        return first * _hyper(x, [], [2 * third]), second * z * _hyper(x, [], [4 * third])
    if n == 1:
        return first * z ** 2 / 2 * _hyper(x, [], [5 * third]), second * _hyper(x, [], [third])
    raise TypeError("only the first derivative of the Airy functions works inside a proof")


@_rule("airyai")
def _airyai(z, derivative=0):
    first, second = _airy(z, derivative)
    return first - second


@_rule("airybi")
def _airybi(z, derivative=0):
    first, second = _airy(z, derivative)
    return (first + second) * sqrt(3)


@_rule("ellipk")
def _ellipk(m):
    return _hyper(m, [_over(1, 2)] * 2, [1]) * pi() / 2


@_rule("agm")
def _agm(a, b=1):
    some = a if isinstance(a, _Symbol) else b
    a, b = some._other(a), some._other(b)
    return pi() * (a + b) / (4 * _ellipk(((a - b) / (a + b)) ** 2))      # where K has no value, neither has this


@_rule("nome")
def _nome(m):
    return exp(-pi() * _ellipk(1 - m) / _ellipk(m))


@_rule("ellipe")
def _ellipe(m, *more):
    if more:
        raise TypeError("only the complete ellipe(m) works inside a proof")
    return _hyper(m, [-_over(1, 2), _over(1, 2)], [1]) * pi() / 2


# ---------------------------------------------------------------------------
# Error functions and integrals
# ---------------------------------------------------------------------------

def _erf_series(z, sign):
    half = _over(1, 2)
    return 2 * z / sqrt(pi()) * _hyper(sign * z ** 2, [half], [3 * half])


@_rule("erf")
def _erf(z):
    return _erf_series(z, -1)


@_rule("erfc")
def _erfc(z):
    return 1 - _erf(z)


@_rule("erfi")
def _erfi(z):
    return _erf_series(z, 1)


@_rule("dawson")
def _dawson(z):
    return sqrt(pi()) / 2 * exp(-z ** 2) * _erfi(z)


def _fresnel(z, n):
    """The integral of (pi t**2/2)**n * 0F1(; n + 1/2; -(pi t**2/4)**2) from 0 to z."""
    a = _over(2 * n + 1, 4)
    return z ** (2 * n + 1) * (pi() / 2) ** n / (2 * n + 1) * _hyper(
        -(pi() * z ** 2 / 4) ** 2, [a], [n + _over(1, 2), a + 1])


@_rule("fresnels")
def _fresnels(z):
    return _fresnel(z, 1)


@_rule("fresnelc")
def _fresnelc(z):
    return _fresnel(z, 0)


def _euler(z):
    """Euler's constant, the slope of 1/gamma at 1."""
    return z._other(1)._special("rgamma", derivative=1)


def _exponential_part(z):
    """The sum of z**k / (k k!) for k = 1, 2, ..."""
    return z * _hyper(z, [1, 1], [2, 2])


@_rule("ei")
def _ei(z):
    return _euler(z) + ln(z) + _exponential_part(z)


@_rule("ei below 0")
def _ei_below_0(z):
    return _euler(z) + ln(-z) + _exponential_part(z)


@_rule("e1")
def _e1(z):
    return -_euler(z) - ln(z) - _exponential_part(-z)


@_rule("li")
def _li(z, offset=False):
    result = _ei(ln(z))
    return result - _ei(z._other(ln(2))) if offset else result


@_rule("li below 1")
def _li_below_1(z, offset=False):
    result = _ei_below_0(ln(z))
    return result - _ei(z._other(ln(2))) if offset else result


def _sine_part(z, sign):
    half = _over(1, 2)
    return z * _hyper(sign * z ** 2 / 4, [half], [3 * half, 3 * half])


def _cosine_part(z, sign):
    x = z ** 2 / 4 * sign
    return _euler(z) + ln(z) + x * _hyper(x, [1, 1], [2, 2, _over(3, 2)])


@_rule("si")
def _si(z):
    return _sine_part(z, -1)


@_rule("shi")
def _shi(z):
    return _sine_part(z, 1)


@_rule("ci")
def _ci(z):
    return _cosine_part(z, -1)


@_rule("chi")
def _chi(z):
    return _cosine_part(z, 1)


# ---------------------------------------------------------------------------
# Orthogonal polynomials: legendre(n, x) and the others, for whole n
# ---------------------------------------------------------------------------

POLYNOMIALS = ("legendre", "chebyt", "chebyu", "hermite", "laguerre", "jacobi", "gegenbauer")


def _outside_proof(f, *args):
    """f(*args) as if no proof was going on."""
    saved = _proving[0], _proving_complex[0]
    _proving[0] = _proving_complex[0] = 0
    try:
        return f(*args)
    finally:
        _proving[0], _proving_complex[0] = saved


def _polynomial(f, n, *rest):
    """The rule for f, one of the POLYNOMIALS."""
    n = _whole(n)
    if n is None or n < 0:
        raise TypeError(f"{f.__name__} needs a whole number n, 0 or more, inside a proof")
    *numbers, x = rest
    p = _outside_proof(f, n, *numbers)
    result = x._other(0)
    for top in reversed(p.numerators):
        result = result * x + top
    return result / p.denominator


# ---------------------------------------------------------------------------
# Inverse functions, for intervals. y is the inverse at x if f(y) = x, where f goes up. So it is enough to find a number y, however
# it was worked out, and to prove that f(y - tiny) < x < f(y + tiny).
# ---------------------------------------------------------------------------

INVERSES = {"lambertw": lambda y: y * exp(y), "erfinv": lambda y: _call_by_name("erf", y)}


def _call_by_name(name, y):
    from ..core.state import LIBRARY
    return LIBRARY[name](y)


def _enclosed(f, y, x=0):
    """An Interval that is sure to hold the place where the rising function f is x. y is about that place."""
    p = Num.precision
    Num.precision = p + 15
    try:
        for digits in (p + 5, p, p * 3 // 4, p // 2):
            tiny = Num(10) ** -digits * max(abs(y), Num(10) ** -p)
            low, high = Interval(y - tiny), Interval(y + tiny)
            if f(low).upper < x < f(high).lower:
                return Interval._make((_round(low._ends[0], p, DOWN), _round(high._ends[1], p, UP)))
    finally:
        Num.precision = p
    raise ValueError("these are too few digits to prove where this is")


def _inverse_of_box(f, x, *rest):
    """f(x) for one of the INVERSES and an Interval x."""
    name = f.__name__
    if any(isinstance(v, _Taylor) for v in (x,) + rest):
        raise TypeError(f"{name} works with intervals, but not where a proof needs its derivative")
    if isinstance(x, (int, float, Num)) and Num(x).is_real():
        x = Interval(x)
    if not isinstance(x, Interval) or any(rest):
        raise TypeError(f"{name} only works with real intervals" + (" and k = 0" if name == "lambertw" else ""))
    if name == "erfinv" and not (x.lower > -1 and x.upper < 1):
        raise ValueError("erfinv needs an interval between -1 and 1")
    if name == "lambertw" and not (x.lower >= 0 or (x.lower * Interval.e()).lower > -1):
        raise ValueError("lambertw needs an interval above -1/e")

    def number(v):
        old = Num.precision
        Num.precision = old + 20
        try:
            return _outside_proof(f, v)
        finally:
            Num.precision = old
    ends = [Interval(0) if not v else _enclosed(INVERSES[name], number(v), v) for v in (x.lower, x.upper)]
    found = Interval(ends[0].lower, ends[1].upper)
    return ComplexInterval(found) if _proving_complex[0] else found


def _mean(a, b):
    """agm(a, b) for intervals above 0. It always lies between the two means, and with rounding outwards so do the intervals."""
    while True:
        new = (a + b) / 2, sqrt(a * b)
        found = new[0] | new[1]
        if found.width >= (a | b).width:
            return a | b
        a, b = new


def _mean_of_boxes(name, args, kwargs):
    """agm or nome for real intervals above 0, or None if these are others."""
    if kwargs or any(not isinstance(x, (Interval, int, float, Num)) or isinstance(x, Num) and not x.is_real() for x in args):
        return None
    x = [Interval(v) for v in args]
    if name == "agm" and len(x) <= 2 and all(v.lower > 0 for v in x):
        a, b = x if len(x) == 2 else (x[0], Interval(1))
        return Interval(_mean(Interval(a.lower), Interval(b.lower)).lower, _mean(Interval(a.upper), Interval(b.upper)).upper)
    if name == "nome" and len(x) == 1 and x[0].lower > 0 and x[0].upper < 1:
        one, ends = Interval(1), []
        for m in (Interval(x[0].lower), Interval(x[0].upper)):                  # it goes up
            ends.append(exp(-Interval.pi() * _mean(one, sqrt(1 - m)) / _mean(one, sqrt(m))))
        return Interval(ends[0].lower, ends[1].upper)
    return None


# ---------------------------------------------------------------------------
# Calling them
# ---------------------------------------------------------------------------

def _proven(f, args, kwargs):
    """f(*args, **kwargs) for a special function f, inside a proof or with intervals."""
    name = f.__name__
    if name in INVERSES:
        return _inverse_of_box(f, *args, *kwargs.values())
    if name in ("agm", "nome") and not _proving_complex[0]:
        found = _mean_of_boxes(name, args, kwargs)
        if found is not None:
            return found
    if name in POLYNOMIALS:
        count = {"laguerre": 3, "gegenbauer": 3, "jacobi": 4}.get(name, 2)
        if len(args) < count and "x" not in kwargs:
            return _outside_proof(lambda: f(*args, **kwargs))        # the polynomial itself
        if "x" in kwargs:
            args = args + (0,) * (count - 1 - len(args)) + (kwargs.pop("x"),)
        rule, place = (lambda *args: _polynomial(f, *args)), -1
    elif name in RULES:
        rule, place = RULES[name]
        bound = signature(rule).bind(*args, **kwargs)        # names become places
        bound.apply_defaults()
        args, kwargs = bound.args, {}
    else:
        raise TypeError(f"{name} doesn't work inside proofs or with intervals")
    if any(isinstance(x, _Symbol) for x in args):
        return rule(*args, **kwargs)
    varying = [i for i, x in enumerate(args) if isinstance(x, _Taylor)]
    if len(varying) > 1:
        if name != "beta":
            raise TypeError("only the main argument can vary inside a proof")
        a, b = args
        r = [_proven(_RGAMMA, (x,), {}) for x in (a + b, a, b)]
        return r[0] / (r[1] * r[2])
    boxes = [i for i, x in enumerate(args) if isinstance(x, (Interval, ComplexInterval))]
    place = varying[0] if varying else boxes[0] if boxes and name in ("beta", "agm") else place % len(args)
    z = args[place]
    series = isinstance(z, _Taylor)
    box = ComplexInterval(z.c[0] if series else z)
    if box.is_real():
        if name == "ei" and box.real.upper < 0:
            rule = _ei_below_0
        if name == "li" and box.real.upper < 1:
            rule = _li_below_1
    order, p = (len(z.c) - 1 if series else 0), Num.precision
    function, is_real = _read_rule(name, rule, place, args, kwargs, p)
    pieces = [box] if series or _proving[0] else _pieces(box)
    c = [ComplexInterval(Interval._make(re), Interval._make(im)) for piece in pieces
         for re, im in function.series(_ends(piece), order, p + 10)]
    if series:
        if not is_real:
            raise ValueError(f"{name} isn't real here")
        return _composed([x.real for x in c], z)
    wants_real = is_real and box.is_real() and not _proving_complex[0]
    parts = [x.real for x in c], [x.imag for x in c]
    re, im = (Interval._make((_round(min(x.lower for x in part)._re, p, DOWN),
                              _round(max(x.upper for x in part)._re, p, UP))) for part in parts)
    return re if wants_real else ComplexInterval(re, im)


def _pieces(box):
    """A wide box in parts, as the bounds on small boxes are better."""
    def cut(x, n):
        ends = [x.lower + (x.upper - x.lower) * k / n for k in range(n)] + [x.upper]
        return [Interval(a, b) for a, b in zip(ends, ends[1:])]
    if box.width <= abs(box).upper / 1000:
        return [box]
    if box.is_real():
        return [ComplexInterval(x) for x in cut(box.real, 16)]
    return [ComplexInterval(x, y) for x in cut(box.real, 5) for y in cut(box.imag, 5)]


def _RGAMMA(z):
    """Stands for 1/gamma(z) in _proven."""


RULES[_RGAMMA.__name__] = _rgamma, 0
_known = {}              # functions that were read before


def _read_rule(name, rule, place, args, kwargs, p):
    """The rule as an Analytic of its variable, and if it's real for real numbers."""
    others = [x for i, x in enumerate(args) if i != place]
    key = name, rule, place, p, repr(others), repr(sorted(kwargs.items()))
    if name in POLYNOMIALS:
        key = key[:1] + key[2:]
    if key not in _known:
        if len(_known) > 200:
            _known.clear()
        tape = _Tape()
        z = tape.add("var")
        with _reading(p + 40):
            y = rule(*[z if i == place else x for i, x in enumerate(args)], **kwargs)
        _known[key] = _made(tape, y), tape.mirrored
    return _known[key]


def _composed(c, x):
    """The series c[0] + c[1]*(x - x0) + ..., where x0 is where x starts."""
    if len(c) == 1:
        return _Taylor(c)
    step, result = _Taylor([0] + x.c[1:]), _Taylor([c[-1]] + [0] * (len(c) - 1))
    for value in reversed(c[:-1]):
        result = result * step
        first = result.c[0]
        result.c[0] = value if _is_none(first) else first + value
    return result
