"""Mathematical constants, worked out to any number of digits. (pi and e are in core.)"""

from ..core import state
from ..core.functions import cos, coth, exp, ln, pi, e, sin, sinh, sqrt
from ..core.integers import _digits
from ..core.num import Num
from ..number_theory.arithmetic_functions import divisors, mobius
from ..number_theory.combinatorics import lucas
from ..number_theory.primes import nextprime, sieve
from ..special.exponential_integrals import e1, li
from ..special.gamma_family import _log_glaisher, euler_gamma, gamma
from ..special.lambert_agm import lambertw
from ..special.zeta_family import dirichlet_beta, zeta

__all__ = ["golden_ratio", "silver_ratio", "plastic_ratio", "lemniscate_constant",
           "gauss_constant", "omega_constant", "feigenbaum_delta", "feigenbaum_alpha",
           "khinchin_constant", "levy_constant", "glaisher_constant", "soldner_constant",
           "liouville_constant", "champernowne_constant", "copeland_erdos_constant",
           "meissel_mertens_constant", "twin_prime_constant", "artin_constant", "mills_constant",
           "landau_ramanujan_constant", "sierpinski_constant", "gompertz_constant",
           "catalan_constant", "apery_constant", "golomb_dickman_constant",
           "fransen_robinson_constant", "erdos_borwein_constant",
           "reciprocal_fibonacci_constant", "dottie_number", "laplace_limit",
           "gelfond_constant", "gelfond_schneider_constant", "parabolic_constant",
           "square_ice_constant", "madelung_constant"]

_kept = {}         # name: (digits, value), the longest version so far


def _to_any_precision(f):
    """Work f() out with extra digits, keep the answer, and round it."""
    name = f.__name__

    def inner():
        if state._proving[0]:
            raise TypeError(f"{name} doesn't work inside proofs or with intervals")
        old = Num.precision
        if _kept.get(name, (0,))[0] < old:
            # f is a plain number even where a formula is being read
            tracing, naming = state._tracing[0], state._naming[0]
            state._tracing[0] = state._naming[0] = 0
            Num.precision = old + 20
            try:
                value = f()
            finally:
                Num.precision = old
                state._tracing[0], state._naming[0] = tracing, naming
            _kept[name] = old, value
        return _kept[name][1] + 0
    inner.__name__, inner.__doc__ = name, f.__doc__
    return inner


def _with_a_formula(f):
    """The same for a constant with a short formula. Printed formulas show that,
    and proofs use it to get an interval."""
    number = _to_any_precision(f)

    def inner():
        return f() if state._tracing[0] or state._proving[0] else number()
    inner.__name__, inner.__doc__ = f.__name__, f.__doc__
    return inner


# ---- algebraic numbers, and others with a short formula ----

@_with_a_formula
def golden_ratio():
    """The golden ratio (1 + sqrt(5))/2 = 1.6180339887..., where x**2 = x + 1."""
    return (1 + sqrt(5)) / 2


@_with_a_formula
def silver_ratio():
    """The silver ratio 1 + sqrt(2) = 2.4142135623..., where x**2 = 2*x + 1."""
    return 1 + sqrt(2)


@_to_any_precision
def plastic_ratio():
    """The plastic ratio 1.3247179572..., the real number where x**3 = x + 1."""
    return _newton(lambda x: x - (x ** 3 - x - 1) / (3 * x * x - 1), "1.32471795724474602596")


@_with_a_formula
def square_ice_constant():
    """Lieb's square ice constant (4/3)**(3/2) = 1.5396007178...: n molecules of
    ice in a flat square grid can be arranged in about 1.5396**n ways."""
    return 8 * sqrt(3) / 9


@_with_a_formula
def parabolic_constant():
    """The universal parabolic constant sqrt(2) + ln(1 + sqrt(2)) = 2.2955871493...:
    the length of a parabola's arc beside its focus, divided by half its width there."""
    return sqrt(2) + ln(1 + sqrt(2))


@_with_a_formula
def gelfond_constant():
    """Gelfond's constant e**pi = 23.1406926327..."""
    return exp(pi())


@_with_a_formula
def gelfond_schneider_constant():
    """The Gelfond-Schneider constant 2**sqrt(2) = 2.6651441426..."""
    return exp(sqrt(2) * ln(2))


@_with_a_formula
def levy_constant():
    """Levy's constant exp(pi**2 / (12 ln 2)) = 3.2758229187...: the bottom of the
    n-th convergent of almost every number grows like its n-th power."""
    return exp(pi() ** 2 / (12 * ln(2)))


# ---- from special functions ----

@_with_a_formula
def lemniscate_constant():
    """The lemniscate constant 2.6220575542...: what pi is for a circle, for the
    curve shaped like an 8 (half its length when each loop is 1 long)."""
    return gamma(Num(1) / 4) ** 2 / (2 * sqrt(2 * pi()))


@_with_a_formula
def gauss_constant():
    """Gauss's constant 1/agm(1, sqrt(2)) = 0.8346268416...,
    which is lemniscate_constant()/pi()."""
    return gamma(Num(1) / 4) ** 2 / (2 * pi() * sqrt(2 * pi()))


@_to_any_precision
def omega_constant():
    """The omega constant 0.5671432904..., where x * e**x = 1. It is lambertw(1)."""
    return lambertw(1)


@_with_a_formula
def gompertz_constant():
    """Gompertz's constant 0.5963473623...: the integral of exp(-x)/(1 + x)
    from 0 to infinity, e * e1(1)."""
    return e() * e1(1)


@_with_a_formula
def catalan_constant():
    """Catalan's constant 1 - 1/3**2 + 1/5**2 - 1/7**2 + ... = 0.9159655941...
    (For the Catalan numbers, see catalan.)"""
    return dirichlet_beta(2)


@_with_a_formula
def apery_constant():
    """Apery's constant zeta(3) = 1 + 1/2**3 + 1/3**3 + ... = 1.2020569031..."""
    return zeta(3)


@_with_a_formula
def sierpinski_constant():
    """Sierpinski's constant 2.5849817595...: the sum of r(k)/k for k up to n, where
    r(k) counts the ways to write k as a**2 + b**2, is about pi*ln(n) plus this."""
    return pi() * (2 * ln(2) + 3 * ln(pi()) + 2 * euler_gamma() - 4 * ln(gamma(Num(1) / 4)))


@_to_any_precision
def glaisher_constant():
    """The Glaisher-Kinkelin constant A = 1.2824271291..., where
    ln(A) = 1/12 - zeta'(-1)."""
    return exp(_log_glaisher())


@_to_any_precision
def soldner_constant():
    """The Ramanujan-Soldner constant 1.4513692348..., where li(x) = 0."""
    return _newton(lambda x: x - li(x) * ln(x), "1.45136923488338105028")


@_to_any_precision
def dottie_number():
    """The Dottie number 0.7390851332..., where cos(x) = x. Pressing the cos key of a
    calculator again and again leads there."""
    return _newton(lambda x: x - (x - cos(x)) / (1 + sin(x)), "0.73908513321516064166")


@_to_any_precision
def laplace_limit():
    """The Laplace limit 0.6627434193...: Kepler's equation can be solved by a power
    series in the eccentricity for every orbit whose eccentricity is below it."""
    # sqrt(y**2 - 1) for the y where y = coth(y)
    y = _newton(lambda y: y - (y - coth(y)) / (1 + 1 / sinh(y) ** 2), "1.19967864025773383392")
    return sqrt(y * y - 1)


def _newton(step, start):
    """Repeat x = step(x) from a start with 20 right digits."""
    x, digits = Num(start), 18
    while digits < Num.precision:
        x = step(x)
        digits = 2 * digits - 2
    return x


# ---- continued fractions ----

@_to_any_precision
def khinchin_constant():
    """Khinchin's constant 2.6854520010...: the geometric mean of the terms of the
    continued fraction of almost every number."""
    # ln(2) ln(K) = -sum_{k=2}^{N} ln(1 - 1/k) ln(1 + 1/k)
    #     + sum_n zeta(2n, N + 1)/n * (1 - 1/2 + ... + 1/(2n - 1))
    # (D. Bailey, J. Borwein and R. Crandall, 1997)
    N = 12
    total = -sum((ln(1 - Num(1) / k) * ln(1 + Num(1) / k) for k in range(2, N + 1)), Num(0))
    tiny = Num(10) ** -Num.precision
    n, alternating = 1, Num(1)
    while True:
        rest = zeta(2 * n) - sum((Num(1) / k ** (2 * n) for k in range(1, N + 1)), Num(0))
        term = rest / n * alternating
        total += term
        if abs(term) <= tiny:
            return exp(total / ln(2))
        alternating += Num(1) / (2 * n + 1) - Num(1) / (2 * n)
        n += 1


# ---- known by their digits, and quick sums ----

@_to_any_precision
def liouville_constant():
    """Liouville's constant 0.110001000000000000000001..., with a 1 at the places
    1!, 2!, 3!, ... It was the first number shown to be transcendental."""
    total, place, k = Num(0), 1, 1
    while place <= Num.precision:
        total += Num(10) ** -place
        k += 1
        place *= k
    return total


def _joined(numbers):
    """0.abc..., from the digits of a, b, c, ... one after the other."""
    text = ""
    for n in numbers:
        text += str(n)
        if len(text) > Num.precision:
            return Num("0." + text)


def _count(n, following):
    while True:
        yield n
        n = following(n)


@_to_any_precision
def champernowne_constant():
    """Champernowne's constant 0.12345678910111213..."""
    return _joined(_count(1, lambda n: n + 1))


@_to_any_precision
def copeland_erdos_constant():
    """The Copeland-Erdos constant 0.23571113171923..., made of the primes."""
    return _joined(_count(2, nextprime))


@_to_any_precision
def erdos_borwein_constant():
    """The Erdos-Borwein constant 1/1 + 1/3 + 1/7 + 1/15 + ... = 1.6066951524...,
    the sum of 1/(2**n - 1)."""
    total, n = Num(0), 1
    while n * n < 4 * Num.precision:         # Clausen's faster sum
        total += Num(2 ** n + 1) / ((2 ** n - 1) * 2 ** (n * n))
        n += 1
    return total


@_to_any_precision
def reciprocal_fibonacci_constant():
    """The sum of 1/F for the Fibonacci numbers F = 1, 1, 2, 3, 5, ...: 3.3598856662..."""
    total, a, b = Num(0), 1, 1
    while _digits(a) <= Num.precision:
        total += Num(1) / a
        a, b = b, a + b
    return total


@_to_any_precision
def madelung_constant():
    """The Madelung constant of table salt, 1.7475645946...: the energy that holds an
    ion in the crystal is this times that of one pair of neighbours. (It is often
    given with a minus sign.)"""
    # 12 pi times the sum of sech(pi/2 sqrt(m**2 + n**2))**2 for odd m, n > 0
    end = (Num.precision * 3 // 2) ** 2            # sech**2 is below 10**-precision there
    total = Num(0)
    for m in range(1, Num.precision * 3 // 2, 2):
        for n in range(1, m + 1, 2):
            if m * m + n * n > end:
                break
            q = exp(-pi() * sqrt(m * m + n * n))
            total += (4 if m == n else 8) * q / (1 + q) ** 2
    return 12 * pi() * total


# ---- products and sums over the primes ----

def _sum_over_primes(f, coefficient, first=2):
    """The sum of f(p) for the primes p from `first` up, where f(p) is
    coefficient(2)/p**2 + coefficient(3)/p**3 + ... and coefficient(n) < 3**n."""
    # The primes up to P are added one by one. The sum of 1/q**n for the others is
    # that of mobius(k)/k * ln(zeta(k*n) without the factors for the primes up to P).
    P = 60
    small = sieve(P)
    count = _digits_over(P // 3)
    Num.precision += Num.precision // 2        # big coefficients enlarge the rounding errors
    powers = [Num(1) / p for p in small]
    logs = [None, None]
    for n in range(2, count + 1):
        rest = zeta(n)
        for x in powers:
            rest *= 1 - x ** n
        logs.append(ln(rest))
    total = sum((f(Num(p)) for p in small if p >= first), Num(0))
    # collect what multiplies each logarithm
    c = [0, 0] + [coefficient(n) for n in range(2, count + 1)]
    for m in range(2, count + 1):
        total += logs[m] * sum((Num(mobius(m // n) * n) / m * c[n] for n in divisors(m) if n > 1),
                               Num(0))
    return total


def _digits_over(ratio):
    """How many steps of 1/ratio reach the working precision."""
    n, size, end = 1, ratio, 10 ** Num.precision
    while size < end:
        n, size = n + 1, size * ratio
    return n


@_to_any_precision
def meissel_mertens_constant():
    """The Meissel-Mertens constant 0.2614972128...: the sum of 1/p for the primes p
    up to n is about ln(ln(n)) plus this."""
    return euler_gamma() + _sum_over_primes(lambda p: ln(1 - 1 / p) + 1 / p, lambda n: Num(-1) / n)


@_to_any_precision
def twin_prime_constant():
    """The twin prime constant 0.6601618158..., the product of 1 - 1/(p - 1)**2 for
    the primes p > 2. There should be about 2*0.66*n/ln(n)**2 twin primes up to n."""
    return exp(_sum_over_primes(lambda p: ln(1 - 1 / (p - 1) ** 2),
                                lambda n: Num(2 - 2 ** n) / n, first=3))


@_to_any_precision
def artin_constant():
    """Artin's constant 0.3739558136..., the product of 1 - 1/(p(p - 1)) for the
    primes p: how often 2 should be a primitive root modulo a prime."""
    return exp(_sum_over_primes(lambda p: ln(1 - 1 / (p * (p - 1))),
                                lambda n: Num(1 - lucas(n)) / n))


@_to_any_precision
def landau_ramanujan_constant():
    """The Landau-Ramanujan constant 0.7642236535...: about 0.764*n/sqrt(ln(n)) of
    the numbers up to n are a sum of two squares."""
    # 1/sqrt(2) times the product of ((1 - 2**-m) zeta(m)/dirichlet_beta(m))**(1/(2m))
    # for m = 2, 4, 8, 16, ... (P. Flajolet and I. Vardi, 1996)
    m = 2
    while m < 4 * Num.precision:
        m *= 2
    product = Num(1)
    while m > 1:
        product = sqrt(product * (1 - Num(1) / 2 ** m) * zeta(m) / dirichlet_beta(m))
        m //= 2
    return sqrt(product / 2)


@_to_any_precision
def mills_constant():
    """Mills' constant A = 1.3063778838...: A**(3**n), rounded down, is a prime for
    every n = 1, 2, 3, ... (2, 11, 1361, 2521008887, ...). This is the smallest such A
    if the Riemann hypothesis is true."""
    p, n = 2, 1                                # each prime is the next one after p**3
    while 3 * _digits(p) < Num.precision + 10:
        p, n = nextprime(p ** 3), n + 1
    return exp(ln(Num(p) ** 3) / 3 ** (n + 1))


# ---- integrals from 0 to infinity ----

def _integral_to_infinity(f):
    """The integral of f(x, ln(x)) from 0 to infinity, for a smooth f that shrinks
    like exp(-x)."""
    # With ln(x) = u - exp(-u) both ends shrink very fast, and then the sum of
    # evenly spaced values is as good as the integral.
    tiny = Num(10) ** -(Num.precision - 5)

    def value(u):
        q = exp(-u)
        log = u - q
        x = exp(log)
        return f(x, log) * x * (1 + q)

    def side(start, step):
        total, u = Num(0), start
        while True:
            term = value(u)
            total += term
            if abs(term) <= tiny and abs(u) > 2:
                return total
            u += step

    step = Num(1) / 4
    total = side(Num(0), step) + side(-step, -step)
    while True:
        middle = side(step / 2, step) + side(-step / 2, -step)
        gap = abs(total - middle) * step       # each halving doubles the right digits
        total, step = total + middle, step / 2
        if gap <= tiny:
            return total * step


@_to_any_precision
def golomb_dickman_constant():
    """The Golomb-Dickman constant 0.6243299885...: the longest cycle of a random
    permutation of n things has about 0.624*n of them. A random whole number's largest
    prime factor has about 0.624 of its digits."""
    return _integral_to_infinity(lambda x, log: exp(-x - e1(x)))


@_to_any_precision
def fransen_robinson_constant():
    """The Fransen-Robinson constant 2.8077702420..., the integral of 1/gamma(x)
    from 0 to infinity."""
    return e() + _integral_to_infinity(lambda x, log: exp(-x) / (pi() ** 2 + log * log))


# ---- Feigenbaum's constants ----

def _feigenbaum(want_delta=False):
    """alpha or delta, from the function g with g(0) = 1 and
    g(x) = g(g(b*x)) / b, where b = g(1) = -1/alpha."""
    # g(x) = 1 + c[0] t + c[1] t**2 + ... with t = x**2. The equation has to hold at n
    # points t, which gives n equations for c, solved by Newton's method. delta is the
    # largest eigenvalue of the derivative of the right side. (K. Briggs, 1991)
    # Everything here is a whole number that stands for itself / one.
    digits = Num.precision - 10
    n = digits * 5 // 4 + 10 if want_delta else digits + 8
    one = 2 ** (10 * (digits + n + 20) // 3)   # solving loses up to n digits
    points = []
    for i in range(n):
        x = cos(Num(2 * i + 1) / (4 * n) * pi())
        points.append(int(x * x * 10 ** 20) * one // 10 ** 20)
    rows = [_powers(t, n, one) for t in points]

    c = [int(Num(x) * one) for x in ("-1.5276329970363", "0.1048151947874",
                                     "0.0267056705252", "-0.0035274096609")] + [0] * (n - 4)
    small = 10 ** (digits // 2 + 5)
    while True:
        b = one + sum(c)
        gaps, changes = [], []
        for t, row in zip(points, rows):
            value, slopes = _right_side(c, b, t, one)
            gaps.append(value - _g(c, row, one)[0])
            changes.append(slopes)
        step = _solver([[x - y for x, y in zip(row, slopes)]
                        for row, slopes in zip(rows, changes)], one)(gaps)
        c = [x + y for x, y in zip(c, step)]
        if max(map(abs, step)) * small < one:  # the next step would be below 10**-digits
            break
    b = one + sum(c)
    if not want_delta:
        return Num(-one) / b

    # repeat v = (derivative of the right side) v; other eigenvalues are far smaller
    changes = [_right_side(c, b, t, one)[1] for t in points]
    solve, v, delta = _solver(rows, one), [one] + [0] * (n - 1), 0
    while True:
        w = solve([sum(map(int.__mul__, row, v)) // one for row in changes])
        delta, before = w[0], delta
        if abs(delta - before) * 10 ** (digits + 5) < one:
            return Num(delta) / one
        v = [x * one // delta for x in w]


def _powers(t, count, one):
    """t, t**2, ..., t**count."""
    row = [t]
    for _ in range(count - 1):
        row.append(row[-1] * t // one)
    return row


def _g(c, row, one):
    """1 + c[0] t + c[1] t**2 + ... and its derivative by t, from the powers of t."""
    return (one + sum(map(int.__mul__, c, row)) // one,
            c[0] + sum((k + 1) * c[k] * row[k - 1] for k in range(1, len(c))) // one)


def _right_side(c, b, t, one):
    """g(g(b*x)) / b where x**2 = t, and its derivatives by each c."""
    bt = b * t // one
    inner = _powers(b * bt // one, len(c), one)
    y, y_slope = _g(c, inner, one)
    outer = _powers(y * y // one, len(c), one)
    z, z_slope = _g(c, outer, one)
    z_slope = 2 * y * z_slope // one           # by y instead of y**2
    value = z * one // b
    via_b = 2 * y_slope * bt // one            # b = 1 + sum(c) changes with each c too
    return value, [(p - value) * one // b + z_slope * (q + via_b) // b
                   for p, q in zip(outer, inner)]


def _solver(matrix, one):
    """A function that solves matrix * x = right for x, by LU decomposition."""
    rows, order = [list(row) for row in matrix], list(range(len(matrix)))
    n, bits = len(rows), one.bit_length() - 1
    for k in range(n):
        best = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[best] = rows[best], rows[k]
        order[k], order[best] = order[best], order[k]
        top = rows[k]
        for i in range(k + 1, n):
            row = rows[i]
            factor = row[k] = row[k] * one // top[k]
            row[k + 1:] = [x - (factor * y >> bits) for x, y in zip(row[k + 1:], top[k + 1:])]

    def solve(right):
        x = [right[i] for i in order]
        for i in range(n):
            x[i] -= sum(map(int.__mul__, rows[i][:i], x)) // one
        for i in reversed(range(n)):
            x[i] = (x[i] * one - sum(map(int.__mul__, rows[i][i + 1:], x[i + 1:]))) // rows[i][i]
        return x
    return solve


@_to_any_precision
def feigenbaum_delta():
    """Feigenbaum's first constant 4.6692016091...: in a system that turns chaotic by
    doubling its period again and again, such as x -> r*x*(1 - x) for a growing r, each
    doubling comes this many times sooner than the one before."""
    return _feigenbaum(want_delta=True)


@_to_any_precision
def feigenbaum_alpha():
    """Feigenbaum's second constant 2.5029078750...: how many times smaller the
    branches get at each doubling (see feigenbaum_delta). Some give it as negative."""
    return _feigenbaum()
