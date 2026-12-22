"""The zeros of the Riemann zeta function on the critical line, and the
functions for finding them: the Riemann-Siegel Z function by the
Riemann-Siegel formula, the derivative of the theta function, Gram points,
and the number of zeros up to a height.

The work is done in C++ (cpp/zeros.cpp). Without the C++ core the same
answers come from slower Python code here.
"""

from ..core.num import I, Num
from ..core.functions import exp, ln
from ..core.precision import _special_guard, _whole_number
from ..core.slopes import _slopes_too
from .gamma_family import digamma
from .lambert_agm import lambertw
from .zeta_family import siegeltheta, siegelz

try:
    from .. import _native
    _native.zeta_zeros
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["siegelz_rs", "theta_prime", "gram_point", "find_zeta_zeros", "Riemann_von_Mangoldt"]


def _real(x, name):
    x = Num(x)
    if not x.is_real():
        raise ValueError(f"{name} needs a real number")
    return x


@_slopes_too
def siegelz_rs(t):
    """The Riemann-Siegel Z function Z(t) = e^(i theta(t)) zeta(1/2 + i t), for
    real t, by the Riemann-Siegel formula: a sum of about sqrt(t / 2 pi)
    cosines and a series of correction terms in powers of sqrt(2 pi / t).

        siegelz_rs(1000)                 # 0.99779463752158...
        siegelz_rs(10**6)                # -2.8061338784...

    It uses as many correction terms as Num.precision needs (J. Arias de
    Reyna's form of them), so every digit is right, like siegelz, but for
    large t it is far faster: Z(10**6) to 50 digits takes milliseconds.
    Where t is too small for the formula to reach Num.precision digits (below
    about 30, or below 1000 for 50 digits), it uses Euler-Maclaurin summation
    instead, as siegelz does. Near a zero it keeps going with more digits, so
    the answer still has Num.precision significant digits.
    """
    t = _real(t, "siegelz_rs")
    if _native:
        return _native.siegelz_rs(t)
    return siegelz(t)


@_slopes_too
def theta_prime(t):
    """The derivative of the Riemann-Siegel theta function,
    theta'(t) = Re psi(1/4 + i t/2) / 2 - log(pi) / 2 for real t, where psi
    is the digamma function. Complex t with |Im t| < 1/2 works too.

        theta_prime(1000)        # 2.53493908545305880507806865387...
        theta_prime(17.5)        # 0.51209384110932921934113684950...

    It is negative below t = 6.2898..., where theta has its lowest point, and
    grows like log(t / 2 pi) / 2.
    """
    t = Num(t)
    if _native and t.is_real():
        return _native.theta_prime(t)
    return _theta_prime(t)


@_special_guard
def _theta_prime(t):
    if abs(t.imag) >= Num("0.5"):
        raise ValueError("theta_prime needs |Im t| < 1/2")
    quarter = Num(1) / 4
    if t.is_real():
        return digamma(quarter + I * t / 2).real / 2 - ln(Num.pi()) / 2
    return (digamma(quarter + I * t / 2) + digamma(quarter - I * t / 2)) / 4 - ln(Num.pi()) / 2


def gram_point(n):
    """The n-th Gram point g_n, where the Riemann-Siegel theta function
    reaches n pi: theta(g_n) = n pi, for n = -1, 0, 1, 2, ...

        gram_point(0)        # 17.845599540410860816826338412519...
        gram_point(-1)       # 9.6669080561301921412615355231022...
        gram_point(10**6)    # 600270.45983434368950377429234325...

    Zeros of zeta tend to alternate with Gram points (Gram's law), which is
    how find_zeta_zeros finds them. g_-1 is the larger of the two points with
    theta = -pi; theta has its lowest point between them.
    """
    n = _whole_number(n, "gram_point")
    if n < -1:
        raise ValueError("gram_point needs n >= -1")
    if _native:
        return _native.gram_point(n)
    return _gram_point(n)


@_special_guard
def _gram_point(n):
    # theta(t) is about t/2 log(t / (2 pi e)) - pi/8, which Lambert's W turns around
    e = exp(Num(1))
    g = 2 * Num.pi() * exp(1 + lambertw(Num(8 * n + 1) / (8 * e)).real)
    target = n * Num.pi()
    tiny = Num(10) ** -(Num.precision - 2)
    for _ in range(200):
        step = (siegeltheta(g) - target) / theta_prime(g)
        g -= step
        if abs(step) <= tiny * g:
            break
    return g


def find_zeta_zeros(T, precision=10):
    """The zeros 1/2 + i gamma of the Riemann zeta function with 0 < gamma <= T,
    as a list of the gammas in order, each rounded to `precision` significant
    digits.

        find_zeta_zeros(50)
        # [14.13472514, 21.02203964, 25.01085758, 30.42487613, 32.93506159,
        #  37.58617816, 40.91871901, 43.32707328, 48.00515088, 49.77383248]
        find_zeta_zeros(30, precision=30)[0]    # 14.1347251417346937904572519836
        len(find_zeta_zeros(10**5))             # 138069, in under a second

    How it works: the Riemann-Siegel Z function changes sign at each zero.
    Between two good Gram points g_j and g_k (gram_point) there are k - j
    zeros (Rosser's rule), so Z is looked at in finer and finer steps there
    until it shows that many sign changes. Each zero is then closed in on.
    Up to about 12 digits this all runs in ordinary floats, on all cores.
    More digits are added by the secant method with siegelz_rs. The
    zeros found are all the zeros up to T, since every zero there is known
    to lie on the critical line, and their number is checked against N(T)
    (Riemann_von_Mangoldt with exact=True). A list of more than 30 million
    zeros (T above about 1.4e7) would take too much memory, so it raises
    ValueError.
    """
    T = _real(T, "find_zeta_zeros")
    precision = _whole_number(precision, "find_zeta_zeros")
    if precision < 1:
        raise ValueError("find_zeta_zeros needs a precision of 1 or more")
    if T <= 0:
        return []
    if _native:
        count = _native.count_zeta_zeros(float(T))
        if count > _MOST_ZEROS:
            raise ValueError(
                f"find_zeta_zeros({T}) would list {count:,} zeros, which takes about "
                f"{count * 232 / 1e9:.0f} GB; Riemann_von_Mangoldt(T, exact=True) counts them")
        return _native.zeta_zeros(float(T), precision)
    return _zeros(T, precision)


_MOST_ZEROS = 30_000_000   # about 7 GB as a list


def Riemann_von_Mangoldt(T, precision=10, exact=False):
    """N(T), the number of zeros of the Riemann zeta function with
    0 < Im s <= T, by the Riemann-von Mangoldt formula

        N(T) ~ T/(2 pi) log(T / (2 pi)) - T/(2 pi) + 7/8

    to `precision` significant digits. The true count differs from this by
    S(T) + O(1/T), where S(T) is small (|S(T)| < 1 for T below 280, and
    O(log T) in general). With exact=True it counts the zeros instead and
    returns a whole number. With the C++ core this uses Turing's method,
    which only needs the zeros near T, so it takes well under a second even
    for T = 10**10.

        Riemann_von_Mangoldt(100)               # 29.00234359
        Riemann_von_Mangoldt(100, exact=True)   # 29
        Riemann_von_Mangoldt(10**6, exact=True) # 1747146
        Riemann_von_Mangoldt(10**8, exact=True) # 248008025
    """
    T = _real(T, "Riemann_von_Mangoldt")
    precision = _whole_number(precision, "Riemann_von_Mangoldt")
    if precision < 1:
        raise ValueError("Riemann_von_Mangoldt needs a precision of 1 or more")
    if exact:
        if T <= 0:
            return 0
        if _native:
            return _native.count_zeta_zeros(float(T))
        return len(_zeros(T, 5))
    if T <= 0:
        raise ValueError("the Riemann-von Mangoldt formula needs T > 0")
    old = Num.precision
    Num.precision = precision + 10 + len(str(int(T)))
    try:
        x = T / (2 * Num.pi())
        value = x * ln(x) - x + Num(7) / 8
    finally:
        Num.precision = old
    return _rounded(value, precision)


def _rounded(x, digits):
    old = Num.precision
    Num.precision = digits
    try:
        return x + 0
    finally:
        Num.precision = old


# ---------------------------------------------------------------------------
# find_zeta_zeros in Python, for when the C++ core isn't built: the same
# method, with Num in place of floats.
# ---------------------------------------------------------------------------

def _zeros(T, digits):
    old = Num.precision
    Num.precision = 15                   # enough to find the sign changes
    try:
        points, next_n = [], -1          # (t, Z(t)) at Gram points, from n = -1

        def good(i):
            return (points[i][1] > 0) == ((i - 1) % 2 == 0)

        def add_point():
            nonlocal next_n
            g = _gram_point(next_n)
            points.append((g, siegelz(g)))
            next_n += 1

        # up to the first good Gram point at or above T, and 3 more for joining blocks
        while True:
            add_point()
            goods = [i for i in range(len(points)) if good(i)]
            past = [i for i in goods if points[i][0] >= T]
            if past and len([i for i in goods if i > past[0]]) >= 3:
                break
        if not good(0):
            raise ArithmeticError("the first Gram point isn't good")
        brackets, b = [], 0
        while points[goods[b]][0] < T:
            for end in range(b + 1, min(b + 5, len(goods))):
                found = _search_block(points[goods[b]:goods[end] + 1], goods[end] - goods[b])
                if found is not None:
                    brackets += found
                    b = end
                    break
            else:
                raise ArithmeticError(f"couldn't separate the zeros of zeta near t = {points[goods[b]][0]}")
        Num.precision = digits + 10
        tiny = Num(10) ** -(digits + 3)
        zeros = []
        for (a, _), (b, _) in brackets:
            x = _illinois((a, siegelz(a)), (b, siegelz(b)), tiny * b)
            if x <= T:
                zeros.append(x)
    finally:
        Num.precision = old
    return [_rounded(x, digits) for x in zeros]


def _search_block(points, expected, deepest=8):
    """The sign changes between the points [(t, Z(t)), ...], halving the steps
    until there are as many as expected; None if there never are."""
    def changes(ps):
        return [(ps[i - 1], ps[i]) for i in range(1, len(ps)) if (ps[i - 1][1] > 0) != (ps[i][1] > 0)]
    for _ in range(deepest + 1):
        found = changes(points)
        if len(found) == expected:
            return found
        finer = [points[0]]
        for (a, _), q in zip(points, points[1:]):
            t = (a + q[0]) / 2
            finer += [(t, siegelz(t)), q]
        points = finer
    return None


def _illinois(low, high, tolerance):
    """The zero of Z between low = (a, Z(a)) and high = (b, Z(b)), which have
    opposite signs, by the Illinois method."""
    (a, fa), (b, fb) = low, high
    side, last = 0, None
    for _ in range(200):
        c = (a * fb - b * fa) / (fb - fa)
        if last is not None and abs(c - last) <= tolerance:
            return c
        last, fc = c, siegelz(c)
        if not fc:
            return c
        if (fc > 0) == (fb > 0):
            b, fb = c, fc
            if side == -1:
                fa /= 2
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb /= 2
            side = 1
    return (a + b) / 2
