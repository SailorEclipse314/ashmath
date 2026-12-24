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
    """The Riemann-Siegel Z function by the Riemann-Siegel formula, for large t.

    Parameters
    ----------
    t : number
        A real number.

    Returns
    -------
    Num
        The same as siegelz(t), with every digit right.

    Raises
    ------
    ValueError
        If t isn't real.

    See Also
    --------
    siegelz : Also takes complex t.
    find_zeta_zeros : Where it is 0.

    Notes
    -----
    The formula is a sum of about sqrt(t / (2 pi)) cosines, and correction terms in powers of sqrt(2
    pi / t). It uses as many of those as Num.precision needs (the form is by J. Arias de Reyna). For
    large t it is far faster than siegelz.

    If t is too small to get all digits this way (below 1000 for 50 digits), it adds up the series
    like siegelz does.

    Examples
    --------
    >>> siegelz_rs(100)
    Num('2.6926970566644634749953798286850324206190216376727')
    >>> Num.precision = 15
    >>> siegelz_rs(1000)
    Num('0.997794637521587')
    >>> Num.precision = 50
    """
    t = _real(t, "siegelz_rs")
    if _native:
        return _native.siegelz_rs(t)
    return siegelz(t)


@_slopes_too
def theta_prime(t):
    """The derivative of the Riemann-Siegel theta function.

    Parameters
    ----------
    t : number
        A real number, or a complex one with an imaginary part between -1/2 and 1/2.

    Returns
    -------
    Num
        The derivative of siegeltheta at t.

    Raises
    ------
    ValueError
        If the imaginary part of t is too large.

    See Also
    --------
    siegeltheta : The function itself.

    Notes
    -----
    It is negative below t = 6.2898..., where theta has its lowest point. For large t it is about
    ln(t / (2 pi)) / 2, and zeta has about theta'(t) / pi zeros in every step of 1.

    Examples
    --------
    >>> theta_prime(1000)
    Num('2.5349390854530588050780686538713279168427771416443')
    >>> ln(1000 / (2 * pi())) / 2
    Num('2.5349391062863957842466574456209286715402547593054')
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
    """The n-th Gram point: where the Riemann-Siegel theta function is n pi.

    Parameters
    ----------
    n : int
        Which one, -1 or more.

    Returns
    -------
    Num
        The t with siegeltheta(t) = n pi. For n = -1 there are two, and you get the larger one.

    Raises
    ------
    ValueError
        If n isn't a whole number of -1 or more.

    See Also
    --------
    siegeltheta : The theta function.
    find_zeta_zeros : Uses these points.

    Notes
    -----
    There is usually one zero of zeta between two Gram points in a row (Gram's law), but not always.

    Examples
    --------
    >>> gram_point(0)
    Num('17.845599540410860816826338412519097035693287433696')
    >>> gram_point(10**6)
    Num('600270.45983434368950377429234325180084175385157683')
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
    """All zeros of the Riemann zeta function up to a height T.

    Parameters
    ----------
    T : number
        How far to go along the critical line.
    precision : int, optional
        How many significant digits you want.

    Returns
    -------
    list of Num
        The numbers t from small to large, with 0 < t <= T, where 1/2 + i t is a zero.

    Raises
    ------
    ValueError
        If precision is below 1, or there would be more than 30 million zeros (T above about 1.4
        * 10**7).

    See Also
    --------
    Riemann_von_Mangoldt : Only how many there are.
    gram_point : The points it starts from.

    Notes
    -----
    The function siegelz changes sign at each zero. Between two good Gram points it is known how
    many zeros there must be (Rosser's rule), so it takes smaller and smaller steps until it has
    seen that many sign changes, and then closes in on each one.

    The answer has every zero up to T, because at these heights they are all known to be on the
    critical line, and the number of them is checked. Up to about 12 digits it uses ordinary floats
    on all cores.

    Examples
    --------
    >>> find_zeta_zeros(30)
    [Num('14.13472514'), Num('21.02203964'), Num('25.01085758')]
    >>> find_zeta_zeros(15, precision=30)
    [Num('14.1347251417346937904572519836')]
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
    """How many zeros the Riemann zeta function has up to a height T.

    Parameters
    ----------
    T : number
        The height, above 0.
    precision : int, optional
        How many significant digits you want.
    exact : bool, optional
        If True, it counts them. Otherwise it uses a formula that is close.

    Returns
    -------
    Num or int
        The number of zeros with an imaginary part above 0 and up to T.

    Raises
    ------
    ValueError
        If T isn't positive or precision is below 1.

    See Also
    --------
    find_zeta_zeros : Lists them.

    Notes
    -----
    The formula is T/(2 pi) ln(T/(2 pi)) - T/(2 pi) + 7/8. It is less than 1 off for T below 280,
    and further off for larger T, but never by much.

    With the C++ core, exact=True uses Turing's method, which only looks at the zeros close to T. So
    it takes well under a second even for T = 10**10.

    Examples
    --------
    >>> Riemann_von_Mangoldt(30)
    Num('3.564656381')
    >>> Riemann_von_Mangoldt(30, exact=True)
    3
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
