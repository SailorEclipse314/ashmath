"""Mathematical constants, worked out to any number of digits. (pi and e are in core.)"""

from functools import wraps

from ..core import state
from ..core.complex_interval import ComplexInterval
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

    @wraps(f)
    def inner():
        if state._proving[0]:
            if name not in _ROOTS:
                raise TypeError(f"{name} doesn't work inside proofs or with intervals")
            return _proven_root(name, inner)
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
    return inner


# Constants that are roots: a rising function that is 0 there. So a proof only needs its sign on both sides of the number.
_ROOTS = {"plastic_ratio": lambda x: x ** 3 - x - 1,
          "omega_constant": lambda x: x * exp(x) - 1,
          "dottie_number": lambda x: x - cos(x),
          "soldner_constant": li,
          "laplace_limit": lambda x: x * exp(sqrt(1 + x * x)) - 1 - sqrt(1 + x * x)}


def _proven_root(name, constant):
    """The constant as an interval, inside a proof."""
    from ..special.proven import _enclosed, _outside_proof

    def with_more_digits():
        Num.precision += 20
        try:
            return constant()
        finally:
            Num.precision -= 20
    found = _enclosed(_ROOTS[name], _outside_proof(with_more_digits))
    return ComplexInterval(found) if state._proving_complex[0] else found


def _with_a_formula(f):
    """The same for a constant with a short formula. Printed formulas show that,
    and proofs use it to get an interval."""
    number = _to_any_precision(f)

    @wraps(f)
    def inner():
        return f() if state._tracing[0] or state._proving[0] else number()
    return inner


# ---- algebraic numbers, and others with a short formula ----

@_with_a_formula
def golden_ratio():
    """The golden ratio, 1.6180339887...

    It is (1 + sqrt(5))/2, the positive number with ``x**2 = x + 1``. The ratio of two Fibonacci
    numbers in a row goes to it.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    silver_ratio : The next metallic ratio.
    fibonacci : The Fibonacci numbers.

    Examples
    --------
    >>> golden_ratio()
    Num('1.6180339887498948482045868343656381177203091798058')
    >>> continued_fraction(golden_ratio(), 8)
    [1, 1, 1, 1, 1, 1, 1, 1]
    """
    return (1 + sqrt(5)) / 2


@_with_a_formula
def silver_ratio():
    """The silver ratio, 2.4142135623...

    It is 1 + sqrt(2), the positive number with ``x**2 = 2*x + 1``.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    golden_ratio : The first metallic ratio.

    Examples
    --------
    >>> silver_ratio()
    Num('2.4142135623730950488016887242096980785696718753769')
    """
    return 1 + sqrt(2)


@_to_any_precision
def plastic_ratio():
    """The plastic ratio, 1.3247179572...

    It is the real number with ``x**3 = x + 1``.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    golden_ratio : The same with a square.

    Examples
    --------
    >>> plastic_ratio()
    Num('1.3247179572447460259609088544780973407344040569017')
    """
    return _newton(lambda x: x - (x ** 3 - x - 1) / (3 * x * x - 1), "1.32471795724474602596")


@_with_a_formula
def square_ice_constant():
    """Lieb's square ice constant, 1.5396007178...

    It is ``(4/3)**(3/2)``. There are about ``1.5396**n`` ways to arrange n molecules of ice in a
    flat square grid.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    madelung_constant : Another constant for crystals.

    Examples
    --------
    >>> square_ice_constant()
    Num('1.5396007178390020386910634146718865483936046700537')
    """
    return 8 * sqrt(3) / 9


@_with_a_formula
def parabolic_constant():
    """The universal parabolic constant, 2.2955871493...

    It is sqrt(2) + ln(1 + sqrt(2)). Cut a parabola through its focus, straight across. The length
    of the piece of the curve, divided by half the width there, is this for every parabola.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    Curve.length : Lengths of curves.

    Examples
    --------
    >>> parabolic_constant()
    Num('2.2955871493926380740342980491894903875978322036386')
    """
    return sqrt(2) + ln(1 + sqrt(2))


@_with_a_formula
def gelfond_constant():
    """Gelfond's constant, 23.1406926327...

    It is ``e**pi``, and it is transcendental.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    gelfond_schneider_constant : Another one from the same theorem.

    Examples
    --------
    >>> gelfond_constant()
    Num('23.1406926327792690057290863679485473802661062426')
    """
    return exp(pi())


@_with_a_formula
def gelfond_schneider_constant():
    """The Gelfond-Schneider constant, 2.6651441426...

    It is ``2**sqrt(2)``. Hilbert asked if it was transcendental, and Gelfond and Schneider proved
    that such powers are.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    gelfond_constant : Another one from the same theorem.

    Examples
    --------
    >>> gelfond_schneider_constant()
    Num('2.6651441426902251886502972498731398482742113137147')
    """
    return exp(sqrt(2) * ln(2))


@_with_a_formula
def levy_constant():
    """Levy's constant, 3.2758229187...

    It is ``e**(pi**2 / (12 ln(2)))``. The denominator of the n-th convergent of almost every number
    grows like the n-th power of it.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    khinchin_constant : Another constant like this.
    convergents : The convergents.

    Examples
    --------
    >>> levy_constant()
    Num('3.2758229187218111597876818824538438636084755259824')
    """
    return exp(pi() ** 2 / (12 * ln(2)))


# ---- from special functions ----

@_with_a_formula
def lemniscate_constant():
    """The lemniscate constant, 2.6220575542...

    It is for a lemniscate, a curve shaped like an 8, what pi is for a circle. If each loop is 1
    long from end to end, it is half the length of the whole curve.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    gauss_constant : This divided by pi.

    Examples
    --------
    >>> lemniscate_constant()
    Num('2.6220575542921198104648395898911194136827549514316')
    """
    return gamma(Num(1) / 4) ** 2 / (2 * sqrt(2 * pi()))


@_with_a_formula
def gauss_constant():
    """Gauss's constant, 0.8346268416...

    It is 1/agm(1, sqrt(2)), and also lemniscate_constant() / pi().

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    agm : The arithmetic-geometric mean.
    lemniscate_constant : This times pi.

    Examples
    --------
    >>> gauss_constant()
    Num('0.83462684167407318628142973279904680899399301349035')
    >>> 1 / agm(1, sqrt(2))
    Num('0.83462684167407318628142973279904680899399301349038')
    """
    return gamma(Num(1) / 4) ** 2 / (2 * pi() * sqrt(2 * pi()))


@_to_any_precision
def omega_constant():
    """The omega constant, 0.5671432904...

    It is the number with ``x e**x = 1``.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    lambertw : This is lambertw(1).

    Examples
    --------
    >>> omega_constant()
    Num('0.56714329040978387299996866221035554975381578718651')
    >>> omega_constant() * exp(omega_constant())
    Num('1')
    """
    return lambertw(1)


@_with_a_formula
def gompertz_constant():
    """Gompertz's constant, 0.5963473623...

    It is the integral of ``e**(-x) / (1 + x)`` over x from 0 to infinity, which is e() * e1(1).

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    e1 : The exponential integral.

    Examples
    --------
    >>> gompertz_constant()
    Num('0.59634736232319407434107849936927937607417786015255')
    """
    return e() * e1(1)


@_with_a_formula
def catalan_constant():
    """Catalan's constant, 0.9159655941...

    It is ``1 - 1/3**2 + 1/5**2 - 1/7**2 + ...``

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    dirichlet_beta : This is dirichlet_beta(2).
    catalan : The Catalan numbers, which are something else.

    Examples
    --------
    >>> catalan_constant()
    Num('0.91596559417721901505460351493238411077414937428167')
    """
    return dirichlet_beta(2)


@_with_a_formula
def apery_constant():
    """Apery's constant, 1.2020569031...

    It is ``1 + 1/2**3 + 1/3**3 + ...`` Roger Apery proved in 1978 that it isn't a fraction.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    zeta : This is zeta(3).

    Examples
    --------
    >>> apery_constant()
    Num('1.2020569031595942853997381615114499907649862923405')
    >>> zeta(3)
    Num('1.2020569031595942853997381615114499907649862923405')
    """
    return zeta(3)


@_with_a_formula
def sierpinski_constant():
    """Sierpinski's constant, 2.5849817595...

    Let r(k) be the number of pairs of whole numbers (a, b) with ``a**2 + b**2 = k``. Then the sum
    of r(k)/k for k up to n is about pi ln(n) plus this.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    landau_ramanujan_constant : Counts the numbers k.

    Examples
    --------
    >>> sierpinski_constant()
    Num('2.5849817595792532170658935873831711600880516518526')
    """
    return pi() * (2 * ln(2) + 3 * ln(pi()) + 2 * euler_gamma() - 4 * ln(gamma(Num(1) / 4)))


@_to_any_precision
def glaisher_constant():
    """The Glaisher-Kinkelin constant A, 1.2824271291...

    ln(A) is 1/12 - zeta'(-1). It appears in formulas for products like ``1**1 2**2 3**3 ... n**n``.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    k_function : That product.
    barnes_g : A related function.

    Examples
    --------
    >>> glaisher_constant()
    Num('1.282427129100622636875342568869791727767688927325')
    """
    return exp(_log_glaisher())


@_to_any_precision
def soldner_constant():
    """The Ramanujan-Soldner constant, 1.4513692348...

    It is the positive number where the logarithmic integral li is 0.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    li : The logarithmic integral.

    Examples
    --------
    >>> soldner_constant()
    Num('1.451369234883381050283968485892027449493032283648')
    """
    return _newton(lambda x: x - li(x) * ln(x), "1.45136923488338105028")


@_to_any_precision
def dottie_number():
    """The Dottie number, 0.7390851332...

    It is the number with cos(x) = x. If you press the cos key of a calculator again and again, you
    end up there.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    find_root : Solves other equations.

    Examples
    --------
    >>> dottie_number()
    Num('0.73908513321516064165531208767387340401341175890076')
    >>> cos(dottie_number())
    Num('0.73908513321516064165531208767387340401341175890076')
    """
    return _newton(lambda x: x - (x - cos(x)) / (1 + sin(x)), "0.73908513321516064166")


@_to_any_precision
def laplace_limit():
    """The Laplace limit, 0.6627434193...

    You can solve Kepler's equation for the orbit of a planet with a power series in the
    eccentricity. That works for every orbit whose eccentricity is below this.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    lambertw : Solves another equation.

    Examples
    --------
    >>> laplace_limit()
    Num('0.66274341934918158097474209710925290705623354911502')
    """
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
    """Khinchin's constant, 2.6854520010...

    It is the geometric mean of the terms in the continued fraction of almost every number.
    Fractions and square roots are exceptions.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    continued_fraction : The terms.
    levy_constant : Another constant like this.

    Examples
    --------
    >>> khinchin_constant()
    Num('2.6854520010653064453097148354817956938203822939945')
    """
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
    """Liouville's constant, 0.110001000000000000000001...

    It has a 1 at places 1!, 2!, 3!, ... after the point, and 0 at all others. It was one of the
    first numbers proven to be transcendental.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    factorial : The places.

    Examples
    --------
    >>> liouville_constant()
    Num('0.110001000000000000000001')
    """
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
    """Champernowne's constant, 0.12345678910111213...

    It is all whole numbers written one after the other.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    copeland_erdos_constant : The same with only primes.

    Examples
    --------
    >>> champernowne_constant()
    Num('0.12345678910111213141516171819202122232425262728293')
    """
    return _joined(_count(1, lambda n: n + 1))


@_to_any_precision
def copeland_erdos_constant():
    """The Copeland-Erdos constant, 0.23571113171923...

    It is all primes written one after the other.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    champernowne_constant : The same with all whole numbers.

    Examples
    --------
    >>> copeland_erdos_constant()
    Num('0.23571113171923293137414347535961677173798389971011')
    """
    return _joined(_count(2, nextprime))


@_to_any_precision
def erdos_borwein_constant():
    """The Erdos-Borwein constant, 1.6066951524...

    It is 1/1 + 1/3 + 1/7 + 1/15 + ..., the sum of ``1/(2**n - 1)``. Erdos proved that it isn't a
    fraction.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    reciprocal_fibonacci_constant : Another sum like this.

    Examples
    --------
    >>> erdos_borwein_constant()
    Num('1.6066951524152917637833015231909245804805796715058')
    """
    total, n = Num(0), 1
    while n * n < 4 * Num.precision:         # Clausen's faster sum
        total += Num(2 ** n + 1) / ((2 ** n - 1) * 2 ** (n * n))
        n += 1
    return total


@_to_any_precision
def reciprocal_fibonacci_constant():
    """The sum of 1/F for all Fibonacci numbers F, 3.3598856662...

    The sum is 1/1 + 1/1 + 1/2 + 1/3 + 1/5 + ...

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    fibonacci : The Fibonacci numbers.

    Examples
    --------
    >>> reciprocal_fibonacci_constant()
    Num('3.359885666243177553172011302918927179688905133732')
    """
    total, a, b = Num(0), 1, 1
    while _digits(a) <= Num.precision:
        total += Num(1) / a
        a, b = b, a + b
    return total


@_to_any_precision
def madelung_constant():
    """The Madelung constant of table salt, 1.7475645946...

    The energy that holds an ion in the crystal is this times the energy of one pair of neighbours.
    Some books give it with a minus sign.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    square_ice_constant : Another constant for crystals.

    Examples
    --------
    >>> madelung_constant()
    Num('1.7475645946331821906362120355443974034851614366247')
    """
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
    """The Meissel-Mertens constant, 0.2614972128...

    The sum of 1/p for the primes p up to n is about ln(ln(n)) plus this.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    euler_gamma : The same for all whole numbers.

    Examples
    --------
    >>> meissel_mertens_constant()
    Num('0.2614972128476427837554268386086958590515666482612')
    """
    return euler_gamma() + _sum_over_primes(lambda p: ln(1 - 1 / p) + 1 / p, lambda n: Num(-1) / n)


@_to_any_precision
def twin_prime_constant():
    """The twin prime constant, 0.6601618158...

    It is the product of ``1 - 1/(p - 1)**2`` for the primes p above 2. If a conjecture of Hardy and
    Littlewood is true, there are about ``2 * 0.66 * n / ln(n)**2`` pairs of twin primes up to n.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    artin_constant : Another product over the primes.

    Examples
    --------
    >>> twin_prime_constant()
    Num('0.66016181584686957392781211001455577843262336028473')
    """
    return exp(_sum_over_primes(lambda p: ln(1 - 1 / (p - 1) ** 2),
                                lambda n: Num(2 - 2 ** n) / n, first=3))


@_to_any_precision
def artin_constant():
    """Artin's constant, 0.3739558136...

    It is the product of 1 - 1/(p (p - 1)) for all primes p. Artin's conjecture says that 2 is a
    primitive root for this part of the primes.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    twin_prime_constant : Another product over the primes.

    Examples
    --------
    >>> artin_constant()
    Num('0.37395581361920228805472805434641641511162924860615')
    """
    return exp(_sum_over_primes(lambda p: ln(1 - 1 / (p * (p - 1))),
                                lambda n: Num(1 - lucas(n)) / n))


@_to_any_precision
def landau_ramanujan_constant():
    """The Landau-Ramanujan constant, 0.7642236535...

    About 0.764 n / sqrt(ln(n)) of the numbers up to n are a sum of two squares.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    sierpinski_constant : Counts in how many ways.

    Examples
    --------
    >>> landau_ramanujan_constant()
    Num('0.76422365358922066299069873125009232811679054139341')
    """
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
    """Mills' constant A, 1.3063778838...

    ``A**(3**n)``, rounded down, is a prime for every n = 1, 2, 3, ... The primes are 2, 11, 1361,
    2521008887, ... This is the smallest such A if the Riemann hypothesis is true.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    isprime : Checks a prime.

    Examples
    --------
    >>> mills_constant()
    Num('1.3063778838630806904686144926026057129167845851567')
    >>> floor(mills_constant()**27)
    Num('1361')
    """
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
    """The Golomb-Dickman constant, 0.6243299885...

    If you put n things in a random order, the longest cycle has about 0.624 n of them on average.
    The largest prime factor of a random whole number has about 0.624 of its digits.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    factorint : Prime factors.

    Examples
    --------
    >>> golomb_dickman_constant()
    Num('0.62432998854355087099293638310083724417964262018053')
    """
    return _integral_to_infinity(lambda x, log: exp(-x - e1(x)))


@_to_any_precision
def fransen_robinson_constant():
    """The Fransen-Robinson constant, 2.8077702420...

    It is the integral of 1/gamma(x) over x from 0 to infinity. That is close to e, which is the sum
    of 1/gamma(n) for n = 1, 2, 3, ...

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    gamma : The gamma function.

    Examples
    --------
    >>> fransen_robinson_constant()
    Num('2.8077702420285193652215011865577729323080859209302')
    """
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
    """Feigenbaum's first constant, 4.6692016091...

    Some systems turn chaotic by doubling their period again and again, such as x -> r x (1 - x)
    when r grows. Each doubling comes this many times sooner than the one before, and the number is
    the same for a lot of different systems.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    feigenbaum_alpha : The second constant.

    Examples
    --------
    >>> feigenbaum_delta()
    Num('4.6692016091029906718532038204662016172581855774758')
    """
    return _feigenbaum(want_delta=True)


@_to_any_precision
def feigenbaum_alpha():
    """Feigenbaum's second constant, 2.5029078750...

    It says how many times smaller the branches get each time the period doubles. Some books give it
    as negative.

    Returns
    -------
    Num
        The constant, to Num.precision digits.

    See Also
    --------
    feigenbaum_delta : The first constant, which explains the doubling.

    Examples
    --------
    >>> feigenbaum_alpha()
    Num('2.5029078750958928222839028732182157863812713767271')
    """
    return _feigenbaum()
