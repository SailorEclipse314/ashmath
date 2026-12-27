"""Integrals with a large number in them, and sums with many terms, as asymptotic series."""

from ..calculus.derivatives import derivative
from ..calculus.roots import find_root, polyroots
from ..calculus.to_infinity import _as_infinity
from ..core.expressions import _call, _evaluate, _Formula, _K, Expr
from ..core.functions import exp
from ..core.num import I, Num
from ..core.polynomial import _Q
from ..core.precision import _whole_number
from ..core.state import LIBRARY
from .expansions import _At, _count, _slope, _tree, AsymptoticSeries
from .growth_series import _0, _bernoulli, _clean, _compare, _expand, _largest, _More, _ONE, _Sum, _tiny, _TooHard, _Work

__all__ = ["laplace_method", "stationary_phase", "saddle_points", "saddle_point_method", "asymptotic_sum"]


# ---------------------------------------------------------------------------
# The integral of g(t) * exp(x*f(t)) for large x only depends on f and g close to a few places: where f is highest, for a
# real f. There, with t = a + d*s, the new variable is v = f(a) - f(t), and s is a series in v, found from
#
#     v = c * s**q * (1 + r(s)),   so   s = (v/c)**(1/q) * (1 + r(s))**(-1/q),
#
# which gets one term better each time that it is used. What is left are integrals of v**p * ln(v)**m * exp(-x*v), and they are known.
# For f = i*(a real function) the way in the plane is turned until v is above 0, and the same formulas come out.
# ---------------------------------------------------------------------------

def _contribution(work, f, g, a, d):
    """What the place a gives when t leaves it in the direction d, as a sum in x. f and g are formulas."""
    def at(tree, s):
        return _expand(work, tree, work.add(work.number(a), work.scale(s, d)), {}, {})
    v = work.term(Num(1), (_Q(1), _0, _0))                   # v = 1/X, and s begins like it
    start = at(f, v)
    near = work.around(start, "the exponent")
    if near is None:
        raise _TooHard("the exponent goes to infinity there")
    top, fall = near
    fall = work.scale(fall, Num(-1))
    S, k, c, _ = work.split(fall, "the exponent")
    if S or k[1] or k[2]:
        raise _TooHard("the exponent needs powers there, without logarithms")
    turned = work.scale(v, 1 / c)
    q = k[0]
    s = first = work.power(turned, 1 / q)
    # Newton's method doubles the number of right terms, so it begins with few. s is used without a cut here. Once nothing changes any
    # more, what is missing in it is smaller than the cut of the new one.
    whole, sizes = work, [work.most]
    while sizes[0] > 6:
        sizes.insert(0, sizes[0] // 2 + 2)
    near = Num(10) ** (-Num.precision // 2)
    for step in range(len(sizes) + 6):
        work = _Work(sizes[min(step, len(sizes) - 1)])
        now = work.scale(work.subtract(at(f, s), work.number(top)), Num(-1))
        new = work.subtract(s, work.multiply(work.subtract(now, v), work.divide(_slope(work, s), _slope(work, now))))
        done = work.most == whole.most and 0 < len(new.terms) <= len(s.terms) \
            and all(x[:2] == y[:2] and abs(x[2] - y[2]) <= abs(x[2]) * near for x, y in zip(new.terms, s.terms))
        s = new if done or not new.terms else _Sum(new.terms)
        if done:
            break
    else:
        raise _More
    work = whole
    slope = work.multiply(work.scale(_slope(work, s), Num(-1)), work.term(Num(1), (_Q(-2), _0, _0)))      # ds/dv
    inside = work.scale(slope if g is None else work.multiply(at(g, s), slope), d)
    if inside.top() is not None and not first.terms[0][1][0] > _0:
        raise _TooHard("the integral isn't finite there")
    out, one = [], _Q(1)
    for S, k, c in inside.terms:
        if S or k[2] or k[1].q != 1 or k[1].p > 0:
            raise _TooHard("the function in front must be made of powers and logarithms there")
        out += [((), m, c * w) for m, w in _gamma_integral(k[0] + one, -k[1].p)]
    cut = inside.cut
    if cut is not None:
        cut = (), (cut[1][0] + one, cut[1][1], cut[1][2])
    wave = work.exp(work.multiply(work.number(top), work.term(Num(1), (_Q(-1), _0, _0))))
    return work.multiply(wave, work.collect(out, cut))


def _gamma_integral(p, m):
    """The integral of v**(p - 1) * (-ln(v))**m * exp(-x*v) from 0 to infinity, as [(key, number)] in x."""
    if not _0 < p:
        raise _TooHard("the integral isn't finite there")
    gamma, binomial, factorial = LIBRARY["gamma"], LIBRARY["binomial"], LIBRARY["factorial"]
    if not m:
        return [((p, _0, _0), gamma(p.num()))]
    from ..calculus.taylor_series import _coefficients
    slopes = _coefficients(gamma, p.num(), m)
    return [((p, _Q(-j), _0), Num(binomial(m, j)) * (-1) ** (m - j) * slopes[m - j] * factorial(m - j)) for j in range(m + 1)]


# ---------------------------------------------------------------------------
# The places that matter
# ---------------------------------------------------------------------------

def _inside(low, high, n):
    """n places between the ends, where each can be infinite (None)."""
    out = []
    for j in range(1, n):
        u = Num(j) / n
        if low is None and high is None:
            u = 2 * u - 1
            out.append(4 * u / (1 - u * u))
        elif high is None:
            out.append(low + 4 * u / (1 - u))
        elif low is None:
            out.append(high - 4 * (1 - u) / u)
        else:
            out.append(low + (high - low) * u)
    return out


def _simple(slope, x):
    """x, or a short number next to it if the slope is 0 there."""
    from ..core.precision import _fraction_near
    q = _fraction_near(x, 12)
    for v in ([Num(0)] if abs(x) < Num("1e-8") else []) + ([Num(q[0]) / q[1]] if q and q[1] < 1000 else []):
        try:
            if abs(Num(slope(v))) <= Num(10) ** (8 - Num.precision):
                return v
        except (ArithmeticError, ValueError):
            pass
    return x


def _flat_places(f, low, high):
    """Where a real function has the slope 0 between the ends."""
    slope = derivative(f)

    def value(x):
        try:
            v = Num(slope(x))
            return v if v.is_real() else None
        except (ArithmeticError, ValueError):
            return None
    places = _inside(low, high, 160)
    values, found = [value(x) for x in places], []

    def keep(x):
        x = _simple(slope, x)
        if (low is None or x > low) and (high is None or x < high) and all(abs(x - y) > Num("1e-10") * max(1, abs(x)) for y in found):
            found.append(x)
    for j, v in enumerate(values):
        if v is None:
            continue
        before, after = values[j - 1] if j else None, values[j + 1] if j + 1 < len(values) else None
        if not v:
            keep(places[j])
        elif after is not None and v * after < 0:
            try:
                keep(find_root(slope, (places[j], places[j + 1])))
            except (ArithmeticError, ValueError):
                pass                                              # a jump
        elif before is not None and after is not None and before * v > 0 and abs(v) < abs(before) and abs(v) < abs(after):
            try:                                                  # it may only touch 0
                x = _simple(slope, find_root(slope, places[j]))
                if x.is_real() and abs(x - places[j]) < 2 * (places[j + 1] - places[j - 1]):
                    keep(x)
            except (ArithmeticError, ValueError):
                pass
    return sorted(found)


def _ends(lower, upper):
    out = []
    for v, sign in ((lower, -1), (upper, 1)):
        big = _as_infinity(v)
        if big is not None:
            if big.direction != sign:
                raise ValueError("lower must be below upper")
            out.append(None)
        else:
            v = Num(v)
            if not v.is_real():
                raise ValueError("the ends must be real. For other ways in the plane there is saddle_point_method")
            out.append(v)
    if None not in out and not out[0] < out[1]:
        raise ValueError("lower must be below upper")
    return out


def _sharp(slope, x):
    """x with as many digits as are used now."""
    if slope is None:
        return _exact(x)
    y = _simple(slope, x)
    if y is not x or not abs(Num(slope(x))) > Num(10) ** (8 - Num.precision):
        return y
    return find_root(slope, x)


def _exact(x):
    """An end like pi()/2 with more digits."""
    return x if len(str(x)) < 40 else _digits_again(x)


def _digits_again(x):
    place = _At(x, Num(1), "x") if Num.precision <= 50 else None
    return x if place is None else place.point()


def _given(at):
    return [Num(a) for a in (at if isinstance(at, (list, tuple)) else [at])]


def _trees(f, g):
    f_tree, var = _tree(f)
    g_tree = None if g is None else _tree(g)[0]
    return f_tree, g_tree, _Formula(f_tree, var)


def _series(parts, terms):
    """The series for [(f, g, place, slope, directions with signs)]."""
    ends = [_At(a, Num(1), "x") for _, _, a, _, _ in parts]

    def make(work):
        out = _Sum([])
        for (f, g, a, slope, ways), end in zip(parts, ends):
            a = end.point() if slope is None else _sharp(slope, a)
            for d, sign in ways:
                out = work.add(out, work.scale(_contribution(work, f, g, a, d), Num(sign)))
        return out
    return AsymptoticSeries(make, _At(None, Num(1), "x"), _count(terms))


def laplace_method(exponent, g=None, lower=None, upper=None, terms=3, at=None):
    """The integral of g(t)*exp(x*exponent(t)) for large x, as a series in x.

    Parameters
    ----------
    exponent : function
        A real formula. Only the place where it is highest matters.
    g : function, optional
        What stands in front of exp. It is 1 if you leave it out.
    lower, upper : number, inf or -inf, optional
        The ends of the integral, -inf and inf if you leave them out.
    terms : int, optional
        How many terms you want.
    at : number or list of numbers, optional
        Where the exponent is highest, if you know it. Otherwise it is searched for.

    Returns
    -------
    AsymptoticSeries
        The series in x.

    Raises
    ------
    ValueError
        If the exponent has no highest place, or g or the exponent is no sum of powers and logarithms close to it.

    See Also
    --------
    stationary_phase : For exp(i*x*...), where everything swings.
    saddle_point_method : For ways through the complex plane.
    integral : The integral for one x.

    Notes
    -----
    The highest place can be an end or lie inside, and there can be several that are equally high. If it is an end and the exponent is -t, this is
    Watson's lemma. g and the exponent can also begin with a root there, and g with a logarithm.

    If the highest place moves with x, change the variable first: for the integral of ``t**x*exp(-t)``, t = x*u gives
    ``x**(x + 1)`` times the integral of exp(x*(ln(u) - u)).

    Examples
    --------
    >>> laplace_method(lambda t: ln(t) - t, lower=0)             # Stirling's formula
    sqrt(2*pi())*exp(-x)/sqrt(x)*(1 + 1/(12*x) + 1/(288*x**2) + O(1/x**3))
    >>> laplace_method(lambda t: -t, lambda t: 1/(1 + t), lower=0, terms=4)
    1/x - 1/x**2 + 2/x**3 - 6/x**4 + O(1/x**5)
    >>> s = laplace_method(cos, lower=0, upper=pi(), terms=2)    # pi()*besseli(0, x)
    >>> s
    sqrt(2*pi())*exp(x)/(2*sqrt(x))*(1 + 1/(8*x) + O(1/x**2))
    >>> round(s(50)/(pi()*besseli(0, 50)), 4)
    Num('1')
    """
    f, g, whole = _trees(exponent, g)
    inf = LIBRARY["inf"]
    low, high = _ends(-inf if lower is None else lower, inf if upper is None else upper)
    slope = derivative(whole)

    def height(x):
        try:
            v = Num(whole(x))
        except (ArithmeticError, ValueError):
            try:                                            # like t*ln(t) at 0
                v = Num(LIBRARY["limit"](whole, x, 1 if x == low else -1))
            except (ArithmeticError, ValueError, TypeError):
                return None
        if not v.is_real():
            raise ValueError("the exponent must be real between the ends")
        return v
    ends = [x for x in (low, high) if x is not None]
    if at is not None:
        best = _given(at)
    else:
        candidates = [(height(x), x) for x in ends + _flat_places(whole, low, high)]
        candidates = [(h, x) for h, x in candidates if h is not None]
        if not candidates:
            raise ValueError("couldn't find where the exponent is highest. You can give it with at=")
        top = max(h for h, _ in candidates)
        near = Num(10) ** (12 - Num.precision) * max(1, abs(top))
        for x in _inside(low, high, 97):
            h = height(x)
            if h is not None and h > top + near:
                raise ValueError(f"the exponent is higher at {x:.5} than at any place found where it could be highest. You can give it with at=")
        best = [x for h, x in candidates if top - h <= near]
    parts = []
    for x in best:
        ways = [(Num(d), d) for d, end in ((1, high), (-1, low)) if end is None or x != end]
        parts.append((f, g, x, None if x in (low, high) or at is not None else slope, ways))
    return _series(parts, terms)


def stationary_phase(phase, g=None, lower=None, upper=None, terms=2, at=None):
    """The integral of g(t)*exp(i*x*phase(t)) for large x, as a series in x.

    Parameters
    ----------
    phase : function
        A real formula. The places where its slope is 0 matter, and the ends.
    g : function, optional
        What stands in front of exp. It is 1 if you leave it out.
    lower, upper : number, inf or -inf, optional
        The ends of the integral, -inf and inf if you leave them out.
    terms : int, optional
        How many terms you want.
    at : number or list of numbers, optional
        Where the slope is 0 inside, if you know it. Otherwise these places are searched for.

    Returns
    -------
    AsymptoticSeries
        The series in x. ``.real`` is the integral with cos in place of exp(i*...), and ``.imag`` that with sin.

    Raises
    ------
    ValueError
        If g or the phase is no sum of powers and logarithms close to one of the places.

    See Also
    --------
    laplace_method : For real exponents.
    fourier_transform : For the phase -t.

    Notes
    -----
    Elsewhere the waves cancel. A place inside gives a term with ``1/sqrt(x)`` or larger, and an end one with 1/x, if the slope isn't 0 there. At an
    infinite end the waves must cancel too, so the integral has to be finite.

    Examples
    --------
    >>> stationary_phase(lambda t: t**2, terms=1).real           # the integral of cos(x*t**2)
    sqrt(2*pi())/(2*sqrt(x))
    >>> s = stationary_phase(sin, lower=0, upper=pi(), terms=2).real
    >>> s                                                        # pi()*besselj(0, x)
    sqrt(pi())*cos(x)/sqrt(x) + sqrt(pi())*sin(x)/sqrt(x) - sqrt(pi())*cos(x)/(8*x**(3/2)) + sqrt(pi())*sin(x)/(8*x**(3/2)) + O(1/x**(5/2))
    >>> round(s(100) - pi()*besselj(0, 100), 5)
    Num('0')

    Only the ends matter here:

    >>> stationary_phase(lambda t: t, lambda t: 1/(1 + t), lower=0, upper=inf)
    I/x + 1/x**2 + O(1/x**3)
    """
    f, g, whole = _trees(phase, g)
    inf = LIBRARY["inf"]
    low, high = _ends(-inf if lower is None else lower, inf if upper is None else upper)
    slope, turned = derivative(whole), _K(I) * f
    flat = _flat_places(whole, low, high) if at is None else [x for x in _given(at) if x not in (low, high)]
    parts = [(turned, g, x, slope if at is None else None, [(Num(1), 1), (Num(-1), -1)]) for x in flat]
    parts += [(turned, g, x, None, [(Num(d), d)]) for d, x in ((1, low), (-1, high)) if x is not None]
    if not parts:
        raise ValueError("there is no place where the slope of the phase is 0, so the integral goes to 0 faster than any power of 1/x")
    return _series(parts, terms)


def saddle_points(f, near=None):
    """Where the derivative of an analytic function is 0.

    Parameters
    ----------
    f : function
        A formula of one complex variable.
    near : (number, number), optional
        Two opposite corners of the part of the plane to search, such as (-5 - 5*I, 5 + 5*I), which is also what it takes if you leave it
        out. For polynomials all are found.

    Returns
    -------
    list of Num
        The places, those with the smallest real part first.

    Raises
    ------
    ValueError
        If f isn't a formula.

    See Also
    --------
    saddle_point_method : What an integral through one of them is.
    find_root : One place where a function is 0.

    Notes
    -----
    If f isn't a polynomial, it tries many starting points. Some places can be missed. `count_zeros` of the derivative tells how many there are.

    Examples
    --------
    >>> saddle_points(lambda z: z**3/3 + z)
    [Num('-i'), Num('i')]
    >>> saddle_points(lambda z: exp(z) - 2*z, near=(-1 - I, 1 + I))[0] - ln(2)
    Num('0')
    """
    from ..core.expressions import _simplify, _diff
    tree, var = _tree(f)
    slope = _Formula(_simplify(_diff(tree, {})), var)
    try:
        from ..distribution_theory.distributions import _operator
        parts = {k: v for (k,), v in _operator(slope, 1).items() if v}
        top = max(parts, default=0)
        found = polyroots([parts.get(k, Num(0)) for k in range(top, -1, -1)]) if top else []
        found = [_shown(z) for z in found]
    except ValueError:
        a, b = (Num(-5, -5), Num(5, 5)) if near is None else map(Num, near)
        left, right = sorted((a.real, b.real))
        low, high = sorted((a.imag, b.imag))
        found, n = [], 9
        for j in range(n):
            for k in range(n):
                z = Num(left + (right - left) * (Num(2 * j + 1) / (2 * n)), low + (high - low) * (Num(2 * k + 1) / (2 * n)))
                try:
                    z = _shown(Num(find_root(slope, z)))
                except (ArithmeticError, ValueError):
                    continue
                if left <= z.real <= right and low <= z.imag <= high:
                    found.append(z)
    out = []
    for z in found:
        if all(abs(z - w) > Num("1e-15") * max(1, abs(z)) for w in out):
            out.append(z)
    return sorted(out, key=lambda z: (round(z.real, 15), z.imag))


def _shown(z):
    least = max(abs(z), Num(1)) * Num(10) ** (8 - Num.precision)
    return Num(*[p if abs(p) > least else 0 for p in (z.real, z.imag)])


def saddle_point_method(exponent, saddle, g=None, terms=3, direction=1):
    """What an integral of g(z)*exp(x*exponent(z)) through a saddle point is for large x, as a series in x.

    Parameters
    ----------
    exponent : function
        An analytic function.
    saddle : number
        A place where its derivative is 0, for example from saddle_points.
    g : function, optional
        What stands in front of exp. It is 1 if you leave it out.
    terms : int, optional
        How many terms you want.
    direction : number, optional
        About where the way goes: 1 for from left to right, I for upwards.

    Returns
    -------
    AsymptoticSeries
        The series in x.

    Raises
    ------
    ValueError
        If the derivative isn't 0 there.

    See Also
    --------
    saddle_points : Finds the places.
    laplace_method : For real integrals, where it finds the right place itself.
    contour_integral : The integral for one x.

    Notes
    -----
    The way of an integral of an analytic function can be moved. On the best way the real part of the exponent falls as fast as possible on both
    sides of the saddle, so only the saddle matters. Whether the way can be moved over this saddle, and over which others too, is up to you.

    Examples
    --------
    The Airy function is ``exp(x*(z**3/3 - z))`` integrated along the imaginary direction, over 2*pi*i. The way goes through z = 1... of the two
    saddles 1 and -1, so ``airyai(x**(2/3))`` is ``x**(1/3)`` times this:

    >>> s = saddle_point_method(lambda z: z**3/3 - z, 1, terms=2, direction=I) / (2*pi()*I)
    >>> s
    exp(-2*x/3)/(2*sqrt(pi())*sqrt(x))*(1 - 5/(48*x) + O(1/x**2))
    >>> round(root(30, 3)*s(30)/airyai(root(900, 3)), 3)
    Num('1')
    """
    f, g, whole = _trees(exponent, g)
    saddle, direction = Num(saddle), Num(direction)
    if not direction:
        raise ValueError("direction must not be 0")
    slope = derivative(whole)
    size = max(abs(Num(whole(saddle))), Num(1))
    if abs(Num(slope(saddle))) > size * Num(10) ** (15 - Num.precision):
        raise ValueError(f"the slope isn't 0 at {saddle}, so this is no saddle point")

    def ways():
        """The two directions in which the real part of the exponent falls fastest."""
        work, z = _Work(4), _sharp_complex(slope, saddle)
        v = _expand(work, f, work.add(work.number(z), work.term(Num(1), (_Q(1), _0, _0))), {}, {})
        _, fall = work.around(work.scale(v, Num(-1)), "the exponent")
        _, k, c, _ = work.split(fall, "the exponent")
        n = int(k[0].num())
        first = (abs(c) / c) ** (Num(1) / n)
        turns = [first * exp(2 * I * Num.pi() * j / n) for j in range(n)]
        turns = [Num(*[_clean(p, Num(1)) for p in (t.real, t.imag)]) for t in turns]
        side = [(t * direction.conjugate()).real for t in turns]
        return z, turns[max(range(n), key=lambda j: side[j])], turns[min(range(n), key=lambda j: side[j])]

    def make(work):
        z, on, back = ways()
        return work.subtract(_contribution(work, f, g, z, on), _contribution(work, f, g, z, back))
    return AsymptoticSeries(make, _At(None, Num(1), "x"), _count(terms))


def _sharp_complex(slope, z):
    parts = [Num(z.real), Num(z.imag)]
    short = [_simple(lambda v: 0, p) for p in parts]
    y = Num(*short)
    if abs(y - z) < Num("1e-30") * max(1, abs(z)) and abs(Num(slope(y))) < Num(10) ** (8 - Num.precision):
        return y
    return find_root(slope, z)


# ---------------------------------------------------------------------------
# Sums
# ---------------------------------------------------------------------------

def _area(work, s):
    """An antiderivative of a sum without exponentials, term by term."""
    out, cut = [], None
    for S, k, c in s.terms:
        if S:
            raise _TooHard("this needs terms made of powers and logarithms, without exp, sin and cos")
        if k[2] or k[1].q != 1:
            raise _TooHard("ln(ln(x)) and roots of ln(x) are too much here")
        a, m = 1 - k[0].num(), -k[1].p
        if not a:                                        # ln(x)**m/x
            out.append(((), (_0, _Q(0), _Q(-1)), c) if m == -1 else ((), (_0, _Q(-m - 1), _0), c / (m + 1)))
            continue
        for j in range(work.most + 2):                   # by parts: x**a*ln(x)**m/a - m/a * (one power of ln(x) less)
            c = c / a if not j else -c * (m + 1 - j) / a
            if not c:
                break
            out.append(((), (k[0] - 1, _Q(j - m), _0), c))
        else:
            cut = _largest(cut, ((), (k[0] - 1, _Q(work.most + 2 - m), _0)))
    if s.cut is not None:
        S, k = s.cut
        cut = _largest(cut, (S, (k[0] - 1, k[1] if k[0] != _Q(1) else k[1] - 1, k[2])))
    return work.collect(out, cut)


def _summed(work, s):
    """The sum up to n without its constant, by Euler and Maclaurin."""
    if any(S for S, _, _ in s.terms):
        raise _TooHard("this needs terms made of powers and logarithms, without exp, sin and cos")
    out = work.add(_area(work, s), work.scale(s, Num(1) / 2))
    slope, size = _slope(work, s), Num(1)
    for j in range(1, work.most + 2):
        size = size * (2 * j) * (2 * j - 1)
        if slope.top() is None or out.cut is not None and _compare(slope.top(), out.cut) <= 0:
            return out
        out = work.add(out, work.scale(slope, _bernoulli(2 * j) / size))
        slope = _slope(work, _slope(work, slope))
    return work.collect(out.terms, _largest(out.cut, slope.top()))


def asymptotic_sum(f, first=1, terms=5):
    """The sum f(first) + f(first + 1) + ... + f(n) for large n, as a series in n.

    Parameters
    ----------
    f : function
        A formula of one variable that looks like powers and logarithms far away.
    first : int, optional
        Where the sum starts.
    terms : int, optional
        How many terms you want.

    Returns
    -------
    AsymptoticSeries
        The series in n.

    Raises
    ------
    ValueError
        If f has exp, sin or cos in it that doesn't go away.

    See Also
    --------
    exact_sum : A formula for the sum, if there is one.
    nsum : Sums without an end, as numbers.
    asymptotic_series : For functions.

    Notes
    -----
    It uses the formula of Euler and Maclaurin. The constant comes from adding up the first hundred terms, with about ``Num.precision`` digits. If f goes
    down quickly enough, it is the whole sum without an end.

    Examples
    --------
    >>> asymptotic_sum(lambda k: 1/k)                            # harmonic numbers
    ln(n) + euler_gamma() + 1/(2*n) - 1/(12*n**2) + 1/(120*n**4) + O(1/n**6)
    >>> asymptotic_sum(ln)                                       # ln(n!)
    n*ln(n) - n + ln(n)/2 + ln(2*pi())/2 + 1/(12*n) + O(1/n**3)
    >>> s = asymptotic_sum(lambda k: 1/k**2, terms=3)
    >>> s
    pi()**2/6 - 1/n + 1/(2*n**2) + O(1/n**3)
    >>> s(1000) - sum(1/Num(k)**2 for k in range(1, 1001)) < Num("1e-9")
    True
    """
    tree, var = _tree(f)
    first = _whole_number(first, "first")
    whole, constants = _Formula(tree, var), {}
    place = _At(None, Num(1), "n")

    def constant():
        """What is left when the series is taken away, at n = 100 or further out."""
        digits = Num.precision
        if digits not in constants:
            end = max(100, first + 50)
            work = _Work(70)
            s = _summed(work, _expand(work, tree, place.sum(work), {}, {}))
            series = AsymptoticSeries(lambda _: s, place, 1)
            total = sum((Num(whole(Num(k))) for k in range(first, end + 1)), Num(0))
            values = []
            for more in (0, 37):
                total += sum((Num(whole(Num(k))) for k in range(end + 1, end + more + 1)), Num(0))
                values.append(total - sum(series._value(s, Num(end + more)), Num(0)))
            gap = abs(values[0] - values[1])
            constants[digits] = Num(0) if abs(values[1]) <= max(gap * 10, _tiny()) else values[1]
        return constants[digits]

    def make(work):
        s = _summed(work, _expand(work, tree, place.sum(work), {}, {}))
        return work.add(s, work.number(constant()))
    return AsymptoticSeries(make, place, _count(terms))
