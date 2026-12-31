"""Roots of functions and polynomials."""

from ..core.state import _wanted
from ..core.num import I, Num
from ..core.functions import exp
from ..core.matrix import _native
from ..core.precision import _round_to
from ..core.compiled import _compiled_slopes
from ..core.dual import _Dual, _primal
from ..core.flows import _depth, _plain, _rounded_slopes, _sampled
from .derivatives import _derivative_once, _value_and_slope

__all__ = ["find_root", "polyroots"]


# ---------------------------------------------------------------------------
# Root finding
#
# find_root(f, start) finds x with f(x) = 0. It uses Newton's method with
# the exact derivative (from derivative() above), in the form
#     x  ->  x - f*f' / (f'**2 - f*f'')
# which is just as fast on repeated roots like (x - 1)**2, where ordinary
# Newton slows to a crawl. To make sure every digit is right, the root is
# found again with more working digits, until two answers agree.
# ---------------------------------------------------------------------------

class _NoRoot(Exception):
    pass


def _polish(f, slopes, x, wp, scale=None):
    """Run the iteration from x with wp working digits until it settles.
    slopes(x) gives f'(x) and f''(x)."""
    Num.precision = wp
    small = Num(10) ** -(wp - 5)
    x = Num(x)
    fx = Num(f(x))
    noise = max(abs(fx), scale or 0) * Num(10) ** -(wp // 2)   # f this small is just rounding
    previous_step = None
    for _ in range(200):
        if not fx:
            return x
        a, b = slopes(x)
        if not a:
            if abs(fx) <= noise:
                return x
            raise _NoRoot("the slope is 0 there, so it can't tell which way to go")
        bottom = a * a - fx * b
        step = fx * a / bottom if bottom else fx / a
        # take smaller steps if a full one makes things worse
        for _ in range(40):
            new = x - step
            try:
                f_new = Num(f(new))
            except (ZeroDivisionError, ValueError, OverflowError):
                step /= 2                # f can't be worked out there
                continue
            if abs(f_new) <= abs(fx) or abs(step) <= small * abs(x):
                break
            step /= 2
        else:
            if abs(fx) <= noise:
                return x                 # already at the rounding-noise level
            raise _NoRoot("it didn't settle on a root from this starting point")
        x, fx = new, f_new
        size = abs(step)
        if size <= small * abs(x):
            return x
        if previous_step is not None and size >= previous_step and \
                size <= Num(10) ** -(wp // 3) * abs(x):
            return x                     # stuck at the rounding-noise level
        previous_step = size
    raise _NoRoot("it didn't settle on a root from this starting point")


def _bracket(f, slope, a, b, wp):
    """Narrow a sign change in a..b down until Newton's method can finish."""
    Num.precision = wp
    fa, fb = Num(f(a)), Num(f(b))
    if not (fa.is_real() and fb.is_real()):
        raise ValueError("with an interval, f must give real values at its ends")
    if not fa:
        return a, True
    if not fb:
        return b, True
    if (fa > 0) == (fb > 0):
        raise ValueError(f"f has the same sign at both ends ({fa} and {fb}), "
                         f"so the interval isn't sure to contain a root")
    x = (a + b) / 2
    width = abs(b - a)
    biggest = max(abs(fa), abs(fb))
    for _ in range(300):
        fx = Num(f(x))
        if not fx:
            return x, True
        if (fx > 0) == (fa > 0):
            a, fa = x, fx
        else:
            b, fb = x, fx
        if abs(b - a) <= width * Num(10) ** -12:
            mid = (a + b) / 2
            if abs(Num(f(mid))) > biggest:
                raise ValueError("f changes sign inside the interval by blowing "
                                 "up (like tan at pi/2), not by crossing 0")
            return mid, False
        s = Num(slope(x))
        guess = x - fx / s if s else None
        lo, hi = (a, b) if a < b else (b, a)
        # use Newton's step if it lands inside the interval, else halve it
        x = guess if guess is not None and guess.is_real() and lo < guess < hi \
            else (a + b) / 2
    return (a + b) / 2, False


def find_root(f, start, precision=None, _scale=None):
    """Find where a function is 0, or solve several equations.

    Parameters
    ----------
    f : function or list of functions
        The function that must be 0. For several equations with as many unknowns, a function that
        returns a list of what must be 0, or a list of functions.
    start : number, (a, b) or list
        Where to look: a guess, or an interval (a, b) where f changes sign. For several unknowns, a
        list with a guess for each. For a complex root, give a complex guess.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    Num or Vector
        The root, or a Vector with one number for each unknown.

    Raises
    ------
    ArithmeticError
        If it finds no root.
    ValueError
        If f has the same sign at both ends of the interval, or start doesn't fit f.

    See Also
    --------
    polyroots : All roots of a polynomial.
    proven_roots : All roots in an interval, with proof.
    proven_zeros : All complex zeros in a region, with proof.
    solve : Linear systems.

    Notes
    -----
    With an interval, a root inside it is guaranteed. With a guess, it finds the root that the guess
    leads to, which is usually the nearest one.

    Every digit has been checked by finding the root again with more working digits.

    Examples
    --------
    >>> find_root(lambda x: x**2 - 2, 1)
    1.4142135623730950488016887242096980785696718753769
    >>> find_root(lambda x: x**3 - x - 1, (1, 2))
    1.3247179572447460259609088544780973407344040569017
    >>> find_root(lambda x: x**2 + 1, 1 + I)
    i

    The equations x + y = 3 and ``x*y = 2``:

    >>> find_root(lambda x, y: [x + y - 3, x*y - 2], [0, 5])
    Vector(1, 2)
    """
    if not callable(f) and not isinstance(f, (list, tuple)):
        raise TypeError("f must be a function, like find_root(cos, 1)")
    p = Num.precision if precision is None else precision
    if not isinstance(p, int) or p < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    from .systems import _find_root_of_system, _is_system
    if _is_system(f, start):
        return _find_root_of_system(f, start, p)
    start = _primal(start) if not isinstance(start, (list, tuple)) else [_primal(v) for v in start]
    inside = isinstance(start, list) and len(start) == 2
    sample = _sampled(f, Num(start[0]) + (Num(start[1]) - Num(start[0])) * Num("0.4137") if inside else Num(start), near=not inside) \
        if inside or not isinstance(start, list) else None
    if isinstance(sample, _Dual):
        return _with_slopes(f, find_root(_plain(f, sample.tag), start, precision, _scale), _depth([sample]))
    d1 = _derivative_once(f)
    wanted_before = _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, p + 5)   # digits asked of solutions inside
    old = Num.precision
    wp = p + 15
    try:
        Num.precision = wp
        in_cpp = _compiled_slopes(f)
        if in_cpp:
            f, d1, d2 = in_cpp

            def slopes(x):
                return Num(d1(x)), Num(d2(x))
        else:
            def slopes(x):
                return _value_and_slope(d1, x)
        try:
            start_size = abs(Num(f(Num(start if not isinstance(start, (list, tuple))
                                       else start[0]))))
        except (ZeroDivisionError, ValueError, OverflowError):
            start_size = Num(1)
        if isinstance(start, (list, tuple)):
            if len(start) != 2:
                raise ValueError("an interval needs two ends, like (1, 2)")
            a, b = Num(start[0]), Num(start[1])
            if not (a.is_real() and b.is_real()):
                raise ValueError("the ends of an interval must be real")
            x, exact = _bracket(f, d1, a, b, wp)
            if exact:
                return _round_to(x, abs(x), p)
            lo, hi = (a, b) if a < b else (b, a)
        else:
            x, lo = Num(start), None
        try:
            x = _polish(f, slopes, x, wp, _scale)
            while True:
                wp = 2 * wp
                if wp > 40 * p + 400:
                    raise _NoRoot("its digits won't settle: the root may be "
                                  "very sensitive to rounding")
                better = _polish(f, slopes, x, wp, _scale)
                gap = abs(better - x)
                size = abs(better)
                x = better
                if gap <= size * Num(10) ** -(p + 2) or (not size and not gap):
                    break
        except (_NoRoot, ZeroDivisionError) as problem:
            if isinstance(problem, ZeroDivisionError):
                problem = "f couldn't be worked out along the way"
            raise ArithmeticError(f"couldn't find a root: {problem}. Try a "
                                  f"different starting point (a complex one "
                                  f"if the roots aren't real).") from None
        if lo is not None and not (lo <= x.real <= hi):
            raise ArithmeticError("the root it found is outside the interval")
        # last check: f really is (nearly) 0 there
        if abs(Num(f(x))) > max(start_size, Num(1), _scale or 0) * Num(10) ** -p:
            raise ArithmeticError("couldn't find a root: it settled where f "
                                  "isn't 0. Try a different starting point "
                                  "(a complex one if the roots aren't real).")
        if x and abs(x) <= Num(10) ** -(wp // 2):
            try:
                if not f(Num(0)):
                    x = Num(0)           # the root is 0 itself
            except (ValueError, ZeroDivisionError):
                pass
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return _round_to(x, abs(x), p)


def _with_slopes(f, x, depth):
    """A root x of f, when f has numbers in it that carry slopes. A step of Newton's method gives x the right ones.
    depth is how many slopes are inside each other."""
    old = Num.precision
    Num.precision = old + 10
    try:
        for _ in range(depth):
            value, slope = _value_and_slope(f, x)
            if abs(_primal(slope)) <= Num(10) ** -(old // 2):
                raise ZeroDivisionError("a repeated root has no derivative")
            x = x - value / slope
    finally:
        Num.precision = old
    return _rounded_slopes(x)


# ---------------------------------------------------------------------------
# All the roots of a polynomial
# ---------------------------------------------------------------------------

def polyroots(coefficients, precision=None):
    """All the roots of a polynomial, real and complex.

    Parameters
    ----------
    coefficients : list of numbers
        The coefficients from the highest power down: [1, 0, -2] is ``x**2 - 2``.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    list of Num
        The roots, real ones first from smallest to largest, then complex ones. Repeated roots are
        listed as often as they occur.

    Raises
    ------
    ValueError
        For the zero polynomial, which has every number as a root.

    See Also
    --------
    find_root : A root of any function.
    Polynomial : A polynomial with exact coefficients, lowest power first.
    factor : Factors a polynomial.

    Notes
    -----
    Every digit is checked.

    Examples
    --------
    >>> polyroots([1, 0, -2])
    [-1.4142135623730950488016887242096980785696718753769, 1.4142135623730950488016887242096980785696718753769]
    >>> polyroots([1, -3, 3, -1])
    [1, 1, 1]
    >>> polyroots([1, 0, 1])
    [-i, i]
    """
    p = Num.precision if precision is None else precision
    if not isinstance(p, int) or p < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    c = [Num(a) for a in coefficients]
    if any(isinstance(a, _Dual) for a in c):
        def value(x):
            total = c[0]
            for a in c[1:]:
                total = total * x + a
            return total
        return [_with_slopes(value, x, _depth(c)) for x in polyroots([_primal(a) for a in c], precision)]
    while c and not c[0]:
        c.pop(0)
    if not c:
        raise ValueError("the zero polynomial has every number as a root")
    zeros = 0
    while len(c) > 1 and not c[-1]:     # roots at 0
        c.pop()
        zeros += 1
    n = len(c) - 1
    roots = [Num(0)] * zeros
    if n == 0:
        return roots

    def poly(x):
        total = c[0]
        for a in c[1:]:
            total = total * x + a
        return total

    old = Num.precision
    Num.precision = p + 15
    try:
        Num.precision = p
        found = _native.separate_roots(c) if _native and n > 1 else None
        Num.precision = p + 15
        if found:
            roots += found
            approximate = []
        elif n == 1:
            approximate = [-c[1] / c[0]]
        else:
            approximate = _aberth(c, p + 15)
    finally:
        Num.precision = old
    for z in approximate:
        if not z:
            roots.append(Num(0))
            continue
        scale = Num(0)                   # size of the polynomial's terms near z
        for a in c:
            scale = scale * abs(z) + abs(a)
        roots.append(find_root(poly, z, precision=p, _scale=scale))
    real = sorted((r for r in roots if r.is_real()), key=lambda r: r)
    other = sorted((r for r in roots if not r.is_real()),
                   key=lambda r: (r.real, r.imag))
    return real + other


def _aberth(c, wp):
    """Approximate all roots with the Aberth-Ehrlich method."""
    n = len(c) - 1
    lead = c[0]
    radius = 1 + max(abs(a / lead) for a in c[1:])          # all roots lie inside
    size = Num(0)
    for k in range(1, n + 1):                               # a better starting size
        size = max(size, abs(c[k] / lead) ** (Num(1) / k))
    radius = min(radius, 2 * size) if size else radius
    z = [radius * exp(I * (2 * Num.pi() * k / n + Num("0.4"))) for k in range(n)]
    d = [a * (n - i) for i, a in enumerate(c[:-1])]           # derivative
    tiny = Num(10) ** -(wp // 2)
    for _ in range(2000):
        biggest = Num(0)
        for i in range(n):
            pz, dz = c[0], d[0]
            for a in c[1:]:
                pz = pz * z[i] + a
            for a in d[1:]:
                dz = dz * z[i] + a
            if not pz:
                continue
            w = pz / dz if dz else Num(1)
            s = Num(0)
            for j in range(n):
                if j != i:
                    gap = z[i] - z[j]
                    if gap:
                        s = s + 1 / gap
            step = w / (1 - w * s) if (1 - w * s) else w
            z[i] = z[i] - step
            biggest = max(biggest, abs(step) / max(abs(z[i]), Num(1)))
        if biggest < tiny:
            break
    return z
