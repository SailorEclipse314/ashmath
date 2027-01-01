"""Plain functions: sqrt(x), exp(x), sin(x), ... and pi() and e()."""

from inspect import cleandoc

from .arithmetic import _to_int, _top
from .state import _Uncertain, _WithUnits, _drawing, _keeps_units, _proving, _proving_complex, _tracing
from .num import Num

__all__ = ["sqrt", "root", "exp", "ln", "log", "sin", "cos", "tan", "sec", "csc", "cot",
           "asin", "acos", "atan", "asec", "acsc", "acot", "atan2", "sinh", "cosh", "tanh", "sech",
           "csch", "coth", "asinh", "acosh", "atanh", "floor", "ceil", "sign", "arg", "conjugate", "real", "imag", "is_real", "is_integer", "pi", "e"]


# ---------------------------------------------------------------------------
# Plain functions, so you can write sqrt(x) instead of x.sqrt().
# They also take ordinary Python numbers and strings: sqrt(2), sqrt("3+4i").
# Each one also knows its own derivative, which is what derivative() uses.
# ---------------------------------------------------------------------------

_SLOPES = {}       # each function's derivative rule, by name


def _number(z):
    """What a function works on when z isn't part of a formula or a derivative."""
    if isinstance(z, (Interval, _Taylor, ComplexInterval, _WithUnits)):
        return z
    if _proving_complex[0]:
        return ComplexInterval(z)
    return Interval(z) if _proving[0] else Num(z)


def _function(name, slope, doc):
    """Make a function like sin from the Num method of that name.

    slope(x, y) is its derivative at x, where y is the function's value at x.
    doc is its docstring.
    """
    _SLOPES[name] = slope
    method = getattr(Num, name)

    def f(z):
        if type(z) is Num and not _tracing[0] and not _proving[0] and not _proving_complex[0]:
            return method(z)                # by far the most common
        if _keeps_units(z):
            return getattr(z, name)()
        if isinstance(z, Expr) or (_tracing[0] and not isinstance(z, _Dual)):
            return _call(name, _as_expr(z))     # writing out a formula
        if isinstance(z, _Dual):
            value = f(z.val)
            return _dual(z.tag, value, _times(slope(z.val, value), z.eps))
        return getattr(_number(z), name)()
    f.__name__ = f.__qualname__ = name
    f.__doc__ = cleandoc(doc)
    return f


# The derivative rules, written with x for the input and y for the output.
sqrt = _function("sqrt", lambda x, y: 1 / (2 * y),
    """The square root.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The number whose square is z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    root : Cube roots and so on.
    sqrtm : The square root of a matrix.

    Notes
    -----
    Every number but 0 has two square roots, r and -r. This is the principal one: positive if z
    is positive, on the positive imaginary axis if z is negative, and else the one with a
    positive real part.

    Examples
    --------
    >>> sqrt(2)
    1.4142135623730950488016887242096980785696718753769
    >>> sqrt(-4)
    2i
    >>> sqrt("3+4i")
    2 + i
    >>> sqrt(Interval(4, 9))
    Interval('2', '3')
    >>> derivative(sqrt)
    lambda x: 1/(2*sqrt(x))
    """)
exp = _function("exp", lambda x, y: y,
    """The exponential function: e to the power z.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        ``e**z``, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    ln : The inverse of exp.
    expm : The exponential of a matrix.

    Notes
    -----
    For a complex number, ``exp(x + i*y) = exp(x)*(cos(y) + i*sin(y))``.

    Examples
    --------
    >>> exp(1)
    2.7182818284590452353602874713526624977572470937
    >>> exp(pi()*I)
    -1
    >>> derivative(exp)
    lambda x: exp(x)
    """)
ln = _function("ln", lambda x, y: 1 / x,
    """The natural logarithm, the inverse of exp.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The number w with exp(w) = z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ValueError
        If z is 0.

    See Also
    --------
    log : The logarithm in any base.
    exp : The inverse of ln.
    logm : The logarithm of a matrix.

    Notes
    -----
    exp has the same value at w and at ``w + 2*pi*i``, so there are many logarithms. This is the
    principal one, with an imaginary part above -pi and up to pi. It jumps at the negative numbers.

    Examples
    --------
    >>> ln(2)
    0.69314718055994530941723212145817656807550013436026
    >>> ln(e())
    1
    >>> ln(-1)
    3.1415926535897932384626433832795028841971693993751i
    >>> derivative(ln)
    lambda x: 1/x
    """)
sin = _function("sin", lambda x, y: cos(x),
    """The sine of an angle in radians.

    Parameters
    ----------
    z : number
        An angle in radians: a real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The sine of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    cos, tan : The cosine and the tangent.
    asin : The inverse of sin.
    sinh : The hyperbolic sine.

    Notes
    -----
    For degrees, multiply by ``pi()/180`` first. pi() is rounded, so sin(pi()) is tiny but not 0.

    Examples
    --------
    >>> sin(1)
    0.84147098480789650665250232163029899962256306079837
    >>> sin(pi()/6)
    0.5
    >>> sin(1 + I)
    1.2984575814159772948260423658078156203134365616352 + 0.63496391478473610825508220299150978151708195141938i
    >>> sin(Interval(1, 2))
    Interval('0.84147098480789650665250232163029899962256306079837', '1')
    >>> derivative(sin)
    lambda x: cos(x)
    """)
cos = _function("cos", lambda x, y: -sin(x),
    """The cosine of an angle in radians.

    Parameters
    ----------
    z : number
        An angle in radians: a real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The cosine of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    sin, tan : The sine and the tangent.
    acos : The inverse of cos.
    cosh : The hyperbolic cosine.

    Notes
    -----
    For degrees, multiply by ``pi()/180`` first. pi() is rounded, so cos(pi()/2) is tiny but not 0.

    Examples
    --------
    >>> cos(0)
    1
    >>> cos(1)
    0.54030230586813971740093660744297660373231042061792
    >>> cos(pi())
    -1
    >>> derivative(cos)
    lambda x: -sin(x)
    """)
tan = _function("tan", lambda x, y: 1 / cos(x) ** 2,
    """The tangent of an angle in radians.

    Parameters
    ----------
    z : number
        An angle in radians: a real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The tangent of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    sin, cos : tan(z) is sin(z)/cos(z).
    atan : The inverse of tan.
    tanh : The hyperbolic tangent.

    Notes
    -----
    tan is infinite at pi/2 and every pi further on. No Num is exactly pi/2, so tan(pi()/2) is a
    huge number and not an error.

    Examples
    --------
    >>> tan(1)
    1.5574077246549022305069748074583601730872507723815
    >>> tan(pi()/4)
    1
    >>> derivative(tan)
    lambda x: 1/cos(x)**2
    """)
sec = _function("sec", lambda x, y: y * tan(x),
    """The secant of an angle in radians.

    Parameters
    ----------
    z : number
        An angle in radians: a real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The secant of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    cos : sec(z) is 1/cos(z).
    asec : The inverse of sec.
    sech : The hyperbolic secant.

    Notes
    -----
    sec(z) is 1/cos(z). It is infinite at pi/2 and every pi further on.

    Examples
    --------
    >>> sec(0)
    1
    >>> sec(1)
    1.850815717680925617911753241398650193470396655094
    >>> derivative(sec)
    lambda x: sec(x)*tan(x)
    """)
csc = _function("csc", lambda x, y: -y * cot(x),
    """The cosecant of an angle in radians.

    Parameters
    ----------
    z : number
        An angle in radians: a real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The cosecant of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ZeroDivisionError
        If z is 0.

    See Also
    --------
    sin : csc(z) is 1/sin(z).
    acsc : The inverse of csc.
    csch : The hyperbolic cosecant.

    Notes
    -----
    csc(z) is 1/sin(z). It is infinite at 0 and every pi further on.

    Examples
    --------
    >>> csc(1)
    1.188395105778121216261599452374551003527829834098
    >>> csc(pi()/2)
    1
    >>> derivative(csc)
    lambda x: -csc(x)*cot(x)
    """)
cot = _function("cot", lambda x, y: -1 / sin(x) ** 2,
    """The cotangent of an angle in radians.

    Parameters
    ----------
    z : number
        An angle in radians: a real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The cotangent of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ZeroDivisionError
        If z is 0.

    See Also
    --------
    tan : cot(z) is 1/tan(z).
    acot : The inverse of cot.
    coth : The hyperbolic cotangent.

    Notes
    -----
    cot(z) is cos(z)/sin(z). It is infinite at 0 and every pi further on.

    Examples
    --------
    >>> cot(1)
    0.64209261593433070300641998659426562023027811391817
    >>> cot(pi()/4)
    0.99999999999999999999999999999999999999999999999999
    >>> derivative(cot)
    lambda x: -1/sin(x)**2
    """)
asin = _function("asin", lambda x, y: 1 / sqrt(1 - x * x),
    """The inverse sine: the angle whose sine is z.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The angle in radians. For z from -1 to 1 it is from -pi/2 to pi/2.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    sin : The sine.
    acos, atan : The other inverses.

    Notes
    -----
    For a real number above 1 or below -1 the answer is complex.

    Examples
    --------
    >>> asin(1)
    1.5707963267948966192313216916397514420985846996876
    >>> asin(0.5)
    0.52359877559829887307710723054658381403286156656252
    >>> asin(2)
    1.5707963267948966192313216916397514420985846996876 + 1.3169578969248167086250463473079684440269819714675i
    >>> derivative(asin)
    lambda x: 1/sqrt(1 - x**2)
    """)
acos = _function("acos", lambda x, y: -1 / sqrt(1 - x * x),
    """The inverse cosine: the angle whose cosine is z.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The angle in radians. For z from -1 to 1 it is from 0 to pi.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    cos : The cosine.
    asin, atan : The other inverses.
    angle : The angle between two vectors.

    Notes
    -----
    For a real number above 1 or below -1 the answer is complex.

    Examples
    --------
    >>> acos(0)
    1.5707963267948966192313216916397514420985846996876
    >>> acos(-1)
    3.1415926535897932384626433832795028841971693993751
    >>> acos(2)
    -1.3169578969248167086250463473079684440269819714675i
    >>> derivative(acos)
    lambda x: -1/sqrt(1 - x**2)
    """)
atan = _function("atan", lambda x, y: 1 / (1 + x * x),
    """The inverse tangent: the angle whose tangent is z.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The angle in radians. For a real z it is between -pi/2 and pi/2.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ValueError
        If z is i or -i, where atan is infinite.

    See Also
    --------
    tan : The tangent.
    atan2 : The angle of a point, all the way around.

    Examples
    --------
    >>> atan(1)
    0.78539816339744830961566084581987572104929234984378
    >>> 4*atan(1) == pi()
    True
    >>> derivative(atan)
    lambda x: 1/(x**2 + 1)
    """)
sinh = _function("sinh", lambda x, y: cosh(x),
    """The hyperbolic sine.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The hyperbolic sine of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    cosh, tanh : The other hyperbolic functions.
    asinh : The inverse of sinh.

    Notes
    -----
    sinh(z) is ``(exp(z) - exp(-z))/2``.

    Examples
    --------
    >>> sinh(0)
    0
    >>> sinh(1)
    1.1752011936438014568823818505956008151557179813341
    >>> derivative(sinh)
    lambda x: cosh(x)
    """)
cosh = _function("cosh", lambda x, y: sinh(x),
    """The hyperbolic cosine.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The hyperbolic cosine of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    sinh, tanh : The other hyperbolic functions.
    acosh : The inverse of cosh.

    Notes
    -----
    cosh(z) is ``(exp(z) + exp(-z))/2``. A hanging chain has the shape of cosh.

    Examples
    --------
    >>> cosh(0)
    1
    >>> cosh(1)
    1.5430806348152437784779056207570616826015291123659
    >>> derivative(cosh)
    lambda x: sinh(x)
    """)
tanh = _function("tanh", lambda x, y: 1 / cosh(x) ** 2,
    """The hyperbolic tangent.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The hyperbolic tangent of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    sinh, cosh : tanh(z) is sinh(z)/cosh(z).
    atanh : The inverse of tanh.

    Notes
    -----
    For a real z it is between -1 and 1.

    Examples
    --------
    >>> tanh(0)
    0
    >>> tanh(1)
    0.76159415595576488811945828260479359041276859725794
    >>> derivative(tanh)
    lambda x: 1/cosh(x)**2
    """)
asinh = _function("asinh", lambda x, y: 1 / sqrt(x * x + 1),
    """The inverse hyperbolic sine.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The number w with sinh(w) = z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    sinh : The hyperbolic sine.
    acosh, atanh : The other inverses.

    Examples
    --------
    >>> asinh(1)
    0.88137358701954302523260932497979230902816032826164
    >>> asinh(sinh(2))
    2
    >>> derivative(asinh)
    lambda x: 1/sqrt(x**2 + 1)
    """)
acosh = _function("acosh", lambda x, y: 1 / (sqrt(x - 1) * sqrt(x + 1)),
    """The inverse hyperbolic cosine.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The number w with cosh(w) = z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    cosh : The hyperbolic cosine.
    asinh, atanh : The other inverses.

    Notes
    -----
    For a real number below 1 the answer is complex.

    Examples
    --------
    >>> acosh(1)
    0
    >>> acosh(2)
    1.3169578969248167086250463473079684440269819714675
    >>> acosh(-1)
    3.1415926535897932384626433832795028841971693993751i
    """)
atanh = _function("atanh", lambda x, y: 1 / (1 - x * x),
    """The inverse hyperbolic tangent.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The number w with tanh(w) = z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ValueError
        If z is 1 or -1, where atanh is infinite.

    See Also
    --------
    tanh : The hyperbolic tangent.
    asinh, acosh : The other inverses.

    Notes
    -----
    For a real number above 1 or below -1 the answer is complex.

    Examples
    --------
    >>> atanh(0)
    0
    >>> atanh(0.5)
    0.54930614433405484569762261846126285232374527891137
    >>> derivative(atanh)
    lambda x: 1/(1 - x**2)
    """)


def sech(z):
    """The hyperbolic secant, 1/cosh(z).

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The hyperbolic secant of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    See Also
    --------
    cosh : The hyperbolic cosine.

    Examples
    --------
    >>> sech(0)
    1
    >>> sech(1)
    0.64805427366388539957497735322615032310848931207193
    """
    return 1 / cosh(z)


def csch(z):
    """The hyperbolic cosecant, 1/sinh(z).

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The hyperbolic cosecant of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ZeroDivisionError
        If z is 0.

    See Also
    --------
    sinh : The hyperbolic sine.

    Examples
    --------
    >>> csch(1)
    0.85091812823932154513384276328717528418172466091034
    """
    return 1 / sinh(z)


def coth(z):
    """The hyperbolic cotangent, 1/tanh(z).

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The hyperbolic cotangent of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ZeroDivisionError
        If z is 0.

    See Also
    --------
    tanh : The hyperbolic tangent.

    Examples
    --------
    >>> coth(1)
    1.3130352854993313036361612469308478329120139412404
    """
    return 1 / tanh(z)


def _of_reciprocal(f, slope, z):
    """f(1/z), where slope is the derivative rule for the whole of that."""
    if isinstance(z, _Dual):
        return _dual(z.tag, _of_reciprocal(f, slope, z.val), _times(slope(z.val), z.eps))
    if not isinstance(z, (int, float, complex, str, Num)):
        return f(1 / z)                         # part of a formula or a proof
    z = Num(z)
    if _tracing[0]:
        return f(1 / _as_expr(z))
    if _proving[0]:
        return f(1 / _number(z))
    # Near 1, -1, i and -i, rounding 1/z would spoil many digits of the answer.
    old = Num.precision
    gaps = [abs(z - point) for point in (1, -1, Num(0, 1), Num(0, -1))]
    Num.precision = old + 10 + max([0] + [-_top(gap._re) for gap in gaps if gap])
    try:
        result = f(1 / z)
    finally:
        Num.precision = old
    return result + 0


def asec(z):
    """The inverse secant: the angle whose secant is z.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The angle in radians. For z of 1 or more, or -1 or less, it is from 0 to pi.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ZeroDivisionError
        If z is 0.

    See Also
    --------
    sec : The secant.
    acos : asec(z) is acos(1/z).

    Notes
    -----
    For a real number between -1 and 1 the answer is complex.

    Examples
    --------
    >>> asec(1)
    0
    >>> asec(2)
    1.047197551196597746154214461093167628065723133125
    >>> asec(0.5)
    -1.3169578969248167086250463473079684440269819714675i
    """
    return _of_reciprocal(acos, lambda x: 1 / (x * x * sqrt((x - 1) / x) * sqrt((x + 1) / x)), z)


def acsc(z):
    """The inverse cosecant: the angle whose cosecant is z.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The angle in radians. For z of 1 or more, or -1 or less, it is from -pi/2 to pi/2.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ZeroDivisionError
        If z is 0.

    See Also
    --------
    csc : The cosecant.
    asin : acsc(z) is asin(1/z).

    Notes
    -----
    For a real number between -1 and 1 the answer is complex.

    Examples
    --------
    >>> acsc(1)
    1.5707963267948966192313216916397514420985846996876
    >>> acsc(2)
    0.52359877559829887307710723054658381403286156656252
    """
    return _of_reciprocal(asin, lambda x: -1 / (x * x * sqrt((x - 1) / x) * sqrt((x + 1) / x)), z)


def acot(z):
    """The inverse cotangent: the angle whose cotangent is z.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.

    Returns
    -------
    Num
        The angle in radians. For a real z it is from -pi/2 to pi/2.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ValueError
        If z is i or -i, where acot is infinite.

    See Also
    --------
    cot : The cotangent.
    atan : acot(z) is atan(1/z).

    Notes
    -----
    It jumps from -pi/2 to pi/2 at 0, and acot(0) is pi/2. Some books use 0 to pi instead. That
    is ``pi()/2 - atan(z)``.

    Examples
    --------
    >>> acot(1)
    0.78539816339744830961566084581987572104929234984378
    >>> acot(0)
    1.5707963267948966192313216916397514420985846996876
    >>> acot(-1)
    -0.78539816339744830961566084581987572104929234984378
    """
    if isinstance(z, (int, float, complex, Num, _Dual)) and z == 0:
        if isinstance(z, _Dual):
            return _dual(z.tag, acot(z.val), -z.eps)
        return pi() / 2
    return _of_reciprocal(atan, lambda x: -1 / (1 + x * x), z)


def atan2(y, x):
    """The angle of the point (x, y), all the way around.

    Parameters
    ----------
    y, x : number
        The coordinates of the point, which are real. Note that y comes first, like in y/x.

    Returns
    -------
    Num
        The angle in radians between the positive x-axis and the point, from -pi to pi. It is 0 for
        the point (0, 0).

    Raises
    ------
    ValueError
        If x or y isn't real, or for intervals that hold (0, 0) or go across the negative x-axis.

    See Also
    --------
    atan : Of y/x, which can't tell opposite points apart.
    arg : The angle of a complex number.

    Examples
    --------
    >>> atan2(1, 1)
    0.78539816339744830961566084581987572104929234984378
    >>> atan2(-1, -1)
    -2.3561944901923449288469825374596271631478770495313
    >>> atan2(0, -1)
    3.1415926535897932384626433832795028841971693993751
    """
    if any(isinstance(v, (Interval, _Taylor)) for v in (x, y)) or (
            _proving[0] and not _proving_complex[0]):
        return _angle_of_box(y, x)
    if isinstance(x, _Uncertain) or isinstance(y, _Uncertain):
        from ..error_propagation.propagating import propagate_errors
        return propagate_errors(atan2, y, x)
    if not all(is_real(v) for v in (x, y) if not isinstance(v, (Expr, ComplexInterval))):
        raise ValueError("atan2 needs real numbers")
    if _proving_complex[0]:
        return ComplexInterval(arg(_number(x) + Num(0, 1) * _number(y)))
    x, y = (v if isinstance(v, (Expr, _Dual, ComplexInterval)) else Num(v) for v in (x, y))
    if _tracing[0] and not isinstance(x, _Dual) and not isinstance(y, _Dual):
        x, y = _as_expr(x), _as_expr(y)
    return arg(x + Num(0, 1) * y)


def _angle_of_box(y, x):
    """atan2 for intervals, or for what a proof uses in place of a number."""
    x, y = (v if isinstance(v, (Interval, _Taylor)) else Interval(v) for v in (x, y))
    across, up = (v.c[0] if isinstance(v, _Taylor) else v for v in (x, y))
    if across.lower > 0:
        return atan(y / x)
    if up.lower > 0:
        return Interval.pi() / 2 - atan(x / y)
    if up.upper < 0:
        return -Interval.pi() / 2 - atan(x / y)
    if across.upper < 0 and up.lower >= 0 and not isinstance(y, _Taylor):
        return Interval.pi() + atan(y / x)
    raise ValueError("atan2 jumps somewhere in there: at (0, 0), or on the line left of it")


# ---- functions with steps ----

def _steps(name, rule, z):
    """rule(x) for a real x, where rule never falls. It's flat between its jumps."""
    if isinstance(z, Expr):
        if _drawing[0]:
            return Expr("f", name, z)
        raise _CantWrite(f"{name} can't be part of a formula")
    if isinstance(z, _Dual):
        return _steps(name, rule, _primal(z))
    if isinstance(z, _Taylor):
        low, high = rule(z.c[0].lower), rule(z.c[0].upper)
        if low != high and len(z.c) > 1:
            raise ValueError(f"{name} jumps somewhere in this interval")
        return _Taylor([Interval(low, high)] + [0] * (len(z.c) - 1))
    if isinstance(z, Interval):
        return Interval(rule(z.lower), rule(z.upper))
    if isinstance(z, ComplexInterval):
        raise ValueError(f"{name} needs real numbers")
    z = Num(z)
    if not z.is_real():
        raise ValueError(f"{name} needs a real number")
    return _number(rule(z))


def _floor(x):
    if x.is_integer():
        return x
    return Num(_to_int(x._re) - (1 if x < 0 else 0))


def floor(x):
    """Round down to a whole number.

    Parameters
    ----------
    x : number
        A real number or an Interval.

    Returns
    -------
    Num
        The largest whole number that is x or less.

    Raises
    ------
    ValueError
        If x isn't real.

    See Also
    --------
    ceil : Rounds up.

    Notes
    -----
    Negative numbers go down too, away from 0: floor(-2.7) is -3, while int(-2.7) is -2.

    Examples
    --------
    >>> floor(2.7)
    2
    >>> floor(-2.7)
    -3
    >>> floor(5)
    5
    """
    return _steps("floor", _floor, x)


def ceil(x):
    """Round up to a whole number.

    Parameters
    ----------
    x : number
        A real number or an Interval.

    Returns
    -------
    Num
        The smallest whole number that is x or more.

    Raises
    ------
    ValueError
        If x isn't real.

    See Also
    --------
    floor : Rounds down.

    Examples
    --------
    >>> ceil(2.2)
    3
    >>> ceil(-2.2)
    -2
    >>> ceil(5)
    5
    """
    return _steps("ceil", lambda x: -_floor(-x), x)


def sign(z):
    """The sign of a number: 1, -1 or 0.

    Parameters
    ----------
    z : number
        A real or complex number, or an Interval.

    Returns
    -------
    Num
        1 for a positive number, -1 for a negative one and 0 for 0. For a complex number it is
        z/abs(z), the number of size 1 in the same direction.

    See Also
    --------
    arg : The direction of a complex number as an angle.

    Examples
    --------
    >>> sign(5)
    1
    >>> sign(-5)
    -1
    >>> sign(0)
    0
    >>> sign(3 + 4*I)
    0.6 + 0.8i
    """
    if isinstance(z, (complex, str, Num, _Dual)):
        plain = Num(_primal(z))
        if not plain.is_real():
            z = z if isinstance(z, _Dual) else plain
            return z / abs(z)
    return _steps("sign", lambda x: Num((x > 0) - (x < 0)), z)


def root(z, n):
    """The n-th root, such as a cube root.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.
    n : int
        Which root, 1 or more: 2 for the square root, 3 for the cube root.

    Returns
    -------
    Num
        The principal n-th root of z, to Num.precision digits.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ValueError
        If n isn't a whole number of 1 or more.

    See Also
    --------
    sqrt : The square root.
    integer_root : The root of a whole number, rounded down.
    polyroots : All the roots of a polynomial.

    Notes
    -----
    A number has n different n-th roots. The principal one is ``exp(ln(z)/n)``, so root(-8, 3) isn't
    -2 but a complex number.

    Examples
    --------
    >>> root(8, 3)
    2
    >>> root(2, 12)
    1.0594630943592952645618252949463417007792043174942
    >>> root(-8, 3)
    1 + 1.7320508075688772935274463415058723669428052538104i
    """
    if _keeps_units(z):
        return z.root(n)
    if _tracing[0] and not isinstance(z, _Dual):
        z = _as_expr(z)
    if isinstance(z, Expr):
        return Expr("root", z, n)
    if isinstance(z, _Dual):
        value = root(z.val, n)
        return _dual(z.tag, value, _times(value / (n * z.val), z.eps))
    return _number(z).root(n)


def log(z, base=10):
    """The logarithm in any base, 10 if you leave it out.

    Parameters
    ----------
    z : number
        A real or complex number, an Interval or a ComplexInterval.
    base : number, optional
        The base of the logarithm.

    Returns
    -------
    Num
        The power of base that gives z, which is ``ln(z)/ln(base)``.
        For an interval, an interval that is sure to hold the answer.

    Raises
    ------
    ValueError
        If z is 0.
    ZeroDivisionError
        If base is 1.

    See Also
    --------
    ln : The natural logarithm, with base e.

    Examples
    --------
    >>> log(1000)
    3
    >>> log(8, 2)
    3
    >>> log(2)
    0.30102999566398119521373889472449302676818988146211
    """
    if _keeps_units(z):
        return z.log(base)
    if isinstance(z, Expr) or isinstance(base, Expr) or (
            _tracing[0] and not isinstance(z, _Dual) and not isinstance(base, _Dual)):
        return ln(_as_expr(z)) / _call("ln", _as_expr(base))
    if isinstance(z, _Dual) or isinstance(base, _Dual):
        return ln(z) / ln(base)
    if isinstance(base, _Taylor):
        return ln(z) / ln(base)
    if isinstance(z, ComplexInterval) or isinstance(base, ComplexInterval):
        return ComplexInterval(z).log(base)
    if isinstance(base, Interval) and not isinstance(z, _Taylor):
        z = Interval(z)
    return _number(z).log(base)


def real(z):
    """The real part of a number.

    Parameters
    ----------
    z : number
        A real or complex number, or a ComplexInterval.

    Returns
    -------
    Num
        x, if z is x + i*y.
        For a ComplexInterval, an Interval.

    See Also
    --------
    imag : The imaginary part.

    Examples
    --------
    >>> real(3 + 4*I)
    3
    >>> real(5)
    5
    """
    if isinstance(z, Expr):
        return _call("real", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, real(z.val), real(z.eps))
    if isinstance(z, _Flow):
        return z.part("real")
    if isinstance(z, ComplexInterval):
        return z.real
    return Num(z).real


def imag(z):
    """The imaginary part of a number.

    Parameters
    ----------
    z : number
        A real or complex number, or a ComplexInterval.

    Returns
    -------
    Num
        y, if z is x + i*y. This is a real number.
        For a ComplexInterval, an Interval.

    See Also
    --------
    real : The real part.

    Examples
    --------
    >>> imag(3 + 4*I)
    4
    >>> imag(5)
    0
    """
    if isinstance(z, Expr):
        return _call("imag", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, imag(z.val), imag(z.eps))
    if isinstance(z, _Flow):
        return z.part("imag")
    if isinstance(z, ComplexInterval):
        return z.imag
    return Num(z).imag


def conjugate(z):
    """The complex conjugate: the number with its imaginary part negated.

    Parameters
    ----------
    z : number
        A real or complex number, or a ComplexInterval.

    Returns
    -------
    Num
        x - i*y, if z is x + i*y.

    See Also
    --------
    real, imag : The two parts.

    Notes
    -----
    z times its conjugate is ``abs(z)**2``.

    Examples
    --------
    >>> conjugate(3 + 4*I)
    3 - 4i
    >>> (3 + 4*I)*conjugate(3 + 4*I)
    25
    """
    if isinstance(z, Expr):
        return _call("conjugate", z)
    if isinstance(z, _Dual):
        return _dual(z.tag, conjugate(z.val), conjugate(z.eps))
    if isinstance(z, _Flow):
        return z.part("conjugate")
    if isinstance(z, ComplexInterval):
        return z.conjugate()
    return Num(z).conjugate()


def arg(z):
    """The angle of a complex number.

    Parameters
    ----------
    z : number
        A real or complex number, or a ComplexInterval.

    Returns
    -------
    Num
        The angle in radians between the positive real axis and z, above -pi and up to pi. It is 0
        for 0.
        For a ComplexInterval, an Interval.

    See Also
    --------
    atan2 : The angle of a point (x, y).
    sign : The direction as a number of size 1.

    Notes
    -----
    Any z is ``abs(z)*exp(i*arg(z))``.

    Examples
    --------
    >>> arg(I)
    1.5707963267948966192313216916397514420985846996876
    >>> arg(-1)
    3.1415926535897932384626433832795028841971693993751
    >>> arg(1 - I)
    -0.78539816339744830961566084581987572104929234984378
    """
    if isinstance(z, Expr):
        return _call("arg", z)
    if isinstance(z, _Dual):
        v = z.val
        return _dual(z.tag, arg(v),
                     _times(imag(conjugate(v) * z.eps), 1 / (abs(v) ** 2)))
    if isinstance(z, ComplexInterval):
        return z.arg()
    return Num(z).arg()


def is_real(z):
    """Is this a real number?

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    bool
        True if the imaginary part is exactly 0.

    See Also
    --------
    is_integer : Is it a whole number?

    Examples
    --------
    >>> is_real(3)
    True
    >>> is_real(3 + 4*I)
    False
    >>> is_real(I**2)
    True
    """
    return Num(_primal(z)).is_real()


def is_integer(z):
    """Is this a whole number?

    Parameters
    ----------
    z : number
        A real or complex number.

    Returns
    -------
    bool
        True if z is real and has nothing after the decimal point.

    See Also
    --------
    is_real : Is it a real number?
    floor, ceil : Round to a whole number.

    Examples
    --------
    >>> is_integer(3)
    True
    >>> is_integer(2.5)
    False
    >>> is_integer(sqrt(16))
    True
    """
    return Num(_primal(z)).is_integer()


def pi():
    """Pi, the distance around a circle divided by the distance across it.

    Returns
    -------
    Num
        Pi, to Num.precision digits.

    See Also
    --------
    e : Euler's number.
    Interval.pi : An interval that is sure to hold pi.

    Notes
    -----
    In a formula it stays pi(), and is worked out only when you ask for a number.

    Examples
    --------
    >>> pi()
    3.1415926535897932384626433832795028841971693993751
    >>> f"{pi():.10f}"
    '3.1415926536'
    >>> derivative(lambda x: sin(pi()*x))
    lambda x: pi()*cos(pi()*x)
    """
    if _proving[0]:
        return ComplexInterval(Interval.pi()) if _proving_complex[0] else Interval.pi()
    return Expr("pi") if _tracing[0] else Num.pi()


def e():
    """Euler's number, the base of the natural logarithm.

    Returns
    -------
    Num
        e = 2.71828..., to Num.precision digits.

    See Also
    --------
    exp : Powers of e.
    Interval.e : An interval that is sure to hold e.

    Examples
    --------
    >>> e()
    2.7182818284590452353602874713526624977572470937
    >>> ln(e())
    1
    """
    if _proving[0]:
        return ComplexInterval(Interval.e()) if _proving_complex[0] else Interval.e()
    return Expr("e") if _tracing[0] else Num.e()


# These files need this one, and it needs them, so they are imported last,
# once everything above exists.
from .interval import Interval   # noqa: E402
from .complex_interval import ComplexInterval   # noqa: E402
from .taylor import _Taylor   # noqa: E402
from .dual import _Dual, _dual, _primal, _times   # noqa: E402
from .flows import _Flow   # noqa: E402
from .expressions import _CantWrite, Expr, _as_expr, _call   # noqa: E402
