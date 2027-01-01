"""Lambert W and the arithmetic-geometric mean."""

from ..core.num import I, Num
from ..core.functions import exp, ln, sqrt
from ..core.precision import _special_guard, _whole_number

try:
    from .. import _native
    _native.polygamma
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["lambertw", "agm"]


@_special_guard
def lambertw(z, k=0):
    """The Lambert W function: the w with ``w e**w = z``.

    Parameters
    ----------
    z : number
        A real or complex number.
    k : int, optional
        Which branch, because there are many solutions.

    Returns
    -------
    Num
        w.

    Raises
    ------
    ValueError
        If k isn't a whole number, or z is 0 and k isn't 0.

    See Also
    --------
    ln : The inverse of e**w.
    omega_constant : lambertw(1).

    Notes
    -----
    Branch 0 is real for z of -1/e or more. Branch -1 is real for z from -1/e up to 0, and gives the
    other real solution there.

    z can also be a real Interval, for branch 0. Then the answer is an Interval that is sure to hold every value.

    Examples
    --------
    >>> lambertw(1)
    0.56714329040978387299996866221035554975381578718651
    >>> w = lambertw(Num("-0.2"), -1)
    >>> w
    -2.5426413577735264242938061566618482901614749075294
    >>> w * exp(w)
    -0.2
    """
    z = Num(z)
    k = _whole_number(k, "lambertw")
    if not z:
        if k == 0:
            return Num(0)
        raise ValueError("W_k(0) is infinite for k != 0")
    e_ = Num.e()
    branch_gap = e_ * z + 1                    # 0 at the branch point z = -1/e
    if not branch_gap and k in (0, -1):
        return Num(-1)
    # a starting guess
    real_minus_one = k == -1 and z.is_real() and -1 / e_ < z < 0
    # near the branch point -1/e: W_0 meets W_-1 (from above the real
    # axis) and W_1 (from below)
    near = abs(branch_gap) < Num("0.3")
    # W_0 is complex left of -1/e, and a real guess there would stay real
    left = k == 0 and z.real < Num("-0.3") and abs(z) < Num("1.2")
    if left or near and (k == 0 or real_minus_one or (k == -1 and z.imag > 0) or (k == 1 and z.imag < 0)):
        p = sqrt(2 * branch_gap)                 # series around the branch point
        if k != 0:
            p = -p
        w = -1 + p - p * p / 3 + 11 * p ** 3 / 72
    elif k == 0 and abs(z) < 1:
        w = z - z * z + Num(3) / 2 * z ** 3
    elif k == 0 and abs(z) < 10:
        w = ln(1 + z) if abs(1 + z) > Num("0.1") else Num("-0.3") + Num("1.3") * I * (1 if z.imag >= 0 else -1)
    elif real_minus_one:
        L1 = ln(-z)
        L2 = ln(-L1)
        w = L1 - L2 + L2 / L1
    else:
        L1 = ln(z) + 2 * Num.pi() * I * k
        L2 = ln(L1)
        w = L1 - L2 + L2 / L1
    tiny = Num(10) ** -(Num.precision - 3)
    for _ in range(200):
        ew = exp(w)
        f = w * ew - z
        if not f:
            break
        wp1 = w + 1
        if not wp1:
            break
        step = f / (ew * wp1 - (w + 2) * f / (2 * wp1))
        w = w - step
        if abs(step) <= tiny * (abs(w) + tiny):
            break
    else:
        raise ArithmeticError("Lambert W iteration didn't converge")
    if z.is_real() and ((k == 0 and z >= -1 / e_) or (k == -1 and -1 / e_ <= z < 0)):
        w = w.real
    return w


@_special_guard
def agm(a, b=1):
    """The arithmetic-geometric mean of two numbers.

    Parameters
    ----------
    a, b : number
        Real or complex numbers. b is 1 if you leave it out.

    Returns
    -------
    Num
        What you get if you replace a and b by (a + b)/2 and sqrt(a b) until they are the same.

    See Also
    --------
    ellipk : K(m) is pi/2 / agm(1, sqrt(1 - m)).
    gauss_constant : 1 / agm(1, sqrt(2)).

    Notes
    -----
    For complex numbers, each step takes the square root that is closer to (a + b)/2.

    Positive real Intervals work too. Then the answer is an Interval that is sure to hold every value.

    Examples
    --------
    >>> agm(1, sqrt(2))
    1.1981402347355922074399224922803238782272126632156
    """
    a, b = Num(a), Num(b)
    if not a or not b:
        return Num(0)
    if a == -b:
        return Num(0)
    if _native and a.is_real() and b.is_real() and a > 0 and b > 0:
        return _native.agm(a, b)
    tiny = Num(10) ** -(Num.precision - 2)
    for _ in range(500):
        if abs(a - b) <= tiny * abs(a):
            return (a + b) / 2
        a, g = (a + b) / 2, sqrt(a * b)
        if abs(a - g) > abs(a + g):
            g = -g
        b = g
    raise ArithmeticError("the AGM iteration didn't converge")
