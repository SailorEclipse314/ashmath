"""Hypergeometric pFq, Meijer G and Fox H functions."""

from ..core.integers import _digits
from ..core.arithmetic import _to_int
from ..core.num import Num
from ..core.functions import exp, ln
from ..core.precision import _is_pole, _special_guard
from ..core.vector import Vector
from .gamma_family import gamma, _rgamma

try:
    from .. import _native
    _native.hypergeometric
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["hyper", "hyp0f1", "hyp1f1", "hyp2f1", "meijerg", "foxh"]


def _hyper_series(a, b, z, limit=10 ** 6):
    """The power series of pFq; returns (sum, size of the biggest term)."""
    if _native:
        return _native.hypergeometric(a, b, z, limit)
    total, term, biggest = Num(0), Num(1), Num(1)
    tiny = Num(10) ** -(Num.precision + 2)
    k = 0
    while True:
        total += term
        if not term:
            return total, biggest
        ratio = z / (k + 1)
        for x in a:
            ratio *= x + k
        for x in b:
            ratio /= x + k
        term *= ratio
        k += 1
        size = abs(term)
        if size > biggest:
            biggest = size
        if size <= tiny * abs(total) and abs(ratio) < Num("0.9"):
            return total, biggest
        if k > limit:
            raise ArithmeticError("the hypergeometric series converges too slowly here")


def _series_with_guard(a, b, z):
    """The series, with extra digits when its terms cancel each other."""
    old = Num.precision
    added = 0
    try:
        for _ in range(6):
            total, biggest = _hyper_series(a, b, z)
            if not total:
                return total
            lost = _digits(_to_int((biggest / abs(total))._re) + 1)
            if lost <= added + 3:
                return total
            added = lost + 10
            Num.precision = old + added
            a = [x + 0 for x in a]
            b = [x + 0 for x in b]
        return total
    finally:
        Num.precision = old


def _integer_gap(x, y):
    d = x - y
    return d.is_real() and abs(d - round(d)) <= Num(10) ** -(Num.precision - 10)


def _with_perturbation(params, degenerate, compute):
    """compute(params) directly, or (when the formula breaks down because
    parameters differ by whole numbers) with params nudged by a tiny
    amount, at double precision, checked with two different nudges."""
    if not degenerate(params):
        return compute(params)
    old = Num.precision
    target = old
    # the more parameters bunch up, the more digits cancel
    group = params[0]
    cluster = max(sum(1 for y in group if _integer_gap(x, y)) for x in group) if group else 2
    try:
        Num.precision = cluster * (old + 20) + 20
        results = []
        for scale in (1, 2):
            eps = Num(10) ** -(old + 20) * scale
            nudged = [[x + eps * (i + 1) * Num("1.37") ** j for i, x in enumerate(group)]
                      for j, group in enumerate(params)]
            results.append(compute(nudged))
        a_, b_ = results
        if abs(a_ - b_) > (abs(b_) + Num(10) ** -(target + 10)) * Num(10) ** -(target + 2):
            raise ArithmeticError("couldn't settle the value in this degenerate case")
        return b_
    finally:
        Num.precision = old


def _hyper_at_one(a, b):
    """pFq at z = 1 (with p = q + 1)."""
    s = sum(b, Num(0)) - sum(a, Num(0))
    if s.real <= 0:
        raise ValueError("the series diverges at z = 1 (need Re(sum b - sum a) > 0)")
    if len(a) == 2:                            # Gauss
        A, B = a
        C = b[0]
        return gamma(C) * gamma(C - A - B) / (gamma(C - A) * gamma(C - B))
    # Richardson extrapolation of partial sums S_N, whose error is
    # N**-s (e0 + e1/N + e2/N**2 + ...)
    total, term, k = Num(0), Num(1), 0
    N = 16
    rows = []
    while True:
        if _native:
            total, term = _native.add_hypergeometric(a, b, Num(1), k, N, total, term)
            k = N
        while k < N:
            total += term
            ratio = Num(1) / (k + 1)
            for x in a:
                ratio *= x + k
            for x in b:
                ratio /= x + k
            term *= ratio
            k += 1
        row = [total]
        for j, previous in enumerate(rows[-1] if rows else []):
            factor = Num(2) ** (s + j)
            row.append((factor * row[j] - previous) / (factor - 1))
        rows.append(row)
        if len(rows) >= 3:
            gap = abs(rows[-1][-1] - rows[-2][-1])
            if gap <= abs(rows[-1][-1]) * Num(10) ** -(Num.precision - 15):
                return rows[-1][-1]
        if N > 2 ** 18:
            raise ArithmeticError("the series at z = 1 converges too slowly")
        N *= 2


def _hyper_near_one(a, b, c, z):
    """2F1(a, b; c; z) for |1 - z| < 1, as two series in 1 - z."""
    def compute(params):
        (c, ab), (a,) = params
        b, w = ab - a, 1 - z
        gap = c - ab
        first = gamma(gap) * _rgamma(c - a) * _rgamma(c - b)
        second = gamma(-gap) * _rgamma(a) * _rgamma(b) * exp(gap * ln(w))
        return gamma(c) * (first * _series_with_guard([a, b], [1 - gap], w) +
                           second * _series_with_guard([c - a, c - b], [1 + gap], w))
    return _with_perturbation([[c, a + b], [a]], lambda params: _integer_gap(c, a + b), compute)


def _hyper_by_ode(a, b, z):
    """pFq (p = q + 1) by solving its differential equation along the line
    from 0.5 * z / |z| to z."""
    from ..differential_equations.ode import solve_ode
    p = len(a)
    z0 = z / abs(z) / 2
    if z.is_real():
        z0 = z0.real
    step = z - z0
    # theta-polynomials P(theta) = theta * prod(theta + b - 1), Q = prod(theta + a)
    def poly_from_roots(roots):
        c = [Num(1)]
        for r in roots:
            c = [((c[i - 1] if i else 0) + (r * c[i] if i < len(c) else 0)) for i in range(len(c) + 1)]
        return c                                # lowest power first
    P = poly_from_roots([Num(0)] + [x - 1 for x in b])
    Q = poly_from_roots(list(a))
    # Stirling numbers of the second kind: theta**k = sum S2(k, j) z**j D**j
    S2 = [[1]]
    for k_ in range(1, p + 1):
        row = [0] * (k_ + 1)
        for j in range(1, k_ + 1):
            row[j] = (S2[k_ - 1][j - 1] if j - 1 < len(S2[k_ - 1]) else 0) + \
                     j * (S2[k_ - 1][j] if j < len(S2[k_ - 1]) else 0)
        S2.append(row)

    def coefficients(w):
        C = []
        for j in range(p + 1):
            total = 0
            for k_ in range(j, p + 1):
                if S2[k_][j]:
                    total = total + (P[k_] - w * Q[k_]) * S2[k_][j]
            C.append(total * w ** j)
        return C

    def f(t, *Y):
        w = z0 + t * step
        C = coefficients(w)
        top = 0
        for j in range(p):
            top = top + C[j] * Y[j]
        last = -top / C[p]
        return Vector([step * Y[j + 1] for j in range(p - 1)] + [step * last])
    f._names = ["t"] + [f"y{j}" for j in range(p)]     # how many values f takes

    # starting values: F^(j)(z0) = prod (a)_j / prod (b)_j * F(a + j; b + j; z0)
    start = []
    factor = Num(1)
    for j in range(p):
        start.append(factor * _series_with_guard([x + j for x in a], [x + j for x in b], z0))
        for x in a:
            factor *= x + j
        for x in b:
            factor /= x + j
    digits = Num.precision - 5
    old = Num.precision
    try:
        sol = solve_ode(f, 0, start, precision=digits)
        value = sol(1)
    finally:
        Num.precision = old
    return value[0] if isinstance(value, Vector) else value


def _hyper_inverse(a, b, z):
    """pFq (p = q + 1) for |z| > 1, as a sum of series in 1/z."""
    def compute(params):
        a_, b_ = params
        total = Num(0)
        for h, ah in enumerate(a_):
            others = [x for j, x in enumerate(a_) if j != h]
            front = Num(1)
            for x in others:
                front *= gamma(x - ah) / gamma(x)
            for x in b_:
                front *= gamma(x) * _rgamma(x - ah)
            if not front:
                continue
            inner = hyper([ah] + [1 + ah - x for x in b_], [1 + ah - x for x in others], 1 / z)
            total += front * exp(-ah * ln(-z)) * inner
        return total

    def degenerate(params):
        a_ = params[0]
        return any(_integer_gap(a_[i], a_[j]) for i in range(len(a_)) for j in range(i))
    return _with_perturbation([list(a), list(b)], degenerate, compute)


@_special_guard
def hyper(a, b, z):
    """The generalized hypergeometric function pFq(a; b; z).

    Parameters
    ----------
    a : list of number
        The upper parameters a1, ..., ap. They can be complex.
    b : list of number
        The lower parameters b1, ..., bq. They can be complex.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The sum of ``(a1)_k ... (ap)_k / ((b1)_k ... (bq)_k) * z**k / k!`` for k = 0, 1, 2, ...
        Here (a)_k is a (a + 1) ... (a + k - 1).

    Raises
    ------
    ValueError
        If the series diverges, or one of b is 0 or a negative whole number.
    ArithmeticError
        If the series converges too slowly.

    See Also
    --------
    hyp0f1, hyp1f1, hyp2f1 : Shorter ways to write the common ones.
    meijerg : Even more general.

    Notes
    -----
    If p = q + 1, the series only converges for ``|z| < 1``, and outside it the function is
    continued. The cut runs along real z above 1. If p > q + 1, one of a must be 0 or a negative
    whole number, so that the sum stops.

    Examples
    --------
    This one is 2 ln(2):

    >>> hyper([1, 1], [2], 0.5)
    Num('1.3862943611198906188344642429163531361510002687205')

    Past ``|z| = 1``:

    >>> hyper([1, 2, 3], [4, 5], -2)
    Num('0.65364974953713106581597643573070130537983081380259')
    """
    a = [Num(x) for x in a]
    b = [Num(x) for x in b]
    z = Num(z)
    for x in b:
        if _is_pole(x) and not any(_is_pole(y) and y > x for y in a):
            raise ValueError(f"a lower parameter {x} is 0 or a negative whole number")
    p, q = len(a), len(b)
    terminating = any(_is_pole(x) for x in a)
    if not z:
        return Num(1)
    if terminating or p <= q:
        return _series_with_guard(a, b, z)
    if p > q + 1:
        raise ValueError(f"{p}F{q} diverges for every z != 0 unless it terminates "
                         f"(an upper parameter 0, -1, -2, ...)")
    if p == 1:
        return exp(-a[0] * ln(1 - z))           # 1F0(a;;z) = (1 - z)**-a
    size = abs(z)
    if size < Num("0.9"):
        return _series_with_guard(a, b, z)
    if z == 1:
        return _hyper_at_one(a, b)
    if size > Num("1.05") or (z.is_real() and z > 1):
        return _hyper_inverse(a, b, z)
    if p == 2 and abs(1 - z) < Num("0.8"):
        return _hyper_near_one(a[0], a[1], b[0], z)
    return _hyper_by_ode(a, b, z)


def hyp0f1(b, z):
    """The hypergeometric function 0F1(; b; z).

    Parameters
    ----------
    b : number
        The lower parameter.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The sum of ``z**k / ((b)_k k!)``.

    Raises
    ------
    ValueError
        If b is 0 or a negative whole number.

    See Also
    --------
    hyper : With any number of parameters.
    besselj : A Bessel function is this with a factor in front.

    Examples
    --------
    This is J_0(2):

    >>> hyp0f1(1, -1)
    Num('0.22389077914123566805182745464994862582515448221861')
    """
    return hyper([], [b], z)


def hyp1f1(a, b, z):
    """Kummer's hypergeometric function 1F1(a; b; z), also written M(a, b, z).

    Parameters
    ----------
    a, b : number
        The upper and the lower parameter.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The sum of ``(a)_k / (b)_k * z**k / k!``.

    Raises
    ------
    ValueError
        If b is 0 or a negative whole number.

    See Also
    --------
    hyper : With any number of parameters.
    laguerre : A special case.

    Examples
    --------
    This is e - 1:

    >>> hyp1f1(1, 2, 1)
    Num('1.7182818284590452353602874713526624977572470937')
    """
    return hyper([a], [b], z)


def hyp2f1(a, b, c, z):
    """Gauss's hypergeometric function 2F1(a, b; c; z).

    Parameters
    ----------
    a, b : number
        The upper parameters.
    c : number
        The lower parameter.
    z : number
        A real or complex number.

    Returns
    -------
    Num
        The sum of ``(a)_k (b)_k / (c)_k * z**k / k!``, continued outside ``|z| < 1``.

    Raises
    ------
    ValueError
        If it diverges at z = 1, or c is 0 or a negative whole number.

    See Also
    --------
    hyper : With any number of parameters.
    legendre, jacobi, ellipk : Special cases.

    Examples
    --------
    >>> hyp2f1(1, 1, 2, 0.5)
    Num('1.3862943611198906188344642429163531361510002687205')
    >>> 2 * ln(2)
    Num('1.3862943611198906188344642429163531361510002687205')
    """
    return hyper([a, b], [c], z)


@_special_guard
def meijerg(a, b, z):
    """The Meijer G function.

    Parameters
    ----------
    a : list
        Two lists of numbers: ``[[a1, ..., an], [a(n+1), ..., ap]]``.
    b : list
        Two lists of numbers: ``[[b1, ..., bm], [b(m+1), ..., bq]]``.
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        The value on the principal branch.

    Raises
    ------
    ValueError
        If z is 0, or the parameters don't give a function.
    ArithmeticError
        If it can't reach the right number of digits.

    See Also
    --------
    hyper : Easier to use.
    foxh : Even more general.

    Notes
    -----
    Nearly every function you meet is a special case. The parameters are written like in mpmath. It
    is worked out as a sum of hypergeometric functions (Slater's theorem).

    Examples
    --------
    This is ``e**(-2)``:

    >>> meijerg([[], []], [[0], []], 2)
    Num('0.13533528323661269189399949497248440340763154590958')

    This is ln(1 + 2):

    >>> meijerg([[1, 1], []], [[1], [0]], 2)
    Num('1.0986122886681096913952452369225257046474905578227')
    """
    (an, ap), (bm, bq) = a, b
    an, ap = [Num(x) for x in an], [Num(x) for x in ap]
    bm, bq = [Num(x) for x in bm], [Num(x) for x in bq]
    n, m = len(an), len(bm)
    A, B = an + ap, bm + bq
    p, q = len(A), len(B)
    z = Num(z)
    for x in an:
        for y in bm:
            d = x - y
            if d.is_real() and d.is_integer() and d >= 1:
                raise ValueError("an a (from the first n) minus a b (from the first m) is a "
                                 "positive whole number, so the function isn't defined")
    if not z:
        raise ValueError("G at z = 0 isn't handled (it may be 0 or infinite)")
    use_right = p < q or (p == q and m >= 1)
    if p > q and not n:
        raise ValueError("this G function needs n >= 1 when p > q")

    if use_right:
        def compute(params):
            bm_, bq_, an_, ap_ = params
            A_, B_ = an_ + ap_, bm_ + bq_
            total = Num(0)
            for h, bh in enumerate(bm_):
                front = Num(1)
                for j, x in enumerate(bm_):
                    if j != h:
                        front *= gamma(x - bh)
                for x in an_:
                    front *= gamma(1 + bh - x)
                for x in bq_:
                    front *= _rgamma(1 + bh - x)
                for x in ap_:
                    front *= _rgamma(x - bh)
                if not front:
                    continue
                inner = hyper([1 + bh - x for x in A_],
                              [1 + bh - x for j, x in enumerate(B_) if j != h],
                              (-1) ** (p - m - n) * z)
                total += front * exp(bh * ln(z)) * inner
            return total

        def degenerate(params):
            bm_ = params[0]
            return any(_integer_gap(bm_[i], bm_[j]) for i in range(len(bm_)) for j in range(i))
        return _with_perturbation([bm, bq, an, ap], degenerate, compute)

    def compute_left(params):
        an_, ap_, bm_, bq_ = params
        A_, B_ = an_ + ap_, bm_ + bq_
        total = Num(0)
        for h, ah in enumerate(an_):
            front = Num(1)
            for j, x in enumerate(an_):
                if j != h:
                    front *= gamma(ah - x)
            for x in bm_:
                front *= gamma(1 - ah + x)
            for x in ap_:
                front *= _rgamma(1 - ah + x)
            for x in bq_:
                front *= _rgamma(ah - x)
            if not front:
                continue
            inner = hyper([1 - ah + x for x in B_],
                          [1 - ah + x for j, x in enumerate(A_) if j != h],
                          (-1) ** (q - m - n) / z)
            total += front * exp((ah - 1) * ln(z)) * inner
        return total

    def degenerate_left(params):
        an_ = params[0]
        return any(_integer_gap(an_[i], an_[j]) for i in range(len(an_)) for j in range(i))
    return _with_perturbation([an, ap, bm, bq], degenerate_left, compute_left)


@_special_guard
def foxh(a, b, z):
    """The Fox H function.

    Parameters
    ----------
    a : list
        Two lists of pairs: ``[[(a1, A1), ...], [...]]``. The second number of a pair is its
        scale.
    b : list
        Two lists of pairs: ``[[(b1, B1), ...], [...]]``.
    z : number
        A real or complex number, not 0.

    Returns
    -------
    Num
        The value on the principal branch.

    Raises
    ------
    ValueError
        If z is 0, a scale isn't positive, or the series doesn't converge.
    ArithmeticError
        If it can't reach the right number of digits.

    See Also
    --------
    meijerg : The same with every scale 1.

    Notes
    -----
    It is an integral over s in the complex plane, of ``z**s`` times::

        prod Gamma(bj - Bj s) prod Gamma(1 - aj + Aj s)
        divided by
        prod Gamma(1 - bj + Bj s) prod Gamma(aj - Aj s)

    with the first list of a and b in the first line and the second one in the last line. It is
    worked out as a series of residues.

    Examples
    --------
    This is ``e**(-2)``:

    >>> foxh([[], []], [[(0, 1)], []], 2)
    Num('0.13533528323661269189399949497248440340763154590958')

    This is the Mittag-Leffler function E_a(-z), and for a = 2 and z = 1 that is cos(1):

    >>> foxh([[(0, 1)], []], [[(0, 1)], [(0, 2)]], 1)
    Num('0.54030230586813971740093660744297660373231042061792')
    >>> cos(1)
    Num('0.54030230586813971740093660744297660373231042061792')
    """
    (an, ap), (bm, bq) = a, b
    conv = lambda group: [(Num(x), Num(X)) for x, X in group]
    an, ap, bm, bq = conv(an), conv(ap), conv(bm), conv(bq)
    for _, X in an + ap + bm + bq:
        if not (X.is_real() and X > 0):
            raise ValueError("the scales A and B must be positive real numbers")
    z = Num(z)
    if not z:
        raise ValueError("H at z = 0 isn't handled (it may be 0 or infinite)")
    mu = sum((X for _, X in bm + bq), Num(0)) - sum((X for _, X in an + ap), Num(0))
    beta_ = Num(1)
    for x, X in an + ap:
        beta_ *= X ** -X
    for x, X in bm + bq:
        beta_ *= X ** X
    if mu > 0 or (mu == 0 and abs(z) < beta_):
        side = "right"
        if not bm:
            return Num(0)
    elif an:
        side = "left"
    else:
        raise ValueError("this H function's series doesn't converge here")
    lnz = ln(z)

    def integrand_rest(s, an_, ap_, bm_, bq_, skip_b=None, skip_a=None):
        value = Num(1)
        for j, (x, X) in enumerate(bm_):
            if j != skip_b:
                value *= gamma(x - X * s)
        for j, (x, X) in enumerate(an_):
            if j != skip_a:
                value *= gamma(1 - x + X * s)
        for x, X in bq_:
            value *= _rgamma(1 - x + X * s)
        for x, X in ap_:
            value *= _rgamma(x - X * s)
        return value

    def compute(params):
        an_, ap_, bm_, bq_ = [[(x, X) for x, X in group] for group in params]
        total, biggest = Num(0), Num(0)
        tiny = Num(10) ** -(Num.precision + 2)
        groups = bm_ if side == "right" else an_
        for h, (x, X) in enumerate(groups):
            quiet, k, fact = 0, 0, Num(1)
            while True:
                if side == "right":
                    s = (x + k) / X
                    rest = integrand_rest(s, an_, ap_, bm_, bq_, skip_b=h)
                else:
                    s = (x - 1 - k) / X
                    rest = integrand_rest(s, an_, ap_, bm_, bq_, skip_a=h)
                term = (-1) ** k / (fact * X) * rest * exp(s * lnz)
                total += term
                size = abs(term)
                biggest = max(biggest, size)
                if size <= tiny * max(abs(total), Num(10) ** -(Num.precision + 5)) and k > 3:
                    quiet += 1
                    if quiet >= 4:
                        break
                else:
                    quiet = 0
                k += 1
                fact *= k
                if k > 20000:
                    raise ArithmeticError("the residue series converges too slowly here")
        return total, biggest

    def degenerate(params):
        an_, ap_, bm_, bq_ = params
        groups = bm_ if side == "right" else an_
        # poles of different gamma factors landing on the same point
        for i, (x, X) in enumerate(groups):
            for j, (y, Y) in enumerate(groups):
                if j <= i:
                    continue
                for k in range(0, 60):
                    s = (x + k) / X if side == "right" else (x - 1 - k) / X
                    w = (y - Y * s) if side == "right" else (1 - y + Y * s)
                    if w.is_real() and w.is_integer() and w <= 0:
                        return True
        return False

    def run(params):
        old = Num.precision
        try:
            for _ in range(5):
                value, biggest = compute(params)
                lost = _digits(_to_int((biggest / max(abs(value), Num(10) ** -Num.precision))._re) + 1)
                if lost <= 3:
                    return value
                Num.precision += lost + 10
            return value
        finally:
            Num.precision = old

    def nudged(params):
        return run(params)

    params = [an, ap, bm, bq]
    if not degenerate(params):
        return run(params)
    old = Num.precision
    try:
        Num.precision = 2 * old + 40
        results = []
        for scale in (1, 2):
            eps = Num(10) ** -(old + 20) * scale
            moved = [[(x + eps * (i + 1) * Num("1.37") ** j, X) for i, (x, X) in enumerate(group)]
                     for j, group in enumerate(params)]
            results.append(run(moved))
        if abs(results[0] - results[1]) > (abs(results[1]) + Num(10) ** -(old + 10)) * Num(10) ** -(old + 2):
            raise ArithmeticError("couldn't settle the value in this degenerate case")
        return results[1]
    finally:
        Num.precision = old
