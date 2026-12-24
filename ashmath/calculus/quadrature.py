"""Gaussian quadrature rules."""

from ..core.integers import _digits
from ..core.num import Num
from ..core.functions import cos, exp, ln, sin, sqrt

__all__ = ["gauss_rule", "gauss_quadrature"]


# ---- Gaussian quadrature ----
def _tridiagonal_eigenvalues(diag, off):
    """Eigenvalues of a symmetric tridiagonal matrix, in floats (starting
    points for Newton's method), by the implicit QL method."""
    n = len(diag)
    d = [float(Num._float(x._re)) if isinstance(x, Num) else float(x) for x in diag]
    e = [float(Num._float(x._re)) if isinstance(x, Num) else float(x) for x in off] + [0.0]
    for l in range(n):
        it = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 1e-17 * dd:
                    break
                m += 1
            if m == l:
                break
            it += 1
            if it > 60:
                break
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = (g * g + 1.0) ** 0.5
            g = d[m] - d[l] + e[l] / (g + (r if g >= 0 else -r))
            s = c = 1.0
            p = 0.0
            i = m - 1
            while i >= l:
                f = s * e[i]
                b = c * e[i]
                r = (f * f + g * g) ** 0.5
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                i -= 1
            else:
                d[l] -= p
                e[l] = g
                e[m] = 0.0
    return sorted(d)


def _gauss_recurrence(kind, n, a, b):
    """Monic recurrence p_(k+1) = (x - alpha_k) p_k - beta_k p_(k-1) and
    mu0 = integral of the weight. Returns (alpha list, beta list, mu0)."""
    from ..special.gamma_family import gamma, _rgamma
    alpha, beta = [], [Num(0)]
    if kind == "legendre":
        alpha = [Num(0)] * n
        beta += [Num(k * k) / (4 * k * k - 1) for k in range(1, n)]
        mu0 = Num(2)
    elif kind == "hermite":
        alpha = [Num(0)] * n
        beta += [Num(k) / 2 for k in range(1, n)]
        mu0 = sqrt(Num.pi())
    elif kind == "laguerre":
        alpha = [2 * k + a + 1 for k in range(n)]
        beta += [k * (k + a) for k in range(1, n)]
        mu0 = gamma(a + 1)
    elif kind == "jacobi":
        ab = a + b
        for k in range(n):
            s = 2 * k + ab
            if k == 0:
                alpha.append((b - a) / (ab + 2))
            else:
                alpha.append((b * b - a * a) / (s * (s + 2)))
        for k in range(1, n):
            s = 2 * k + ab
            if k == 1:
                beta.append(4 * (1 + a) * (1 + b) / ((2 + ab) ** 2 * (3 + ab)))
            else:
                beta.append(4 * k * (k + a) * (k + b) * (k + ab) / (s * s * (s + 1) * (s - 1)))
        mu0 = exp((ab + 1) * ln(Num(2))) * gamma(a + 1) * gamma(b + 1) * _rgamma(ab + 2)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return alpha, beta, mu0


_gauss_rule_cache = {}


def gauss_rule(kind, n, a=0, b=0):
    """The points and weights of a Gaussian quadrature rule.

    Parameters
    ----------
    kind : str
        Which weight function to use, see below.
    n : int
        The number of points.
    a, b : number, optional
        The numbers in the weight function, for the kinds that have them.

    Returns
    -------
    (list, list)
        The points x_i and the weights w_i.

    Raises
    ------
    ValueError
        If kind isn't one of these, n is below 1, or the weight is too large near an end for an integral.

    See Also
    --------
    gauss_quadrature : Uses a rule on a function.
    integral : Finds the number of points by itself.

    Notes
    -----
    The sum of ``w_i*f(x_i)`` is the integral of ``weight(x)*f(x)``, exactly when f is a polynomial of degree
    up to 2n - 1. Every digit is checked.

    ============  =======================  ============
    kind          weight(x)                interval
    ============  =======================  ============
    "legendre"    1                        -1 to 1
    "chebyshev1"  1/sqrt(1 - x^2)          -1 to 1
    "chebyshev2"  sqrt(1 - x^2)            -1 to 1
    "hermite"     e^(-x^2)                 -inf to inf
    "laguerre"    x^a e^(-x)               0 to inf
    "jacobi"      (1 - x)^a (1 + x)^b      -1 to 1
    "gegenbauer"  (1 - x^2)^(a - 1/2)      -1 to 1
    ============  =======================  ============

    Examples
    --------
    >>> points, weights = gauss_rule("legendre", 2)
    >>> points
    [Num('-0.57735026918962576450914878050195745564760175127015'), Num('0.57735026918962576450914878050195745564760175127015')]
    >>> weights
    [Num('1'), Num('1')]
    """
    n = int(n)
    if n < 1:
        raise ValueError("n should be 1 or more")
    a, b = Num(a), Num(b)
    key = (kind, n, repr(a), repr(b), Num.precision)
    if key in _gauss_rule_cache:
        nodes, weights = _gauss_rule_cache[key]
        return list(nodes), list(weights)
    old = Num.precision
    Num.precision = old + 10 + _digits(n)
    try:
        if kind == "chebyshev1":
            nodes = [cos((2 * i - 1) * Num.pi() / (2 * n)) for i in range(n, 0, -1)]
            weights = [Num.pi() / n] * n
        elif kind == "chebyshev2":
            nodes, weights = [], []
            for i in range(n, 0, -1):
                t = i * Num.pi() / (n + 1)
                nodes.append(cos(t))
                weights.append(Num.pi() / (n + 1) * sin(t) ** 2)
        else:
            kk, aa, bb = kind, a, b
            if kind == "gegenbauer":
                kk, aa, bb = "jacobi", a - Num(1) / 2, a - Num(1) / 2
            if kk == "laguerre" and aa <= -1 or kk == "jacobi" and (aa <= -1 or bb <= -1):
                raise ValueError("the weight must be integrable: need a > -1 (and b > -1)")
            alpha, beta, mu0 = _gauss_recurrence(kk, n, aa, bb)
            root_beta = [sqrt(x) for x in beta]
            guesses = _tridiagonal_eigenvalues(alpha, root_beta[1:])
            tol = Num(10) ** -(Num.precision - 3)

            def value_and_slope(x):
                """p_n(x), p_n'(x) (monic) and sum of orthonormal q_k(x)^2."""
                p_prev, p = Num(0), Num(1)
                sb = root_beta
                d_prev, d = Num(0), Num(0)
                q_prev, q = Num(0), Num(1)            # orthonormal up to 1/sqrt(mu0)
                total = Num(1)
                for k in range(n):
                    p_new = (x - alpha[k]) * p - beta[k] * p_prev
                    d_new = p + (x - alpha[k]) * d - beta[k] * d_prev
                    p_prev, p, d_prev, d = p, p_new, d, d_new
                    if k < n - 1:
                        q_new = ((x - alpha[k]) * q - (sb[k] * q_prev if k else 0)) / sb[k + 1]
                        q_prev, q = q, q_new
                        total += q * q
                return p, d, total
            nodes, weights = [], []
            for g in guesses:
                x = Num(repr(g)) if g else Num(0)
                for _ in range(100):
                    p, d, _t = value_and_slope(x)
                    if not d:
                        break
                    step = p / d
                    x -= step
                    if abs(step) <= tol * (abs(x) + tol):
                        break
                p, d, total = value_and_slope(x)
                nodes.append(x)
                weights.append(mu0 / total)
            for i in range(1, n):
                if abs(nodes[i] - nodes[i - 1]) <= tol * (abs(nodes[i]) + 1):
                    raise ArithmeticError("two nodes came out the same; try a smaller n")
        nodes = [x + 0 for x in nodes]
        weights = [w + 0 for w in weights]
    finally:
        Num.precision = old
    nodes = [x + 0 for x in nodes]
    weights = [w + 0 for w in weights]
    if kind in ("legendre", "chebyshev1", "chebyshev2", "hermite", "gegenbauer") or \
            (kind == "jacobi" and a == b):
        # symmetric rules: make x_i = -x_(n-1-i) exactly, and the middle node 0
        for i in range(n // 2):
            x = (nodes[n - 1 - i] - nodes[i]) / 2
            w = (weights[i] + weights[n - 1 - i]) / 2
            nodes[i], nodes[n - 1 - i] = -x, x
            weights[i], weights[n - 1 - i] = w, w
        if n % 2:
            nodes[n // 2] = Num(0)
    _gauss_rule_cache[key] = (nodes, weights)
    return list(nodes), list(weights)


def gauss_quadrature(f, n, kind="legendre", a=0, b=0, lower=None, upper=None):
    """An integral as a sum over the points of a Gaussian rule.

    Parameters
    ----------
    f : function
        The function to integrate, without the weight.
    n : int
        The number of points.
    kind : str, optional
        Which weight function to use. gauss_rule lists them.
    a, b : number, optional
        The numbers in the weight function, for the kinds that have them.
    lower, upper : number, optional
        Moves the interval from -1 to 1, and the weight with it. Not for "hermite" and "laguerre".

    Returns
    -------
    Num
        The sum of ``w_i*f(x_i)``, which is close to the integral of ``weight(x)*f(x)``.

    Raises
    ------
    ValueError
        If the rule doesn't exist, or its interval can't be moved.

    See Also
    --------
    gauss_rule : The points and weights.
    integral : Checks its digits, and finds the number of points by itself.

    Notes
    -----
    It is exact when f is a polynomial of degree up to 2n - 1. Otherwise more points come closer, but
    nothing checks how close.

    Examples
    --------
    The integral of ``x**4*exp(-x**2)`` over all numbers is ``3*sqrt(pi)/4``:

    >>> gauss_quadrature(lambda x: x**4, 5, "hermite")
    Num('1.3293403881791370204736256125058588870981620920918')
    >>> 3*sqrt(pi())/4
    Num('1.3293403881791370204736256125058588870981620920918')

    From 0 to 1, with 10 points:

    >>> gauss_quadrature(exp, 10, lower=0, upper=1)
    Num('1.7182818284590452353602874713517144349289533655185')
    >>> e() - 1
    Num('1.7182818284590452353602874713526624977572470937')
    """
    nodes, weights = gauss_rule(kind, n, a, b)
    old = Num.precision
    Num.precision = old + 5
    try:
        scale, shift = Num(1), Num(0)
        if lower is not None or upper is not None:
            if kind in ("hermite", "laguerre"):
                raise ValueError(f"{kind} rules are on a fixed interval")
            lo = Num(-1 if lower is None else lower)
            hi = Num(1 if upper is None else upper)
            scale, shift = (hi - lo) / 2, (hi + lo) / 2
        total = Num(0)
        for x, w in zip(nodes, weights):
            total += w * f(scale * x + shift)
        total *= scale
    finally:
        Num.precision = old
    return total + 0
