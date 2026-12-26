"""Operators on functions: multiplication, derivatives, substitution, translation, integration and everything made from them."""

from ..calculus.derivatives import derivative
from ..calculus.integrals import integral
from ..core.dual import _Dual
from ..core.expressions import _CantWrite, Expr
from ..core.functions import exp, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import I, Num
from ..functional_analysis.spaces import _clean, _tidy, _value
from ..measure_theory.integrating import _real

__all__ = ["FunctionOperator", "multiplication_operator", "derivative_operator", "position_operator", "momentum_operator",
           "composition_operator", "translation_operator", "modulation_operator", "dilation_operator", "parity_operator",
           "volterra_operator", "averaging_operator"]


class FunctionOperator:
    """A linear operator that turns a function into another function.

    Parameters
    ----------
    rule : function
        Takes a function and gives a function.
    name : str, optional
        How it's printed.
    adjoint : FunctionOperator or function, optional
        The adjoint in L^2, or a function without arguments that makes it.

    See Also
    --------
    multiplication_operator, derivative_operator, composition_operator, volterra_operator : Ready-made ones.
    IntegralOperator : With a kernel, eigenvalues and equations to solve.
    ShiftInvariantOperator : Power series in the derivative, on polynomials.

    Notes
    -----
    They can be added, multiplied with ``*`` (or ``@``; the right one works first), and raised to powers, and commutator(A, B) works.
    With an UnknownFunction the answer shows what an operator does to any function.

    Examples
    --------
    >>> x, D = position_operator(), derivative_operator()
    >>> f = UnknownFunction("f")
    >>> (x*D)(f)
    lambda x: x*derivative(f)(x)
    >>> commutator(D, x)(f)                       # so D*x - x*D = 1
    lambda x: f(x)
    >>> (D**2 + 1)(lambda x: x**3)
    lambda x: x**3 + 6*x
    """

    def __init__(self, rule, name="A", adjoint=None):
        self._rule, self.name, self._adjoint = rule, name, adjoint

    def __repr__(self):
        return f"<operator {self.name}>"

    def __call__(self, f):
        if not callable(f):
            f = lambda x, c=Num(f): c                                             # noqa: E731
        return _tidy(self._rule(f))

    @property
    def H(self):
        """The adjoint in L^2, if it's known."""
        if self._adjoint is None:
            raise ValueError(f"the adjoint of {self.name} isn't known: give it with FunctionOperator(rule, name, adjoint)")
        if not isinstance(self._adjoint, FunctionOperator):
            self._adjoint = self._adjoint()
            self._adjoint._adjoint = self
        return self._adjoint

    def _other(self, other):
        if isinstance(other, FunctionOperator):
            return other
        try:
            c = Num(other)
        except (TypeError, ValueError):
            return None
        return FunctionOperator(lambda f: lambda x: c * f(x), str(c), lambda: self._other(c.conjugate()))

    def _joined(self, other, rule, name, adjoint):
        known = self._adjoint is not None and other._adjoint is not None
        return FunctionOperator(rule, name, adjoint if known else None)

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented

        def rule(f):
            g, h = self._rule(f), other._rule(f)
            return lambda x: g(x) + h(x)
        return self._joined(other, rule, f"{self.name} + {other.name}", lambda: self.H + other.H)

    __radd__ = __add__

    def __sub__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented

        def rule(f):
            g, h = self._rule(f), other._rule(f)
            return lambda x: g(x) - h(x)
        return self._joined(other, rule, f"{self.name} - {_factor(other.name)}", lambda: self.H - other.H)

    def __rsub__(self, other):
        return -self + other

    def __neg__(self):
        return self._other(-1) * self

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._joined(other, lambda f: self._rule(other._rule(f)), f"{_factor(self.name)}*{_factor(other.name)}",
                            lambda: other.H * self.H)

    __matmul__ = __mul__

    def __rmul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other * self

    def __truediv__(self, number):
        return self._other(1 / Num(number)) * self

    def __pow__(self, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("the power must be a whole number, 0 or more")

        def rule(f):
            for _ in range(n):
                f = self._rule(f)
            return f
        return self._joined(self, rule, f"{_factor(self.name)}**{n}", lambda: self.H ** n)

    def matrix_in(self, basis, space):
        """Its matrix in a basis of functions. Column j has the numbers of T(basis[j]), projected onto the basis.

        Parameters
        ----------
        basis : list of functions
            The basis. It doesn't have to be orthonormal.
        space : InnerProductSpace
            Has the inner product, like LebesgueSpace(2, "[0, 1]").

        Returns
        -------
        Matrix
            The matrix.
        """
        images = [self(b) for b in basis]
        G = Matrix([[space.inner(a, b) for b in basis] for a in basis])
        M = Matrix([[space.inner(a, b) for b in images] for a in basis])
        return Matrix([[_clean(c) for c in r] for r in solve(G, M).entries])

    def eigenvalue_of(self, f, places=("0.31", "0.77", "1.3")):
        """The number c with T f = c*f if f is an eigenfunction, or None. It looks at a few places."""
        g, ratios = self(f), []
        for x in places:
            a, b = _value(f, Num(x)), _value(g, Num(x))
            if not a:
                raise ValueError("f is 0 at one of the places. Give other places")
            ratios.append(b / a)
        size = max(abs(r) for r in ratios)
        if any(abs(r - ratios[0]) > Num("1e-12") * max(size, Num("1e-20")) for r in ratios):
            return None
        return _clean(ratios[0])

    def agrees_with(self, other, places=("0.31", "0.77", "1.3")):
        """Do two operators do the same to a few test functions, x**k*exp(-x**2/2)? Differences of rounding size don't count."""
        other = self._other(other)
        for k in range(4):
            f = _bump(k)
            g, h = self(f), other(f)
            for x in places:
                a, b = _value(g, Num(x)), _value(h, Num(x))
                if abs(a - b) > Num("1e-12") * max(abs(a), abs(b), Num(1)):
                    return False
        return True


def _bump(k):
    return lambda x: x ** k * exp(-x ** 2 / 2)


_level = [0]                  # how many integrals we are inside of


def _integrated(start, f):
    """The function that integrates f from start to x. Inside another integral it's more precise, as that one needs it."""
    known = {}

    def g(x):
        key = x, _level[0]
        if key not in known:
            _level[0] += 1
            try:
                known[key] = integral(start, x, f, precision=7 + 8 * _level[0]) if x != start else Num(0)
            finally:
                _level[0] -= 1
        return known[key]

    def h(x):
        if isinstance(x, Expr):
            raise _CantWrite("it has an integral inside")
        if not isinstance(x, (Num, int, float, str)):     # a step of a derivative
            return _Dual(x.tag, h(x.val), f(x.val) * x.eps)
        return g(Num(x))
    return h


def _factor(name):
    """A name in brackets if it has a sum in it."""
    depth = 0
    for a, b in zip(name, name[1:] + " "):
        depth += (a == "(") - (a == ")")
        if depth == 0 and a == " " and b in "+-":
            return f"({name})"
    return name


def _formula_text(f):
    text = repr(_tidy(f))
    return text.split(": ", 1)[1] if text.startswith("lambda") else "g"


def multiplication_operator(g):
    """The operator that multiplies each function with g.

    Parameters
    ----------
    g : function
        What to multiply with.

    Returns
    -------
    FunctionOperator
        The operator. On L^2 its norm is the essential supremum of ``|g|``, and its spectrum is the essential range of g. By the spectral
        theorem, each normal operator is such a one, seen from the right side.

    See Also
    --------
    diagonal_operator : For sequences.
    essential_supremum : The norm.

    Examples
    --------
    >>> M = multiplication_operator(lambda x: x**2)
    >>> M(sin)
    lambda x: x**2*sin(x)
    >>> commutator(derivative_operator(), M)(sin)
    lambda x: 2*x*sin(x)
    """
    return FunctionOperator(lambda f: lambda x: g(x) * f(x), _factor(_formula_text(g)) if callable(g) else str(g),
                            lambda: multiplication_operator(lambda x: _conjugate_of(g(x))))


def _conjugate_of(v):
    return v.conjugate() if hasattr(v, "conjugate") else v


def derivative_operator(order=1):
    """The operator that takes the derivative.

    Parameters
    ----------
    order : int, optional
        How often.

    Returns
    -------
    FunctionOperator
        The operator. It isn't bounded on L^2. The adjoint it gives, ``(-1)**order`` times itself, is for functions that are 0 at the ends.

    See Also
    --------
    derivative : The function behind it.
    SturmLiouvilleOperator : Second-order operators, with eigenvalues.
    deficiency_indices : Can it be made self-adjoint?

    Examples
    --------
    >>> D = derivative_operator()
    >>> D(lambda x: x**3), D.eigenvalue_of(lambda x: exp(2*x))
    (lambda x: 3*x**2, Num('2'))
    """
    if not isinstance(order, int) or order < 1:
        raise ValueError("the order must be a whole number, 1 or more")
    return FunctionOperator(lambda f: derivative(f, order), "D" if order == 1 else f"D**{order}",
                            lambda: derivative_operator(order) if order % 2 == 0 else -derivative_operator(order))


def position_operator():
    """The operator that multiplies with x.

    Returns
    -------
    FunctionOperator
        The position operator of quantum mechanics.

    See Also
    --------
    momentum_operator : They have the commutator i*hbar.

    Examples
    --------
    >>> x, p = position_operator(), momentum_operator()
    >>> commutator(x, p).agrees_with(I)
    True
    """
    return FunctionOperator(lambda f: lambda x: x * f(x), "x", position_operator)


def momentum_operator(hbar=1):
    """The momentum operator -i*hbar*d/dx.

    Parameters
    ----------
    hbar : number, optional
        The reduced Planck constant. 1 if you leave it out.

    Returns
    -------
    FunctionOperator
        The operator.

    See Also
    --------
    position_operator : Goes with it.
    norm_inequality : "heisenberg" is what follows from their commutator.

    Examples
    --------
    >>> p = momentum_operator()
    >>> p.eigenvalue_of(lambda x: exp(3*I*x))
    Num('3')
    >>> x = position_operator()
    >>> energy = (p**2 + x**2)/2                              # the harmonic oscillator
    >>> energy.eigenvalue_of(lambda x: x*exp(-x**2/2))
    Num('1.5')
    """
    hbar = _real(hbar, "hbar")

    def rule(f):
        g = derivative(f)
        return lambda x: -I * hbar * g(x)
    return FunctionOperator(rule, "p", lambda: momentum_operator(hbar))


def composition_operator(phi):
    """The operator that puts phi inside: f goes to f(phi(x)). It's also called a Koopman operator.

    Parameters
    ----------
    phi : function
        What goes inside.

    Returns
    -------
    FunctionOperator
        The operator.

    See Also
    --------
    transfer_operator : Its adjoint, which moves densities along.
    translation_operator, dilation_operator, parity_operator : Easy ones.

    Examples
    --------
    >>> C = composition_operator(lambda x: x**2)
    >>> C(sin), (C**2)(sin)
    (lambda x: sin(x**2), lambda x: sin(x**4))
    """
    return FunctionOperator(lambda f: lambda x: f(phi(x)), f"C[{_formula_text(phi)}]")


def translation_operator(a):
    """The operator that moves a function to the right by a: f(x) goes to f(x - a).

    Parameters
    ----------
    a : number
        How far.

    Returns
    -------
    FunctionOperator
        The operator, which is unitary on L^2 of the line. It's exp(-a*D).

    See Also
    --------
    modulation_operator : The same after a Fourier transform.

    Examples
    --------
    Weyl's relation: moving and modulating commute up to a number of size 1.

    >>> T, M = translation_operator(2), modulation_operator(3)
    >>> (M*T).agrees_with(exp(6*I)*T*M)
    True
    >>> (T.H*T).agrees_with(1)
    True
    """
    a = _real(a, "a")
    return FunctionOperator(lambda f: lambda x: f(x - a), f"T[{a}]", lambda: translation_operator(-a))


def modulation_operator(w):
    """The operator that multiplies with exp(i*w*x), which moves the Fourier transform by w.

    Parameters
    ----------
    w : number
        The frequency.

    Returns
    -------
    FunctionOperator
        The operator, which is unitary on L^2.

    See Also
    --------
    translation_operator : Moves the function itself.
    RotationAlgebra : What the two of them generate.

    Examples
    --------
    >>> modulation_operator(2)(lambda x: 1)
    lambda x: exp(2*I*x)
    """
    w = _real(w, "w")
    return FunctionOperator(lambda f: lambda x: exp(I * w * x) * f(x), f"M[{w}]", lambda: modulation_operator(-w))


def dilation_operator(a):
    """The operator that squeezes a function by a: f(x) goes to sqrt(a)*f(a*x).

    Parameters
    ----------
    a : number
        How much, above 0.

    Returns
    -------
    FunctionOperator
        The operator, which is unitary on L^2 of the line and of the half line.

    See Also
    --------
    composition_operator : Without the factor.

    Examples
    --------
    >>> dilation_operator(4)(lambda x: x**2)
    lambda x: 32*x**2
    """
    a = _real(a, "a")
    if a <= 0:
        raise ValueError("a must be above 0")
    root = sqrt(a)
    return FunctionOperator(lambda f: lambda x: root * f(a * x), f"S[{a}]", lambda: dilation_operator(1 / a))


def parity_operator():
    """The operator that mirrors a function: f(x) goes to f(-x).

    Returns
    -------
    FunctionOperator
        The operator. Its eigenvalues are 1, for even functions, and -1, for odd ones.

    See Also
    --------
    composition_operator : With anything inside.

    Examples
    --------
    >>> P = parity_operator()
    >>> P.eigenvalue_of(cos), P.eigenvalue_of(sin), P.eigenvalue_of(exp)
    (Num('1'), Num('-1'), None)
    """
    return FunctionOperator(lambda f: lambda x: f(-x), "P", parity_operator)


def volterra_operator(start=0):
    """The operator that integrates from a fixed place to x.

    Parameters
    ----------
    start : number, optional
        Where to start.

    Returns
    -------
    FunctionOperator
        The Volterra operator. On L^2 of [0, 1] it's compact, its norm is 2/pi, and its spectrum is {0}, without any eigenvalue.

    See Also
    --------
    IntegralOperator : With a kernel, and with volterra=True for norms and equations.
    derivative_operator : Undoes it.

    Examples
    --------
    >>> V = volterra_operator()
    >>> round(V(cos)(1) - sin(1), 14)
    Num('0')
    >>> round((V*V)(lambda x: x)(3), 14)                     # x**3/6
    Num('4.5')
    """
    start = _real(start, "start")

    return FunctionOperator(lambda f: _integrated(start, f), "V")


def averaging_operator():
    """The operator that takes the mean from 0 to x: f(x) goes to the integral of f from 0 to x, divided by x.

    Returns
    -------
    FunctionOperator
        The operator of Hardy and Cesaro. Its norm on L^p of (0, inf) is p/(p - 1), by Hardy's inequality.

    See Also
    --------
    norm_inequality : "hardy" compares the two sides.
    maximal_function : The largest mean around a place.

    Examples
    --------
    >>> A = averaging_operator()
    >>> A(lambda x: x**2)(3), A.eigenvalue_of(lambda x: x**2)       # x**s has the eigenvalue 1/(s + 1)
    (Num('3'), Num('0.33333333333333'))
    """
    def rule(f):
        g = _integrated(Num(0), f)
        return lambda x: g(x) / x if x else f(x)
    return FunctionOperator(rule, "A")
