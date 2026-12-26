"""Hilbert spaces with a reproducing kernel: those of Hardy, Bergman and Fock, and any others from their kernel."""

from ..core.functions import exp, pi, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import I, Num
from ..core.vector import Vector
from ..calculus.series import inf
from ..measure_theory.integrating import _is_unbounded, _real, _rounded
from ..special.gamma_family import gamma
from .sequence_spaces import SequenceSpace
from .spaces import _exponent, InnerProductSpace

__all__ = ["HardySpace", "BergmanSpace", "FockSpace", "ReproducingKernelSpace", "KernelFunction"]


class _PowerSpace(InnerProductSpace):
    """Functions a_0 + a_1 z + a_2 z**2 + ... with the sum of |a_n|**2 * weight(n) as the square of the norm."""

    _is_separable = True

    def _square(self, n):
        """The square of the norm of z**n."""
        raise NotImplementedError

    def _sequences(self):
        return SequenceSpace(2, self._square, start=0)

    def taylor_coefficients(self, f, count=64):
        """The first Taylor coefficients of f at 0. f can be a function of z, or already a list or function of n."""
        if isinstance(f, (list, tuple)):
            return [Num(c) for c in f][:count]
        from ..transforms.fft import fft
        n, r, old = 4 * count, Num(1) / 2, Num.precision
        Num.precision = old + 20 + count                  # high coefficients come out of small differences
        try:
            values = [Num(f(r * z)) for z in _circle(n)]
            found = [c / n / r ** k for k, c in enumerate(fft(values)[:count])]
            size = max(abs(v) for v in values)
        finally:
            Num.precision = old
        # What a function with a smaller radius adds to them is much larger than rounding errors.
        return [_rounded(c, old, size) if abs(c) > size * Num(10) ** -(old + 5) else Num(0) for c in found]

    def _coefficients(self, f):
        """A list, or what is already a sequence. Functions of z are cut off where their terms are tiny."""
        if isinstance(f, _Coefficients):
            return f.f
        if isinstance(f, (list, tuple)):
            return [Num(c) for c in f]
        c = self.taylor_coefficients(f)
        sizes = [abs(v) * sqrt(self._square(k)) for k, v in enumerate(c)]
        if max(sizes[-8:]) > Num("1e-15") * max(sizes):
            raise ValueError("the Taylor coefficients of this function get small too slowly. Give them as "
                             "from_coefficients(lambda n: ...)")
        return c

    def from_coefficients(self, f):
        """An element from its Taylor coefficients, a function of n = 0, 1, 2 and so on. For lists this isn't needed."""
        return _Coefficients(f)

    def inner(self, f, g):
        """The inner product. f and g are functions of z, or lists of Taylor coefficients."""
        value = self._sequences().inner(self._coefficients(f), self._coefficients(g))
        return _rounded(value, Num.precision - 10)

    def norm(self, f):
        """The size of f. It's inf if f isn't in the space."""
        return self._sequences().norm(self._coefficients(f))

    def kernel_function(self, w):
        """The f with inner(f, g) = g(w) for all g in the space."""
        w = Num(w)
        return lambda z: self.kernel(z, w)

    def basis(self, n):
        """The n-th function of an orthonormal basis, a multiple of z**n."""
        c = 1 / sqrt(self._square(n))
        return lambda z: c * z ** n

    def evaluation_norm(self, w):
        """The largest ``|f(w)|`` for f with norm 1."""
        return sqrt(self.kernel(Num(w), Num(w)).real)


class _Coefficients:
    def __init__(self, f):
        self.f = f

    def __call__(self, z):
        from ..calculus.series import nsum
        return nsum(lambda n: self.f(n) * Num(z) ** n, 0, inf)


def _circle(n):
    """n points on the unit circle."""
    return [exp(2 * pi() * I * k / n) for k in range(n)]


class HardySpace(_PowerSpace):
    """Hardy's space H^p: functions on the unit disk whose size on circles stays bounded.

    Parameters
    ----------
    p : number or inf, optional
        2 gives a Hilbert space.

    See Also
    --------
    BergmanSpace : With areas instead of circles.
    toeplitz_operator : Operators on H^2.
    norm_inequality : Von Neumann's inequality uses the norm of H^inf.

    Notes
    -----
    Elements are functions of z, or lists of Taylor coefficients. For p = 2 the square of the norm is the sum of the squares of
    the Taylor coefficients, and the kernel is Szego's, ``1/(1 - z*conjugate(w))``. For other p the norm is an
    integral over the unit circle itself, so f must be continuous there.

    Examples
    --------
    >>> H = HardySpace()
    >>> H.norm([3, 4]), H.inner(lambda z: z, exp)
    (Num('5'), Num('1'))
    >>> k = H.kernel_function(0.5)
    >>> H.inner(k, lambda z: z**3)              # the value at 0.5
    Num('0.125')
    >>> H.norm(H.from_coefficients(lambda n: 1/(n + 1)))**2 - pi()**2/6 < Num("1e-45")
    True
    >>> HardySpace(1).norm(lambda z: (1 + z)**2), HardySpace(inf).norm(lambda z: 1 + z)
    (Num('2'), Num('2'))
    """

    def __init__(self, p=2):
        self.p = _exponent(p)
        self._is_hilbert = self.p is not inf and self.p == 2
        self._is_reflexive = self.p is not inf and self.p > 1
        self._is_separable = self.p is not inf
        self._is_banach = self.p is inf or self.p >= 1
        self.name = f"the Hardy space H^{self.p}"

    def _square(self, n):
        return Num(1)

    def inner(self, f, g):
        """The inner product of H^2. f and g are functions of z, or lists of Taylor coefficients."""
        if not self._is_hilbert:
            raise ValueError("only H^2 has an inner product")
        return super().inner(f, g)

    def norm(self, f):
        """The size of f. It's inf if f isn't in the space."""
        if self._is_hilbert:
            return super().norm(f)
        if isinstance(f, (list, tuple)):
            c = [Num(v) for v in f]
            f = lambda z: sum((a * z ** k for k, a in enumerate(c)), Num(0))      # noqa: E731
        if self.p is inf:
            from ..measure_theory.integrating import _as_set, _largest
            return _rounded(_largest(lambda t: abs(Num(f(exp(I * t)))), _as_set((Num(0), 2 * pi()))), Num.precision // 2)
        from .function_spaces import LebesgueSpace
        size = LebesgueSpace(self.p, (Num(0), Num(2)), breaks=[1]).norm(lambda t: f(exp(I * pi() * t)))
        return size if _is_unbounded(size) else _rounded(size / 2 ** (1 / self.p), 14)

    def kernel(self, z, w):
        """Szego's kernel, ``1/(1 - z*conjugate(w))``."""
        return 1 / (1 - Num(z) * Num(w).conjugate())

    @staticmethod
    def blaschke_product(zeros):
        """A function of size 1 on the whole unit circle, with zeros at the given points of the disk."""
        zeros = [Num(a) for a in zeros]
        if any(abs(a) >= 1 for a in zeros):
            raise ValueError("the zeros must be inside the unit disk")

        def B(z):
            out = Num(1)
            for a in zeros:
                out = out * (abs(a) / a * (a - z) / (1 - a.conjugate() * z) if a else z)
            return out
        return B


class BergmanSpace(_PowerSpace):
    """Bergman's space A^2: functions on the unit disk whose square has a finite integral over the area.

    Parameters
    ----------
    weight : number, optional
        With an a above -1 the weight in the integral is ``(a + 1)*(1 - |z|**2)**a/pi``.

    See Also
    --------
    HardySpace, FockSpace : Two more spaces like it.

    Examples
    --------
    >>> A = BergmanSpace()
    >>> A.inner(lambda z: z, lambda z: z + z**2)
    Num('0.5')
    >>> A.kernel(0.5, 0.5) == 1/(1 - Num(0.25))**2
    True
    >>> A.evaluation_norm(0)
    Num('1')
    """

    def __init__(self, weight=0):
        self.weight = _real(weight, "the weight")
        if self.weight <= -1:
            raise ValueError("the weight must be above -1")
        self.name = f"the Bergman space A^2{f' with weight {self.weight}' if self.weight else ''}"

    def _square(self, n):
        a = self.weight
        return 1 / (Num(n) + 1) if not a else gamma(Num(n) + 1) * gamma(a + 2) / gamma(n + a + 2)

    def kernel(self, z, w):
        """Bergman's kernel, ``1/(1 - z*conjugate(w))**(2 + a)``."""
        return 1 / (1 - Num(z) * Num(w).conjugate()) ** (2 + self.weight)


class FockSpace(_PowerSpace):
    """Fock's space, also called that of Segal and Bargmann: functions on the whole complex plane with a bell curve as weight.

    The square of the norm is the integral of ``|f(z)|**2 * exp(-|z|**2)/pi``. Here z and d/dz are the creation and
    annihilation operators of quantum physics.

    See Also
    --------
    annihilation_operator : These operators as matrices.
    HardySpace, BergmanSpace : On the unit disk.

    Examples
    --------
    >>> F = FockSpace()
    >>> F.inner(lambda z: z**3, lambda z: z**3)
    Num('6')
    >>> F.inner(F.kernel_function(2), lambda z: z**2 + 1)          # the value at 2
    Num('5')
    """

    def __init__(self):
        self.name = "the Fock space"

    def _square(self, n):
        return gamma(Num(n) + 1)

    def kernel(self, z, w):
        """The kernel, ``exp(z*conjugate(w))``."""
        return exp(Num(z) * Num(w).conjugate())


class KernelFunction:
    """A sum of kernels, ``c_1*K(x, x_1) + c_2*K(x, x_2) + ...``, as ReproducingKernelSpace makes them.

    Parameters
    ----------
    space : ReproducingKernelSpace
        The space it's in.
    points, numbers : list
        The x_k and the c_k.

    See Also
    --------
    ReproducingKernelSpace.interpolate : Makes one through given points.

    Examples
    --------
    >>> H = ReproducingKernelSpace(lambda x, y: exp(-(x - y)**2))
    >>> f = KernelFunction(H, [0, 1], [2, -1])
    >>> f(0) == 2 - exp(-1)
    True
    """

    def __init__(self, space, points, numbers):
        self.space, self.points, self.numbers = space, list(points), [Num(c) for c in numbers]
        if len(self.points) != len(self.numbers):
            raise ValueError("this needs a number for each point")

    def __call__(self, x):
        return sum((c * self.space.kernel(x, p) for c, p in zip(self.numbers, self.points)), Num(0))

    def __repr__(self):
        return f"<sum of {len(self.points)} kernels>"

    def __add__(self, other):
        if not isinstance(other, KernelFunction):
            return NotImplemented
        return KernelFunction(self.space, self.points + other.points, self.numbers + other.numbers)

    def __mul__(self, k):
        try:
            k = Num(k)
        except (TypeError, ValueError):
            return NotImplemented
        return KernelFunction(self.space, self.points, [k * c for c in self.numbers])

    __rmul__ = __mul__


class ReproducingKernelSpace(InnerProductSpace):
    """The Hilbert space of functions that belongs to a kernel, by the theorem of Moore and Aronszajn.

    Parameters
    ----------
    kernel : function
        ``kernel(x, y)``. For any points, the matrix of its values must have no eigenvalue below 0.

    See Also
    --------
    HardySpace, BergmanSpace, FockSpace : Known ones.
    KernelFunction : The elements.
    IntegralOperator : The operator with this kernel.

    Notes
    -----
    Ready-made kernels are ReproducingKernelSpace.gaussian(width), .polynomial(degree) and .brownian(). Machine learning uses
    such spaces for support vector machines and Gaussian processes.

    Examples
    --------
    >>> H = ReproducingKernelSpace.gaussian(1)
    >>> f = H.interpolate([0, 1, 2], [1, 3, 2])        # the smallest function through these points
    >>> round(f(1), 40), round(H.norm(f), 10)
    (Num('3'), Num('3.1763966039'))
    >>> H.is_positive([0, 1, 2, 5])
    True
    >>> ReproducingKernelSpace(lambda x, y: (x - y)**2).is_positive([0, 1])        # not a kernel
    False
    """

    _is_separable = None

    def __init__(self, kernel, name="the space of a kernel"):
        self._kernel, self.name = kernel, name

    @classmethod
    def gaussian(cls, width=1):
        """The kernel exp(-|x - y|**2/(2*width**2)), for numbers or Vectors."""
        width = _real(width, "the width")
        return cls(lambda x, y: exp(-abs(x - y) ** 2 / (2 * width ** 2)), "the space of the Gaussian kernel")

    @classmethod
    def polynomial(cls, degree=2, constant=1):
        """The kernel (x*y + constant)**degree. For Vectors, x*y is the dot product."""
        return cls(lambda x, y: ((x.dot(y) if isinstance(x, Vector) else x * y) + constant) ** degree,
                   f"the space of polynomials of degree {degree}")

    @classmethod
    def brownian(cls):
        """The kernel min(x, y) for numbers from 0 on. Its functions have f(0) = 0 and a slope in L^2."""
        return cls(lambda x, y: min(x, y), "the space of Brownian motion")

    def kernel(self, x, y):
        """The value of the kernel."""
        x, y = (Num(v) if isinstance(v, (int, float, str)) else v for v in (x, y))
        return Num(self._kernel(x, y))

    def kernel_matrix(self, points):
        """The kernel of all pairs of points, as a Matrix."""
        points = list(points)
        return Matrix([[self.kernel(x, y) for y in points] for x in points])

    def is_positive(self, points):
        """Has the kernel matrix of these points no eigenvalue below 0? A kernel needs this for all points."""
        from ..linear_algebra.eigen import eigenvalues
        K = self.kernel_matrix(points)
        return K.is_hermitian() and all(v.real >= -Num("1e-25") * (1 + abs(v)) for v in eigenvalues(K))

    def kernel_function(self, x):
        """The f with inner(f, g) = g(x) for all g in the space."""
        return KernelFunction(self, [x], [1])

    def inner(self, f, g):
        """The inner product of two KernelFunctions."""
        if not isinstance(f, KernelFunction) or not isinstance(g, KernelFunction):
            raise TypeError("this needs functions made by interpolate or kernel_function")
        return sum((a.conjugate() * b * self.kernel(x, y) for a, x in zip(f.numbers, f.points)
                    for b, y in zip(g.numbers, g.points)), Num(0))

    def interpolate(self, points, values, noise=0):
        """The function with the smallest norm that has these values at these points. With noise above 0 it only comes close to
        them, and is smoother (ridge regression, or the mean of a Gaussian process)."""
        points, values = list(points), list(values)
        noise = _real(noise, "the noise")
        c = solve(self.kernel_matrix(points) + noise * Matrix.identity(len(points)), Vector(values))
        return KernelFunction(self, points, list(c))
