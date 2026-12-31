"""Solving equations step by step, using only products of the matrix with vectors."""

from ..core.matrix import _from_float, Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector
from .sparse import _as_sparse, _MoreDigits, _numbers, _times, _vector, SparseLU, SparseMatrix

__all__ = ["conjugate_gradient", "minimal_residual", "gmres", "bicgstab", "gauss_seidel", "sparse_least_squares",
           "IterativeSolution", "preconditioner", "Preconditioner"]


# ---------------------------------------------------------------------------
# All methods work on plain lists of Nums or floats
# ---------------------------------------------------------------------------

def _dot(x, y, zero):
    """The sum of conjugate(x) times y."""
    return sum([a.conjugate() * b for a, b in zip(x, y)], zero)


def _length(x, zero):
    return sum([abs(a)**2 for a in x], zero.real)**(0.5 if isinstance(zero, float) else Num("0.5"))


def _plus(x, k, y):
    """x + k y."""
    return [a + k * b for a, b in zip(x, y)]


class _System:
    """A x = b, ready for a method: the matrix as a function of lists, its kind of numbers, and where to stop."""

    def __init__(self, A, b, start, precondition, precision, steps, square=True):
        self.function, self.lists = None, False       # lists: the function works with lists of floats or Nums
        if hasattr(A, "_times") and hasattr(A, "is_fast"):       # a matrix that knows a fast way to multiply, from fast_algorithms
            self.function, self.fast, (self.m, self.n) = A._times, A.is_fast, A.shape
            self.lists = True
            if self.n != self.m:
                raise ValueError(f"this needs a square matrix, not {self.m}x{self.n}")
        elif callable(A) and not isinstance(A, (Matrix, SparseMatrix)):
            if not square:
                raise TypeError("this needs a matrix")
            self.function, self.fast = A, False
            b = b if isinstance(b, (Vector, list, tuple)) else list(b)
            self.n = self.m = len(b)
        else:
            self.A = _as_sparse(A)
            self.fast, (self.m, self.n) = self.A.is_fast, self.A.shape
            if square and self.n != self.m:
                raise ValueError(f"this needs a square matrix, not {self.m}x{self.n}")
        self.zero = 0.0 if self.fast else Num(0)
        precision = _whole_number(precision, "precision")
        if not 1 <= precision <= (12 if self.fast else Num.precision) and not (self.fast and precision == 15):
            raise ValueError("precision must be at least 1, and at most " + ("12 for a fast matrix" if self.fast else "Num.precision"))
        self.goal = 10.0**-min(precision, 12) if self.fast else Num(10)**-precision
        self.steps = 10 * self.n + 100 if steps is None else _whole_number(steps, "steps")
        self.b = _numbers(b, self.m, self.fast)
        self.x = [self.zero] * self.n if start is None else _numbers(start, self.n, self.fast, "start")
        self.size = _length(self.b, self.zero)
        self.precondition = precondition

    def times(self, x):
        if self.function is None:
            return _times(self.A._rows, x, self.zero)
        if self.lists:
            return self.function(x)
        return _numbers(self.function(Vector(x)), self.n, False, "the answer of the function")

    def eased(self, r):
        """The preconditioner on a list."""
        P = self.precondition
        if P is None:
            return r
        if hasattr(P, "_eased") and P.is_fast == self.fast:       # it works with the same lists
            return P._eased(r)
        if isinstance(P, (Preconditioner, SparseLU)):
            if P._A.shape[0] != self.n:
                raise ValueError("the preconditioner belongs to a matrix of another size")
            if P._fast != self.fast:
                P = self.precondition = type(P)(SparseMatrix(P._A, fast=self.fast), *P._options())
            return P._solve(r)
        return _numbers(P(_vector(r, self.fast)), self.n, self.fast, "the answer of the preconditioner")

    def rest(self, x):
        return [b - a for a, b in zip(self.times(x), self.b)]

    def solution(self, x, sizes):
        """The answer, with the true residual at the end."""
        size = self.size or 1
        last = _length(self.rest(x), self.zero) / size
        sizes = [s / size for s in sizes]
        return IterativeSolution(_vector(x, self.fast), [_from_float(s) if self.fast else s + 0 for s in sizes],
                                 _from_float(last) if self.fast else last + 0, bool(last <= 10 * self.goal))


def _method(f):
    """Work with a few digits more, and see to b = 0."""
    def work(system):
        with _MoreDigits(0 if system.fast else 10):
            if not system.size:
                out = system.solution([system.zero] * system.n, [system.zero.real])
            else:
                out = system.solution(*f(system, system.goal * system.size))
        if not system.fast:                       # back to the usual number of digits
            out.x, out.residual, out.residuals = Vector([v + 0 for v in out.x]), out.residual + 0, [v + 0 for v in out.residuals]
        return out
    return work


class IterativeSolution:
    """The answer of a method that comes closer step by step, such as conjugate_gradient.

    Parameters
    ----------
    x : Vector
        The answer.
    residuals : list
        The length of b - A x divided by that of b, at the start and after each step, as the method keeps track of it.
    residual : Num
        The same for x, worked out again from A and b.
    converged : bool
        Did it get as close as it should?

    See Also
    --------
    conjugate_gradient, gmres, minimal_residual, bicgstab : Give these.
    solution_errors : How wrong x can be.

    Examples
    --------
    >>> s = conjugate_gradient([[4, 1], [1, 3]], [1, 2])
    >>> s
    <solution after 2 steps>
    >>> s.steps, s.converged, round(11*s.x[0], 40)
    (2, True, 1)
    """

    def __init__(self, x, residuals, residual, converged):
        self.x, self.residuals, self.residual, self.converged = x, residuals, residual, converged

    @property
    def steps(self):
        """How many steps it took."""
        return len(self.residuals) - 1

    def __repr__(self):
        steps = f"{self.steps} step{'s' * (self.steps != 1)}"
        return f"<solution after {steps}>" if self.converged else f"<no solution after {steps}, residual {self.residual:.2}>"


# ---------------------------------------------------------------------------
# Preconditioners
# ---------------------------------------------------------------------------

class Preconditioner:
    """A quick, rough way to solve A x = b, as preconditioner(A, kind) gives it. P(r) is about ``A**-1 r``.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.
    kind : str
        See preconditioner.
    omega : number, optional
        See preconditioner.

    See Also
    --------
    preconditioner : Makes it, and says which kinds there are.

    Examples
    --------
    >>> P = preconditioner([[4, 1], [1, 2]], "diagonal")
    >>> P
    <diagonal preconditioner of a 2x2 matrix>
    >>> P([8, 8])
    Vector(2, 4)
    """

    def __init__(self, A, kind="incomplete", omega=1):
        A = _as_sparse(A)
        if not A.is_square():
            raise ValueError("this needs a square matrix")
        self._A, self.kind, self.omega, self._fast = A, kind, omega, A.is_fast
        n = A.shape[0]
        if kind not in ("diagonal", "ssor", "incomplete"):
            raise ValueError('kind must be "diagonal", "ssor" or "incomplete"')
        rows = A._rows
        if any(not row.get(i) for i, row in enumerate(rows)):
            raise ZeroDivisionError("this needs numbers that aren't 0 on the whole diagonal")
        if kind == "diagonal":
            self._pivots = [rows[i][i] for i in range(n)]
        elif kind == "ssor":
            w = float(omega) if self._fast else Num(omega)
            if not 0 < w < 2:
                raise ValueError("omega must be between 0 and 2")
            self._pivots = [rows[i][i] / w for i in range(n)]
            self._scale = 2 / w - 1            # so that it is about A itself
            self._lower = [{j: v for j, v in row.items() if j < i} for i, row in enumerate(rows)]
            self._upper = [{j: v for j, v in row.items() if j > i} for i, row in enumerate(rows)]
        else:                                  # elimination that drops every new number
            rows = [dict(row) for row in rows]
            for i, row in enumerate(rows):
                for k in sorted(j for j in row if j < i):
                    f = row[k] = row[k] / rows[k][k]
                    for j, v in rows[k].items():
                        if j > k and j in row:
                            row[j] = row[j] - f * v
                if not row[i]:
                    raise ZeroDivisionError("the incomplete elimination meets a 0. Use another kind")
            self._pivots = [row[i] for i, row in enumerate(rows)]
            self._lower = [{j: v for j, v in row.items() if j < i} for i, row in enumerate(rows)]
            self._upper = [{j: v for j, v in row.items() if j > i} for i, row in enumerate(rows)]

    def _options(self):
        return self.kind, self.omega

    def _solve(self, r):
        d = self._pivots
        if self.kind == "diagonal":
            return [a / p for a, p in zip(r, d)]
        n, x = len(r), list(r)
        zero = 0.0 if self._fast else Num(0)
        if self.kind == "ssor":                # (D/w + L) (D/w)^-1 (D/w + U), divided by 2/w - 1
            for i in range(n):
                x[i] = (x[i] * self._scale - sum([v * x[j] for j, v in self._lower[i].items()], zero)) / d[i]
            x = [a * p for a, p in zip(x, d)]
        else:
            for i in range(n):
                x[i] = x[i] - sum([v * x[j] for j, v in self._lower[i].items()], zero)
        for i in range(n - 1, -1, -1):
            x[i] = (x[i] - sum([v * x[j] for j, v in self._upper[i].items()], zero)) / d[i]
        return x

    def __call__(self, r):
        return _vector(self._solve(_numbers(r, self._A.shape[0], self._fast, "the vector")), self._fast)

    def __repr__(self):
        return f"<{self.kind} preconditioner of a {self._A.shape[0]}x{self._A.shape[0]} matrix>"


def preconditioner(A, kind="incomplete", omega=1):
    """A quick, rough way to solve A x = b, which makes conjugate_gradient or gmres need fewer steps.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix without zeros on its diagonal.
    kind : str, optional
        * "incomplete" eliminates, but keeps only the places that aren't 0 in A (incomplete LU, and Cholesky if A is Hermitian).
        * "ssor" sweeps down and up once, like gauss_seidel.
        * "diagonal" only divides by the diagonal (Jacobi).
    omega : number, optional
        For "ssor", between 0 and 2: more than 1 overshoots on purpose.

    Returns
    -------
    Preconditioner
        Give it to a method as precondition=. For your own, any function that takes and gives a Vector will do.

    Raises
    ------
    ZeroDivisionError
        If there is a 0 on the diagonal, or incomplete elimination meets one.
    ValueError
        If there is no such kind.

    See Also
    --------
    SparseLU : Takes the matrix apart exactly.

    Examples
    --------
    >>> A = SparseMatrix.grid_laplacian(20, 20, fast=True)
    >>> b = [k*k % 11 for k in range(400)]
    >>> conjugate_gradient(A, b).steps > 2*conjugate_gradient(A, b, precondition=preconditioner(A)).steps
    True
    """
    return Preconditioner(A, kind, omega)


# ---------------------------------------------------------------------------
# The methods
# ---------------------------------------------------------------------------

@_method
def _cg(s, goal):
    x, zero = s.x, s.zero
    r = s.rest(x)
    z = s.eased(r)
    p, rz, sizes = z, _dot(r, z, zero), [_length(r, zero)]
    while sizes[-1] > goal and len(sizes) <= s.steps:
        q = s.times(p)
        bend = _dot(p, q, zero).real
        if bend <= 0:
            raise ValueError("the matrix isn't positive definite. Use minimal_residual or gmres")
        k = rz / bend
        x, r = _plus(x, k, p), _plus(r, -k, q)
        z = s.eased(r)
        old, rz = rz, _dot(r, z, zero)
        p = _plus(z, rz / old, p)
        sizes.append(_length(r, zero))
    return x, sizes


def conjugate_gradient(A, b, start=None, precondition=None, precision=15, steps=None):
    """Solve A x = b for a Hermitian positive definite matrix, with the method of conjugate gradients.

    Parameters
    ----------
    A : SparseMatrix, Matrix, list or function
        The matrix, or a function that takes a Vector v and gives A v.
    b : Vector or list
        The right side.
    start : Vector or list, optional
        A first guess.
    precondition : Preconditioner or function, optional
        See preconditioner. It must be Hermitian and positive definite too.
    precision : int, optional
        It stops when b - A x is ``10**-precision`` times as long as b. For fast matrices 12 is the most.
    steps : int, optional
        It gives up after so many. 10 for each row and 100 more if you leave it out.

    Returns
    -------
    IterativeSolution
        With .x, .steps, .residuals and .converged.

    Raises
    ------
    ValueError
        If it turns out that A isn't positive definite, or the sizes don't fit.

    See Also
    --------
    minimal_residual : For Hermitian matrices that aren't positive definite.
    gmres : For all others.
    SparseMatrix.solve : Without steps.

    Notes
    -----
    Without rounding it would end after as many steps as there are different eigenvalues. Usually it is close much sooner: the error gets
    smaller by (sqrt(c) - 1)/(sqrt(c) + 1) or more in each step, where c is the condition number.

    A must be Hermitian. That isn't checked, as it can be a function.

    Examples
    --------
    >>> A = SparseMatrix.grid_laplacian(30)
    >>> s = conjugate_gradient(A, [1]*30)
    >>> s.converged, s.steps
    (True, 15)
    >>> round(s.x[0], 12), round(s.x[14], 12)
    (15, 120)
    >>> conjugate_gradient(lambda v: 2*v, [2, 4, 6]).x
    Vector(1, 2, 3)
    """
    return _cg(_System(A, b, start, precondition, precision, steps))


@_method
def _minres(s, goal):
    """Lanczos vectors v, and the least squares problem with the three diagonals solved by rotations on the way."""
    x, zero = s.x, s.zero
    r = s.rest(x)
    z = s.eased(r)
    beta = _dot(r, z, zero).real
    if beta < 0:
        raise ValueError("the preconditioner isn't positive definite")
    root = (lambda v: v**0.5) if s.fast else (lambda v: v**Num("0.5"))
    beta = root(beta)
    old, rest, sizes = [zero] * s.n, beta, [_length(r, zero)]
    c = c1 = 1 + zero.real
    t = t1 = zero.real
    d = d1 = [zero] * s.n
    last = zero.real
    while sizes[-1] > goal and len(sizes) <= s.steps and beta:
        v = [a / beta for a in z]
        q = s.times(v)
        alpha = _dot(v, q, zero).real
        new = [a - alpha / beta * b - (beta / last * e if last else zero) for a, b, e in zip(q, r, old)]
        old, r = r, new
        z = s.eased(r)
        last, beta = beta, _dot(r, z, zero).real
        if beta < 0:
            raise ValueError("the preconditioner isn't positive definite")
        beta = root(beta)
        far = t1 * last                           # the column (far, next, own) after two old rotations
        near = c * c1 * last + t * alpha
        own = c * alpha - t * c1 * last
        both = root(own * own + beta * beta)
        if not both:
            raise ZeroDivisionError("this matrix has no inverse")
        c1, t1, c, t = c, t, own / both, beta / both
        d1, d = d, [(a - far * e - near * f) / both for a, e, f in zip(v, d1, d)]
        x = _plus(x, c * rest, d)
        rest = -t * rest
        sizes.append(abs(rest) if s.precondition is None else _length(s.rest(x), zero))
    return x, sizes


def minimal_residual(A, b, start=None, precondition=None, precision=15, steps=None):
    """Solve A x = b for a Hermitian matrix, which can have negative eigenvalues too (the MINRES method).

    Parameters
    ----------
    A : SparseMatrix, Matrix, list or function
        The matrix, or a function that takes a Vector v and gives A v.
    b : Vector or list
        The right side.
    start : Vector or list, optional
        A first guess.
    precondition : Preconditioner or function, optional
        See preconditioner. It must be Hermitian and positive definite.
    precision : int, optional
        It stops when b - A x is ``10**-precision`` times as long as b. For fast matrices 12 is the most.
    steps : int, optional
        It gives up after so many.

    Returns
    -------
    IterativeSolution
        With .x, .steps, .residuals and .converged.

    Raises
    ------
    ValueError
        If the sizes don't fit.
    ZeroDivisionError
        If it turns out that A has no inverse.

    See Also
    --------
    conjugate_gradient : Quicker for positive definite matrices.
    gmres : Doesn't need a Hermitian matrix.

    Notes
    -----
    Of all vectors that k products with A can reach, it gives the one with the shortest b - A x. It keeps only a few vectors.

    Examples
    --------
    >>> A = SparseMatrix.diagonals({-1: 2, 0: 1, 1: 2}, 12)
    >>> s = minimal_residual(A, A @ Vector([1]*12))
    >>> s.converged, round(s.x[5], 12)
    (True, 1)
    """
    return _minres(_System(A, b, start, precondition, precision, steps))


def _rotation(a, b, root):
    """(c, s) with c real, such that (c, s; -conj(s), c) turns (a, b) into (r, 0), for a real b."""
    if not b:
        return 1 + 0 * b, 0 * b
    size = root(abs(a)**2 + b * b)
    if not a:
        return 0 * b, 1 + 0 * b
    return abs(a) / size, a / abs(a) * b / size


@_method
def _gmres(s, goal):
    x, zero, sizes = s.x, s.zero, None
    root = (lambda v: v**0.5) if s.fast else (lambda v: v**Num("0.5"))
    while True:
        r = s.rest(x)
        size = _length(r, zero)
        sizes = sizes or [size]
        if size <= goal or len(sizes) > s.steps:
            return x, sizes
        V, Z, H, turns, g = [[a / size for a in r]], [], [], [], [size]
        while g[-1] and abs(g[-1]) > goal and len(H) < s.restart and len(sizes) <= s.steps:
            Z.append(s.eased(V[-1]))
            w = s.times(Z[-1])
            before, column = _length(w, zero), [zero] * len(V)
            for _ in range(2):                    # twice, against rounding errors
                for i, v in enumerate(V):
                    k = _dot(v, w, zero)
                    column[i] = column[i] + k
                    w = _plus(w, -k, v)
            far = _length(w, zero)
            if far <= before * (1e-14 if s.fast else Num(10)**(5 - Num.precision)):
                far = 0 * far
            for i, (c, t) in enumerate(turns):
                next_one = column[i + 1] if i + 1 < len(column) else far
                column[i], new = c * column[i] + t * next_one, c * next_one - t.conjugate() * column[i]
                if i + 1 < len(column):
                    column[i + 1] = new
            c, t = _rotation(column[-1], far, root)
            top = c * column[-1] + t * far
            if not top:
                raise ZeroDivisionError("this matrix has no inverse")
            column[-1] = top
            H.append(column)
            turns.append((c, t))
            g[-1:] = [c * g[-1], -t.conjugate() * g[-1]]
            sizes.append(abs(g[-1]))
            if not far:
                break
            V.append([a / far for a in w])
        y = g[:len(H)]
        for i in range(len(H) - 1, -1, -1):
            y[i] = (y[i] - sum([H[j][i] * y[j] for j in range(i + 1, len(H))], zero)) / H[i][i]
        for k, z in zip(y, Z):
            x = _plus(x, k, z)


def gmres(A, b, start=None, precondition=None, precision=15, steps=None, restart=50):
    """Solve A x = b for any matrix with an inverse, with the GMRES method.

    Parameters
    ----------
    A : SparseMatrix, Matrix, list or function
        The matrix, or a function that takes a Vector v and gives A v.
    b : Vector or list
        The right side.
    start : Vector or list, optional
        A first guess.
    precondition : Preconditioner or function, optional
        See preconditioner.
    precision : int, optional
        It stops when b - A x is ``10**-precision`` times as long as b. For fast matrices 12 is the most.
    steps : int, optional
        It gives up after so many.
    restart : int, optional
        It keeps so many vectors. Then it starts again from where it is. More are better, but need more work.

    Returns
    -------
    IterativeSolution
        With .x, .steps, .residuals and .converged.

    Raises
    ------
    ValueError
        If the sizes don't fit.
    ZeroDivisionError
        If it turns out that A has no inverse.

    See Also
    --------
    bicgstab : Keeps only a few vectors.
    arnoldi : The vectors it uses.

    Notes
    -----
    Of all vectors that k products with A can reach, it gives the one with the shortest b - A x. Without restarts it ends after at
    most as many steps as A has rows. With them it can get stuck.

    Examples
    --------
    >>> A = SparseMatrix.diagonals({-1: -2, 0: 3, 1: 1}, 20)
    >>> s = gmres(A, A @ Vector(list(range(20))))
    >>> s.converged, [round(v, 12) for v in s.x[:4]]
    (True, [0, 1, 2, 3])
    """
    system = _System(A, b, start, precondition, precision, steps)
    system.restart = _whole_number(restart, "restart")
    if system.restart < 1:
        raise ValueError("restart must be 1 or more")
    return _gmres(system)


@_method
def _stab(s, goal):
    x, zero = s.x, s.zero
    r = s.rest(x)
    shadow, p, sizes = r, r, [_length(r, zero)]
    rho = _dot(shadow, r, zero)
    while sizes[-1] > goal and len(sizes) <= s.steps:
        y = s.eased(p)
        v = s.times(y)
        below = _dot(shadow, v, zero)
        small = (1e-14 if s.fast else Num(10)**(5 - Num.precision)) * _length(shadow, zero)
        if abs(rho) <= small * sizes[-1] or abs(below) <= small * _length(v, zero):   # it got stuck: begin again from here
            r = s.rest(x)
            shadow, p, rho = r, r, _dot(r, r, zero)
            y = s.eased(p)
            v = s.times(y)
            below = _dot(shadow, v, zero)
            if not below:
                break
        k = rho / below
        half = _plus(r, -k, v)
        z = s.eased(half)
        t = s.times(z)
        square = _dot(t, t, zero)
        w = _dot(t, half, zero) / square if square else zero
        x = _plus(_plus(x, k, y), w, z)
        r = _plus(half, -w, t)
        sizes.append(_length(r, zero))
        old, rho = rho, _dot(shadow, r, zero)
        if w:
            p = _plus(r, rho / old * (k / w), _plus(p, -w, v))
        else:
            shadow, p, rho = r, r, _dot(r, r, zero)
    return x, sizes


def bicgstab(A, b, start=None, precondition=None, precision=15, steps=None):
    """Solve A x = b for any matrix with an inverse, keeping only a few vectors (the BiCGSTAB method).

    Parameters
    ----------
    A : SparseMatrix, Matrix, list or function
        The matrix, or a function that takes a Vector v and gives A v.
    b : Vector or list
        The right side.
    start : Vector or list, optional
        A first guess.
    precondition : Preconditioner or function, optional
        See preconditioner.
    precision : int, optional
        It stops when b - A x is ``10**-precision`` times as long as b. For fast matrices 12 is the most.
    steps : int, optional
        It gives up after so many. Each has two products with A.

    Returns
    -------
    IterativeSolution
        With .x, .steps, .residuals and .converged.

    Raises
    ------
    ValueError
        If the sizes don't fit.

    See Also
    --------
    gmres : Needs fewer products, but more memory.

    Notes
    -----
    Its residuals can go up and down, and for some matrices it doesn't get there. Look at .converged.

    Examples
    --------
    >>> A = SparseMatrix.diagonals({-1: -2, 0: 5, 1: 1}, 50)
    >>> s = bicgstab(A, A @ Vector([1]*50))
    >>> s.converged, round(s.x[7], 12)
    (True, 1)
    """
    return _stab(_System(A, b, start, precondition, precision, steps))


@_method
def _sweeps(s, goal):
    x, zero, rows, w = list(s.x), s.zero, s.A._rows, s.omega
    if any(not row.get(i) for i, row in enumerate(rows)):
        raise ZeroDivisionError("this needs numbers that aren't 0 on the whole diagonal")
    sizes = [_length(s.rest(x), zero)]
    while sizes[-1] > goal and len(sizes) <= s.steps:
        for i, row in enumerate(rows):
            x[i] = x[i] + w * (s.b[i] - sum([v * x[j] for j, v in row.items()], zero)) / row[i]
        sizes.append(_length(s.rest(x), zero))
        if sizes[-1] > sizes[0] * 10**12:         # it runs away
            break
    return x, sizes


def gauss_seidel(A, b, omega=1, start=None, precision=15, steps=None):
    """Solve A x = b by going through the equations again and again, and making each one right in turn.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix without zeros on its diagonal.
    b : Vector or list
        The right side.
    omega : number, optional
        1 is Gauss and Seidel's method. More than 1 goes further each time (successive over-relaxation, SOR), which can be much
        quicker. It must be below 2.
    start : Vector or list, optional
        A first guess.
    precision : int, optional
        It stops when b - A x is ``10**-precision`` times as long as b. For fast matrices 12 is the most.
    steps : int, optional
        It gives up after so many rounds.

    Returns
    -------
    IterativeSolution
        With .x, .steps, .residuals and .converged.

    Raises
    ------
    ZeroDivisionError
        If there is a 0 on the diagonal.
    ValueError
        If omega isn't between 0 and 2, or the sizes don't fit.

    See Also
    --------
    conjugate_gradient : Usually much quicker.

    Notes
    -----
    It always works for Hermitian positive definite matrices, and if each number on the diagonal is larger than all others in its
    row together.

    Examples
    --------
    >>> A = SparseMatrix.diagonals({-1: -1, 0: 2, 1: -1}, 10)
    >>> slow, quick = gauss_seidel(A, [1]*10), gauss_seidel(A, [1]*10, omega="1.56")
    >>> round(quick.x[0], 12), slow.steps > 5*quick.steps
    (5, True)
    """
    system = _System(A, b, start, None, precision, steps)
    if system.function is not None:
        raise TypeError("this needs a matrix, not a function")
    omega = Num(omega)
    if not omega.is_real() or not 0 < omega < 2:
        raise ValueError("omega must be between 0 and 2")
    if steps is None:
        system.steps = max(system.steps, 10000)
    system.omega = float(omega) if system.fast else omega
    return _sweeps(system)


@_method
def _cgls(s, goal):
    """Conjugate gradients for A^H A x = A^H b, without ever making that product."""
    x, zero, down = s.x, s.zero, s.A.H._rows
    r = s.rest(x)
    z = _times(down, r, zero)
    first = _length(_times(down, s.b, zero), zero)
    p, size, sizes = z, _length(z, zero), [_length(r, zero)]
    while size > goal / s.size * first and len(sizes) <= s.steps:
        q = _times(s.A._rows, p, zero)
        below = _length(q, zero)
        if not below:
            break
        k = (size / below)**2
        x, r = _plus(x, k, p), _plus(r, -k, q)
        z = _times(down, r, zero)
        size, old = _length(z, zero), size
        p = _plus(z, (size / old)**2, p)
        sizes.append(_length(r, zero))
    s.good = size <= goal / s.size * first
    return x, sizes


def sparse_least_squares(A, b, start=None, precision=15, steps=None):
    """The x that makes A x as close to b as possible, for a sparse matrix that needn't be square.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        The matrix.
    b : Vector or list
        One number for each row.
    start : Vector or list, optional
        A first guess.
    precision : int, optional
        It stops when ``A.H (b - A x)`` is ``10**-precision`` times as long as ``A.H b``. For fast matrices 12 is the most.
    steps : int, optional
        It gives up after so many.

    Returns
    -------
    IterativeSolution
        Its .residual is how far A x stays away from b, divided by the length of b. That needn't be small.

    Raises
    ------
    ValueError
        If the sizes don't fit.

    See Also
    --------
    least_squares : For ordinary matrices.

    Notes
    -----
    If several x are equally good, it gives the shortest one, as long as start is left out.

    Examples
    --------
    The straight line through (0, 1), (1, 3), (2, 4) and (3, 4):

    >>> s = sparse_least_squares([[1, 0], [1, 1], [1, 2], [1, 3]], [1, 3, 4, 4])
    >>> s.converged, [round(v, 12) for v in s.x]
    (True, [1.5, 1])
    """
    system = _System(A, b, start, None, precision, steps, square=False)
    system.good = True
    s = _cgls(system)
    s.converged = system.good
    return s
