"""Linear differential-algebraic equations with constant matrices: E x' = A x + push(t)."""

from ..core.expressions import _arity, _evaluate, _Formula, _K, _simplify, Expr
from ..core.matrix import inverse, Matrix
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector
from ..differential_equations.ode import solve_ode
from ..linear_algebra.eigen import eigenvalues
from ..linear_algebra.row_reduction import column_space, null_space
from ..stochastic_calculus.ito_formulas import _slope, _traced

__all__ = ["LinearDAE"]


def _tidy(rows, digits):
    """Without the digits that are only noise."""
    size = max([abs(v) for row in rows for v in row] + [Num(0)]) or Num(1)
    return Matrix([[_round_to(v, size, digits) for v in row] for row in rows])


def _times(A, x):
    return [sum((a * b for a, b in zip(row, x)), Num(0)) for row in A.entries]


class LinearDAE:
    """The equations E x'(t) = A x(t) + push(t) with constant matrices, where E may have no inverse.

    Parameters
    ----------
    E, A : Matrix or list
        Two square matrices of the same size.
    push : function or list, optional
        A function of t that gives a list, or a list of numbers. Its derivatives are needed, so it must be a formula.

    Raises
    ------
    ValueError
        If the matrices don't fit, or det(s E - A) is 0 for all s. Then the equations leave something open, or contradict themselves.

    See Also
    --------
    DAE, solve_dae : For equations of any kind.
    drazin_inverse : Another way to write the solution.
    DelaySystem : If the equation reacts late.

    Notes
    -----
    In other coordinates such a system falls into two parts (Weierstrass): an ordinary equation w' = J w + ..., and N v' = v + ... where a power of N is 0. The second part has
    no freedom at all: v follows from the push and its derivatives. The index is the smallest k with N**k = 0. This is found from the numbers in the matrices, so it is
    also right where only the structure of the equations would mislead.

    Examples
    --------
    A capacitor of 2 F with a resistor of 3 ohm. The unknowns are the voltage and the current, C v' = i and v + R i = 0:

    >>> S = LinearDAE([[2, 0], [0, 0]], [[0, 1], [1, 3]])
    >>> S
    <E x' = A x with 2 unknowns: index 1, 1 free starting value>
    >>> S.rates()
    [-0.16666666666666666667]
    >>> x = S.solve([6, -2])
    >>> x(6)
    Vector(2.20727664702865, -0.735758882342885)

    With a push, x2 = sin(t) and x1 = x2' follow without any freedom:

    >>> S = LinearDAE([[0, 1], [0, 0]], [[1, 0], [0, 1]], lambda t: [0, -sin(t)])
    >>> S.index, S.freedom
    (2, 0)
    >>> S.solve()(0)
    Vector(1, 0)
    """

    def __init__(self, E, A, push=None):
        self.E, self.A = (M if isinstance(M, Matrix) else Matrix(M) for M in (E, A))
        n = self.E.shape[0]
        if self.E.shape != (n, n) or self.A.shape != (n, n):
            raise ValueError("E and A must be square matrices of the same size")
        if any(not Num(v).is_real() for M in (self.E, self.A) for row in M.entries for v in row):
            raise ValueError("E and A must be real")
        self.n = n
        if push is None:
            self._push = None
        elif _is_function(push):
            if _arity(push) != 1:
                raise ValueError("push must be a function of t")
            self._push = _traced(push, 1, "push")
        else:
            self._push = [_K(Num(v)) for v in push]
        if self._push is not None and (not isinstance(self._push, list) or len(self._push) != n):
            raise ValueError(f"push must give a list of {n} numbers")
        old = Num.precision
        Num.precision = old + 20
        try:
            self._take_apart()
        finally:
            Num.precision = old

    def _take_apart(self):
        n, E, A = self.n, self.E, self.A
        size = max([abs(Num(v)) for M in (E, A) for row in M.entries for v in row])
        best = None                                         # a place s where s*E - A is far from singular
        for s in ("0.7390851", "-1.3247179", "2.6180339", "-0.4142135", "4.6692016", "-7.3890560", *range(8, 8 + n)):
            M = E * Num(s) - A
            try:
                back = inverse(M)
            except (ArithmeticError, ValueError):
                continue
            big = max(abs(v) for row in back.entries for v in row)
            if best is None or big < best[0]:
                best = big, Num(s), back
        if best is None or best[0] * size > Num(10) ** (Num.precision // 2):
            raise ValueError("det(s E - A) is 0 for all s, so these equations don't determine the solution")
        _, self._place, back = best
        H = _tidy((back @ E).entries, Num.precision - 8)
        power, rank, self.index = Matrix.identity(n), n, 0
        while True:
            new = _tidy((power @ H).entries, Num.precision - 8)
            if not any(v for row in new.entries for v in row):
                columns = []
            else:
                columns = column_space(new).basis
            if len(columns) == rank:
                break
            power, rank, self.index = new, len(columns), self.index + 1
        self.freedom = r = rank
        slow = [Vector([int(i == j) for i in range(n)]) for j in range(n)] if r == n else column_space(power).basis if r else []
        fast = [] if r == n else null_space(power).basis if r else [Vector([int(i == j) for i in range(n)]) for j in range(n)]
        Q = Matrix([[v[i] for v in list(slow) + list(fast)] for i in range(n)])
        EQ, AQ = E @ Q, A @ Q
        P = inverse(Matrix([[EQ[i, j] if j < r else AQ[i, j] for j in range(n)] for i in range(n)]))
        PA, PE = _tidy((P @ AQ).entries, Num.precision - 8), _tidy((P @ EQ).entries, Num.precision - 8)
        self._P, self._Q, self._back = P, Q, inverse(Q)
        self._J = [[PA[i, j] for j in range(r)] for i in range(r)]
        self._N = [[PE[i, j] for j in range(r, n)] for i in range(r, n)]

    def __repr__(self):
        return (f"<E x' = A x{' + push(t)' if self._push else ''} with {self.n} unknown{'s' * (self.n > 1)}: index {self.index}, "
                f"{self.freedom} free starting value{'s' * (self.freedom != 1)}>")

    def rates(self):
        """The numbers s where exp(s*t)*v is a solution without the push: the roots of det(s E - A), the largest real part first. There are as many as `freedom` says.

        >>> LinearDAE([[1, 0, 0], [0, 1, 0], [0, 0, 0]], [[0, 1, 0], [-1, 0, 1], [1, 1, 1]]).rates()
        [-0.5 + 1.3228756555322952953i, -0.5 - 1.3228756555322952953i]
        """
        if not self.freedom:
            return []
        old = Num.precision
        Num.precision = old + 20
        try:
            found = eigenvalues(Matrix(self._J))
        finally:
            Num.precision = old
        size = max(map(abs, found)) or Num(1)
        return sorted((_round_to(v, max(abs(v), size * Num("1e-10")), min(old, 20)) for v in found), key=lambda v: (-v.real, abs(v.imag), -v.imag))

    def is_stable(self):
        """Do all solutions go to 0 without the push?

        >>> LinearDAE([[1, 0], [0, 0]], [[0, 1], [1, 1]]).is_stable()
        True
        """
        return all(v.real < 0 for v in self.rates())

    def weierstrass(self):
        """(P, Q, J, N) where P E Q has the blocks 1 and N, and P A Q has the blocks J and 1. All else is 0, and so is a power of N. J or N is None if it has no rows.

        >>> P, Q, J, N = LinearDAE([[1, 1], [0, 0]], [[-2, 0], [1, 1]]).weierstrass()
        >>> J, N
        (None, Matrix([[-0.5, -0.5],
                [ 0.5,  0.5]]))
        """
        d = Num.precision
        return (_tidy(self._P.entries, d), _tidy(self._Q.entries, d), _tidy(self._J, d) if self._J else None, _tidy(self._N, d) if self._N else None)

    def _pushes(self):
        """The push in the other coordinates, as formulas of t: (for the slow part, the fast part itself)."""
        n, r = self.n, self.freedom
        if self._push is None:
            return [_K(0)] * r, [_K(0)] * (n - r)

        def mixed(rows, trees):
            out = []
            for row in rows:
                total = _K(0)
                for a, t in zip(row, trees):
                    if a:
                        total = total + a * t
                out.append(_simplify(total))
            return out
        g = mixed(self._P.entries, self._push)
        slow, now = g[:r], g[r:]
        fast = [_K(0)] * (n - r)
        for k in range(max(self.index, 1) if n > r else 0):  # v = -(g + N g' + N**2 g'' + ...)
            fast = [_simplify(a - b) for a, b in zip(fast, now)]
            if k + 1 < self.index:
                now = mixed(self._N, [_slope(t, 0) for t in now])
        return slow, fast

    def consistent(self, start, t0=0):
        """What is left of any starting values right after t0: the free part stays, and the rest jumps to what the equations ask for.

        A capacitor with 6 V that is suddenly joined to an empty one of the same size. The charge stays, so both get 3 V:

        >>> LinearDAE([[1, 1], [0, 0]], [[0, 0], [1, -1]]).consistent([6, 0])
        Vector(3, 3)
        """
        old, t0 = Num.precision, Num(t0)
        Num.precision = old + 20
        try:
            w, fast = self._begun(start, t0)
            x = _times(self._Q, w + fast)
        finally:
            Num.precision = old
        size = max(map(abs, x))
        return Vector([_round_to(v, size, old) for v in x])

    def _begun(self, start, t0):
        start = [Num(v) for v in start]
        if len(start) != self.n:
            raise ValueError(f"start must have {self.n} numbers")
        _, fast = self._pushes()
        return _times(self._back, start)[:self.freedom], [Num(_evaluate(t, [t0], {})) for t in fast]

    def solve(self, start=None, t0=0, precision=15):
        """The solution, as a function of t.

        Parameters
        ----------
        start : list, optional
            All values at t0. You can leave it out if nothing is free.
        t0 : number, optional
            Where the solution starts.
        precision : int, optional
            How many digits you want.

        Returns
        -------
        function
            It gives a Vector.

        Raises
        ------
        ValueError
            If the starting values don't obey the equations. `consistent` gives some that do.

        Examples
        --------
        >>> S = LinearDAE([[1, 0], [0, 0]], [[-1, 1], [1, -2]], lambda t: [0, t])
        >>> x = S.solve(S.consistent([1, 0]))
        >>> x(0), x(2)
        (Vector(1, 0.5), Vector(1.10363832351433, 1.55181916175716))
        """
        if start is None and self.freedom:
            raise ValueError(f"{self.freedom} starting value{'s are' if self.freedom > 1 else ' is'} free here, so give start")
        t0, r, old = Num(t0), self.freedom, Num.precision
        Num.precision = precision + 20
        try:
            slow, fast = self._pushes()
            w = []
            if start is not None:
                given = [Num(v) for v in start]
                w, v = self._begun(start, t0)
                fits = _times(self._Q, w + v)
                off = max(abs(a - b) for a, b in zip(fits, given))
                if off > Num("1e-10") * (1 + max(map(abs, given))):
                    raise ValueError(f"these starting values don't obey the equations. The nearest that keep the free part are {', '.join(f'{float(v):.6g}' for v in fits)}: see consistent()")
        finally:
            Num.precision = old
        if r:
            own = [Expr("x", 1 + k) for k in range(r)]
            trees = []
            for row, g in zip(self._J, slow):
                for a, v in zip(row, own):
                    if a:
                        g = g + a * v
                trees.append(g)

            def slopes(*x):
                memo = {}
                out = [_evaluate(tree, list(x), memo) for tree in trees]
                return Vector(out) if r > 1 else out[0]
            slopes._names = ["t"] + [f"w{k}" for k in range(r)]
            way = solve_ode(slopes, t0, w, precision=precision + 3)
        else:
            way = None
        return _LinearSolution(self, way, [_Formula(v, ["t"]) for v in fast], precision)


class _LinearSolution:
    """The solution of a LinearDAE."""

    _names = ("t",)

    def __init__(self, system, way, fast, precision):
        self._system, self._way, self._fast, self._precision = system, way, fast, precision

    def __repr__(self):
        return f"<solution of {self._system!r}>"

    def __call__(self, t):
        way = [] if self._way is None else self._way(t)
        way = list(way) if isinstance(way, (Vector, list)) else [way]
        old = Num.precision
        if not isinstance(t, (Num, int, float, str)):       # derivative() and such
            return Vector(_times(self._system._Q, way + [f(t) for f in self._fast]))
        Num.precision = self._precision + 20
        try:
            x = _times(self._system._Q, way + [Num(f(Num(t))) for f in self._fast])
        finally:
            Num.precision = old
        size = max(map(abs, x))
        return Vector([_round_to(v, max(abs(v), size), self._precision) for v in x])
