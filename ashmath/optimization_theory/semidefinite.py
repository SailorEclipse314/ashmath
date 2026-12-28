"""Programs whose unknown is a matrix without negative eigenvalues."""

from ..core.matrix import inverse, Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.vector import Vector

__all__ = ["semidefinite_program", "SemidefiniteSolution", "lovasz_number"]


class SemidefiniteSolution:
    """The answer of a semidefinite program.

    Parameters
    ----------
    X : Matrix
        The best matrix.
    y : Vector
        The prices: how fast the lowest value changes with each number in b.
    S : Matrix
        C minus the sum of the y[i]*A[i]. It has no negative eigenvalues either, and X @ S is 0.
    value : Num
        The lowest value.
    gap : Num
        How far value can still be above the true one: the difference to the value of the dual program.

    See Also
    --------
    semidefinite_program : Gives it.

    Examples
    --------
    >>> s = semidefinite_program([[2, 1], [1, 2]], [[[1, 0], [0, 1]]], [1])
    >>> s
    <lowest value 1>
    >>> s.X, s.gap < Num("1e-14")
    (Matrix([[ 0.5, -0.5],
            [-0.5,  0.5]]), True)
    """

    def __init__(self, X, y, S, value, gap):
        self.X, self.y, self.S, self.value, self.gap = X, y, S, value, gap

    def __repr__(self):
        return f"<lowest value {self.value}>"


# ---------------------------------------------------------------------------
# An interior point method. X S = 0 holds for the answer. Instead it solves X S = mu, with Newton's method, and makes mu smaller and
# smaller. X and S always keep positive eigenvalues.
# ---------------------------------------------------------------------------

def _inner(A, B):
    """The sum of the products of the entries."""
    return sum([a * b for r, s in zip(A, B) for a, b in zip(r, s) if a and b], Num(0))


def _times(A, B):
    return (Matrix(A) @ Matrix(B)).entries


def _positive(A):
    """Are all eigenvalues above 0? By elimination."""
    A, n = [list(r) for r in A], len(A)
    for k in range(n):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            if f:
                for j in range(k + 1, n):
                    A[i][j] = A[i][j] - f * A[k][j]
    return True


def _moved(A, t, D):
    return [[a + t * d for a, d in zip(r, s)] for r, s in zip(A, D)]


def _far(A, D):
    """How far A can go along D, 1 at most, and still be positive with some room."""
    t = Num(1)
    for _ in range(200):
        if _positive(_moved(A, t / Num("0.95"), D)):
            return t
        t *= Num("0.8")
    return Num(0)


def semidefinite_program(C, A, b, precision=15):
    """Make the sum of C[i][j]*X[i][j] as small as possible, for matrices X without negative eigenvalues.

    Parameters
    ----------
    C : Matrix or list of list
        The goal, a symmetric real matrix.
    A : list of Matrix
        The conditions: the sum of the products of the entries of A[k] and X must be b[k].
    b : list of number
        The right sides, one for each A[k].
    precision : int, optional
        How many significant digits you want.

    Returns
    -------
    SemidefiniteSolution
        With .X, .value, the prices .y, and the .gap that bounds the error.

    Raises
    ------
    ValueError
        If the matrices aren't symmetric, or the sizes don't fit.
    ArithmeticError
        If it doesn't settle. Then there may be no answer, or no X with only positive eigenvalues.

    See Also
    --------
    linear_program : The same with numbers in place of matrices.
    lovasz_number : An example, for graphs.

    Notes
    -----
    To make something large, give -C. A condition with <= needs one more row and column in all matrices, for the room that is left.

    The dual program makes the sum of b[k]*y[k] large, where C minus the sum of y[k]*A[k] has no negative eigenvalues. Every such y proves
    a lower bound, and at the end both values meet.

    Examples
    --------
    The lowest eigenvalue of a matrix, as the X with trace 1:

    >>> s = semidefinite_program([[4, 1], [1, 4]], [Matrix.identity(2)], [1])
    >>> s.value, s.y
    (Num('3'), Vector(3))

    How many edges of a pentagon can one cut at most? This gives a bound of 4.5225 for the 4 that are possible:

    >>> n = 5
    >>> L = Graph.cycle(n).laplacian_matrix()
    >>> corners = [Matrix([[int(i == j == k) for j in range(n)] for i in range(n)]) for k in range(n)]
    >>> -semidefinite_program(-L/4, corners, [1]*n).value
    Num('4.52254248593737')
    """
    def read(M):
        rows = [[Num(v) for v in row] for row in getattr(M, "entries", M)]
        if any(len(row) != len(rows) for row in rows) or \
                any(not rows[i][j].is_real() or rows[i][j] != rows[j][i] for i in range(len(rows)) for j in range(i + 1)):
            raise ValueError("the matrices must be real and symmetric")
        return rows
    C, A, b = read(C), [read(M) for M in A], [Num(v) for v in b]
    n, m = len(C), len(A)
    if len(b) != m or not m or any(len(M) != n for M in A):
        raise ValueError("there must be a number in b for each matrix in A, and all must be as large as C")
    p, old = _whole_number(precision, "precision"), Num.precision
    try:
        Num.precision = 2 * p + 15
        size = max([abs(v) for M in A + [C] for r in M for v in r] + [abs(v) for v in b] + [Num(1)])
        lowest = max([1 + abs(v) for v in b]) * n
        X = [[lowest if i == j else Num(0) for j in range(n)] for i in range(n)]
        S = [[size * n if i == j else Num(0) for j in range(n)] for i in range(n)]
        y, goal = [Num(0)] * m, Num(10) ** -(p + 3)
        for _ in range(60 + 5 * p):
            sums = [[sum([y[k] * A[k][i][j] for k in range(m) if A[k][i][j]], Num(0)) for j in range(n)] for i in range(n)]
            Rd = [[C[i][j] - S[i][j] - sums[i][j] for j in range(n)] for i in range(n)]
            rp = [v - _inner(M, X) for v, M in zip(b, A)]
            value, bound = _inner(C, X), sum((u * v for u, v in zip(b, y)), Num(0))
            gap = _inner(X, S)
            wide = max(abs(value), Num(1))
            if gap <= goal * wide and max(map(abs, rp)) <= goal * size and max(abs(v) for r in Rd for v in r) <= goal * size:
                def show(rows):
                    top = max([abs(v) for r in rows for v in r] + [Num(1)])
                    return Matrix([[_round_to(v, top, p) for v in r] for r in rows])
                # X is right to about the root of the gap if there are several answers nearby, so its last digits are for show
                return SemidefiniteSolution(show(X), Vector([_round_to(v, max(map(abs, y)) + 1, p) for v in y]), show(S),
                                            _round_to(value, wide, p), abs(value - bound))
            if max(abs(v) for r in X for v in r) > Num(10) ** 25 * lowest or max(abs(v) for r in S for v in r) > Num(10) ** 25 * size:
                break
            try:
                T = inverse(Matrix(S)).entries
            except ZeroDivisionError:
                break
            XR = _times(_times(X, Rd), T)
            half = [_times(_times(X, M), T) for M in A]
            W = Matrix([[_inner(A[i], half[k]) for k in range(m)] for i in range(m)])
            mu = gap / n

            def step(sigma):
                R = [[sigma * mu * T[i][j] - X[i][j] - XR[i][j] for j in range(n)] for i in range(n)]
                dy = list(solve(W, Vector([r - _inner(M, R) for r, M in zip(rp, A)])))
                dS = [[Rd[i][j] - sum([dy[k] * A[k][i][j] for k in range(m) if A[k][i][j]], Num(0)) for j in range(n)] for i in range(n)]
                dX = [[R[i][j] + sum([dy[k] * half[k][i][j] for k in range(m)], Num(0)) for j in range(n)] for i in range(n)]
                dX = [[(dX[i][j] + dX[j][i]) / 2 for j in range(n)] for i in range(n)]
                return dX, dy, dS, _far(X, dX), _far(S, dS)
            try:
                dX, dy, dS, a, c = step(Num(0))        # how much would help? then the real step
                left = _inner(_moved(X, a, dX), _moved(S, c, dS)) / gap
                dX, dy, dS, a, c = step(max(min(left ** 3, Num("0.8")), Num("1e-8")))
            except ZeroDivisionError:
                raise ArithmeticError("two conditions say the same or contradict each other") from None
            if max(a, c) < Num("1e-12"):
                break
            X, S, y = _moved(X, a, dX), _moved(S, c, dS), [u + c * v for u, v in zip(y, dy)]
        raise ArithmeticError("it didn't settle. Perhaps no X satisfies the conditions, the goal has no limit, or no X has only positive eigenvalues")
    finally:
        Num.precision = old


def lovasz_number(graph, precision=15):
    """The Lovász number of a graph, which lies between the size of the largest independent set and the colors of the complement.

    Parameters
    ----------
    graph : Graph
        A graph without loops.
    precision : int, optional
        How many significant digits you want.

    Returns
    -------
    Num
        The number.

    Raises
    ------
    ArithmeticError
        If the digits don't settle.

    See Also
    --------
    Graph.independence_number : At most this. It is much harder to find.
    semidefinite_program : How it is found.

    Notes
    -----
    It also limits how much one can say without mistakes over a channel that mixes up neighbors.

    Examples
    --------
    >>> lovasz_number(Graph.cycle(5))
    Num('2.23606797749979')
    >>> sqrt(5)
    Num('2.2360679774997896964091736687312762354406183596115')
    """
    names = list(graph.vertices)
    n, place = len(names), {v: k for k, v in enumerate(names)}
    if not n:
        return Num(0)
    conditions, b = [Matrix.identity(n)], [1]
    for i, j in {tuple(sorted((place[e[0]], place[e[1]]))) for e in graph.edges()}:
        if i == j:
            raise ValueError("the graph must not have loops")
        conditions.append(Matrix([[int((r, c) in ((i, j), (j, i))) for c in range(n)] for r in range(n)]))
        b.append(0)
    return -semidefinite_program(Matrix([[-1] * n] * n), conditions, b, precision).value
