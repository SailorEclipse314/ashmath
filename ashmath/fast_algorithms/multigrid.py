"""Multigrid: equations on a fine grid with the help of coarser ones."""

from heapq import heapify, heappop, heappush

from ..core.num import Num
from ..core.precision import _whole_number
from ..numerical_algebra.iterative import _length, _plus, _System, conjugate_gradient, gmres
from ..numerical_algebra.sparse import _as_sparse, _MoreDigits, _numbers, _times, _vector, SparseLU, SparseMatrix

__all__ = ["Multigrid"]


# ---------------------------------------------------------------------------
# Algebraic multigrid (Ruge and Stueben). It doesn't know the grid: which rows
# belong together, it sees from the sizes of the numbers in the matrix.
# ---------------------------------------------------------------------------

def _strong(A, threshold):
    """For each row, the columns that it depends on strongly."""
    out = []
    for i, row in enumerate(A._rows):
        d = row.get(i)
        sizes = {j: -(v / d).real for j, v in row.items() if j != i} if d else {}
        most = max(sizes.values(), default=0)
        if most > 0:
            out.append({j for j, s in sizes.items() if s >= threshold * most})
        else:                                            # all have the sign of the diagonal
            most = max(map(abs, sizes.values()), default=0)
            out.append({j for j, s in sizes.items() if most and abs(s) >= threshold * most})
    return out


def _chosen(strong):
    """The rows that stay on the coarse grid. Each other row depends strongly on at least one of them, if it depends on any."""
    n = len(strong)
    helps = [set() for _ in range(n)]                     # who depends on i
    for i, some in enumerate(strong):
        for j in some:
            helps[j].add(i)
    weight, state = [len(h) for h in helps], [None] * n
    heap = [(-w, i) for i, w in enumerate(weight)]
    heapify(heap)
    while heap:
        w, i = heappop(heap)
        if state[i] is not None or -w != weight[i]:
            continue
        if not weight[i] and strong[i]:                   # nobody needs it
            state[i] = False
            continue
        state[i] = bool(strong[i] or helps[i])            # a row by itself needs no coarse grid
        for j in helps[i]:
            if state[j] is None:
                state[j] = False
                for k in strong[j]:                       # these would be good to have too
                    if state[k] is None:
                        weight[k] += 1
                        heappush(heap, (-weight[k], k))
        for k in strong[i]:
            if state[k] is None:
                weight[k] -= 1
                heappush(heap, (-weight[k], k))
    for i in range(n):
        if not state[i] and strong[i] and not any(state[j] for j in strong[i]):
            state[i] = True
    return state


def _between(A, strong, chosen):
    """The matrix that makes values on the fine grid from those on the coarse one."""
    place, one = {}, 1.0 if A.is_fast else Num(1)
    for i, c in enumerate(chosen):
        if c:
            place[i] = len(place)
    rows = []
    for i, row in enumerate(A._rows):
        if chosen[i]:
            rows.append({place[i]: one})
            continue
        near = {j: row[j] for j in strong[i] if chosen[j]}
        total, some = sum(v for j, v in row.items() if j != i), sum(near.values())
        if not near or not some:
            rows.append({})
            continue
        scale = -total / some / row[i]
        rows.append({place[j]: scale * v for j, v in near.items()})
    return SparseMatrix._make(rows, (len(rows), len(place)), A.is_fast)


class Multigrid:
    """Solves large sparse equations in a time that only grows like their number, with the help of smaller and smaller systems.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix without zeros on its diagonal, such as those of heat, electricity or elastic plates on a grid.
    sweeps : int, optional
        How often each level is smoothed before and after going to the next one.
    cycle : str, optional
        "V" visits each coarser level once, and "W" twice.
    threshold : number, optional
        Between 0 and 1. A row depends strongly on another one if that number has at least this share of the size of the largest in its row.
    smallest : int, optional
        A system with no more rows than this is solved by elimination.

    Raises
    ------
    ValueError
        If the matrix isn't square, or an option makes no sense.
    ZeroDivisionError
        If there is a 0 on the diagonal, or the last system has no solution.

    See Also
    --------
    conjugate_gradient : Needs more and more steps for finer grids without this.
    SchwarzPreconditioner : Parts instead of levels.
    FiniteElements : Uses this for large problems on any shape.
    SparseMatrix.grid_laplacian : A matrix to try it with.

    Notes
    -----
    The method of Gauss and Seidel quickly gets rid of errors that jump from one point to the next, but takes forever for smooth ones. On a coarser grid smooth errors jump. So:
    smooth a little, solve the rest on a coarser grid in the same way, and smooth again.

    This is algebraic multigrid (Ruge and Stüben), which makes the coarser grids from the matrix alone. So the grid can have any shape.

    ``M(r)`` is one cycle, and you can give M to `conjugate_gradient` or `gmres` as precondition=. Matrices whose numbers next to the diagonal have the same sign as those on
    it, or that come from flows with hardly any friction, are hard for it.

    Examples
    --------
    >>> A = SparseMatrix.grid_laplacian(40, 40, fast=True)
    >>> M = Multigrid(A)
    >>> M
    <multigrid with 5 levels: 1600, 800, 206, 53, 14 rows>
    >>> b = [k % 5 for k in range(1600)]
    >>> M.solve(b).steps, conjugate_gradient(A, b, precision=12).steps
    (11, 137)

    With all digits:

    >>> A = SparseMatrix.grid_laplacian(8, 8)
    >>> s = Multigrid(A, smallest=5).solve([1]*64, precision=45)
    >>> norm(A @ s.x - Vector([1]*64)) < Num("1e-43")
    True
    """

    def __init__(self, A, sweeps=1, cycle="V", threshold="0.25", smallest=20):
        A = _as_sparse(A)
        if not A.is_square():
            raise ValueError("this needs a square matrix")
        self.sweeps, smallest = _whole_number(sweeps, "sweeps"), _whole_number(smallest, "smallest")
        if self.sweeps < 1 or smallest < 1:
            raise ValueError("sweeps and smallest must be 1 or more")
        if cycle not in ("V", "W"):
            raise ValueError('cycle must be "V" or "W"')
        threshold = Num(threshold)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if A.is_fast:
            threshold = float(threshold)
        self.A, self.cycle = A, cycle
        self._hermitian = A.is_hermitian()
        self._levels = []                                 # (matrix, diagonal, up, down)
        with _MoreDigits(0 if A.is_fast else 10):
            while A.shape[0] > smallest:
                diagonal = [row.get(i) for i, row in enumerate(A._rows)]
                if not all(diagonal):
                    raise ZeroDivisionError("multigrid needs numbers that aren't 0 on the whole diagonal")
                strong = _strong(A, threshold)
                chosen = _chosen(strong)
                count = sum(chosen)
                if not count or count > 0.9 * len(chosen):          # it doesn't get smaller
                    break
                up = _between(A, strong, chosen)
                down = up.T
                self._levels.append((A, diagonal, up, down))
                A = down @ A @ up
            self._last, self._smallest = SparseLU(A), A

    @property
    def matrices(self):
        """The matrices of all levels, the finest one first."""
        return [level[0] for level in self._levels] + [self._smallest]

    @property
    def complexity(self):
        """How many numbers there are on all levels together, divided by those in A. A cycle takes a few times as long as that many products with A."""
        return Num(sum(A.count for A in self.matrices)) / self.A.count

    def _smooth(self, level, x, b, back):
        A, diagonal, _, _ = self._levels[level]
        rows, zero = A._rows, 0.0 if A.is_fast else Num(0)
        for i in range(len(b) - 1, -1, -1) if back else range(len(b)):
            x[i] = x[i] + (b[i] - sum([v * x[j] for j, v in rows[i].items()], zero)) / diagonal[i]

    def _cycle(self, level, b):
        if level == len(self._levels):
            return self._last._solve(b)
        A, _, up, down = self._levels[level]
        zero = 0.0 if A.is_fast else Num(0)
        x = [zero] * len(b)
        for _ in range(self.sweeps):
            self._smooth(level, x, b, False)
        for _ in range(2 if self.cycle == "W" and level + 1 < len(self._levels) else 1):
            rest = [v - w for v, w in zip(b, _times(A._rows, x, zero))]
            x = _plus(x, 1, _times(up._rows, self._cycle(level + 1, _times(down._rows, rest, zero)), zero))
        for _ in range(self.sweeps):
            self._smooth(level, x, b, True)               # the other way round, so that a cycle is as symmetric as A
        return x

    @property
    def is_fast(self):
        """Does it use ordinary floats?"""
        return self.A.is_fast

    def _eased(self, r):
        if len(r) != self.A.shape[0]:
            raise ValueError("the preconditioner belongs to a matrix of another size")
        return self._cycle(0, r)

    def __call__(self, r):
        """One cycle: about A**-1 r."""
        return _vector(self._cycle(0, _numbers(r, self.A.shape[0], self.A.is_fast, "the vector")), self.A.is_fast)

    def solve(self, b, precision=12, steps=100, alone=False):
        """The solution of A x = b, as an IterativeSolution.

        It stops when b - A x is ``10**-precision`` times as long as b, or after so many steps. Each step is one cycle inside `conjugate_gradient`, or inside `gmres` if A isn't
        Hermitian. With alone=True there are only cycles.

        >>> A = SparseMatrix.diagonals({-1: -1, 0: 2, 1: -1}, 500, fast=True)
        >>> s = Multigrid(A).solve([1]*500, precision=8, alone=True)
        >>> s.converged, s.steps
        (True, 11)
        """
        if not alone:
            return (conjugate_gradient if self._hermitian else gmres)(self.A, b, precondition=self, precision=precision, steps=steps)
        system = _System(self.A, b, None, None, precision, steps)
        with _MoreDigits(0 if system.fast else 10):
            x, rest, goal = system.x, system.b, system.goal * system.size
            sizes = [_length(rest, system.zero)]
            while sizes[-1] > goal and len(sizes) <= system.steps:
                x = _plus(x, 1, self._cycle(0, rest))
                rest = system.rest(x)
                sizes.append(_length(rest, system.zero))
            return system.solution(x, sizes)

    def __repr__(self):
        sizes = [A.shape[0] for A in self.matrices]
        return f"<multigrid with {len(sizes)} level{'s' * (len(sizes) != 1)}: {', '.join(map(str, sizes))} rows>"
