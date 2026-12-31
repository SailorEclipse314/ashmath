"""Large systems of equations that are split into parts, one for each processor."""

from heapq import heapify, heappop, heappush

from ..core.matrix import Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..graph_theory.graphs import Graph
from ..numerical_algebra.iterative import conjugate_gradient, gmres
from ..numerical_algebra.sparse import _as_sparse, _MoreDigits, _numbers, _times, _vector, SparseLU, SparseMatrix
from ..parallel_computing.many_cores import parallel_map

__all__ = ["split_graph", "GraphSplit", "SchwarzPreconditioner", "schwarz_solve", "schur_solve"]


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def _near(A):
    """For each row of a sparse matrix, the others that it has something to do with."""
    near = [set(row) | set(column) for row, column in zip(A._rows, A.T._rows)]
    for i, some in enumerate(near):
        some.discard(i)
    return near


def _by_distance(near, inside):
    """The places inside in the order of their distance from an end."""
    order, left = [], set(inside)

    def walk(start):
        seen, line = {start}, [start]
        for i in line:
            for j in sorted(near[i] & left - seen):
                seen.add(j)
                line.append(j)
        return line
    while left:
        start = min(left)
        for _ in range(3):                               # the last one is far out
            start = walk(start)[-1]
        line = walk(start)
        order += line
        left -= set(line)
    return order


def _halves(near, inside, want):
    """Two halves of the places inside, the first with about want of them and few edges in between (Fiduccia and Mattheyses' method)."""
    order = _by_distance(near, inside)
    one, inside = set(order[:want]), set(order)
    room = max(1, len(order) // 50)
    for _ in range(10):
        gain = {i: sum(1 if (j in one) != (i in one) else -1 for j in near[i] if j in inside) for i in order}
        heaps = [[(-gain[i], i) for i in order if (i in one) == side] for side in (True, False)]
        for heap in heaps:
            heapify(heap)
        moved, fixed, total, best = [], set(), 0, (0, -abs(len(one) - want), 0)
        while len(moved) < len(order):
            choices = []
            for side, heap in enumerate(heaps):          # 0 takes one out of the first half
                while heap and (heap[0][1] in fixed or -heap[0][0] != gain[heap[0][1]] or (heap[0][1] in one) != (side == 0)):
                    heappop(heap)
                size = len(one) + (1 if side else -1)
                if heap and (abs(size - want) <= room or abs(size - want) < abs(len(one) - want)) and 0 < size < len(order):
                    choices.append((heap[0][0], abs(size - want), side))
            if not choices or len(moved) - best[2] > 100 + len(order) // 20:
                break
            side = min(choices)[2]
            _, i = heappop(heaps[side])
            fixed.add(i)
            total += gain[i]
            one ^= {i}
            for j in near[i]:
                if j in inside and j not in fixed:
                    gain[j] += -2 if (j in one) == (i in one) else 2
                    heappush(heaps[0 if j in one else 1], (-gain[j], j))
            moved.append(i)
            off = abs(len(one) - want)
            if off <= max(len(order) // 50, -best[1]):
                best = max(best, (total, -off, len(moved)), key=lambda b: (b[0], b[1], -b[2]))
        for i in moved[best[2]:]:
            one ^= {i}
        if best[0] <= 0:
            break
    return [i for i in order if i in one], [i for i in order if i not in one]


def _split(near, parts):
    found, todo = [], [(list(range(len(near))), parts)]
    while todo:
        inside, k = todo.pop()
        if k == 1:
            found.append(sorted(inside))
            continue
        a = k // 2
        want = min(max(round(len(inside) * a / k), a), len(inside) - (k - a))
        one, two = _halves(near, inside, want)
        while len(one) < a:
            one.append(two.pop())
        while len(two) < k - a:
            two.append(one.pop())
        todo += [(two, k - a), (one, a)]
    return found


class GraphSplit:
    """A graph or a sparse matrix that is split into parts. `split_graph` makes it.

    Parameters
    ----------
    parts : list of list
        The vertices of each part, or the rows.
    cut : list of (vertex, vertex)
        The edges between different parts.

    See Also
    --------
    split_graph : Finds good ones.
    schwarz_solve, schur_solve : Use them.

    Examples
    --------
    >>> s = split_graph(Graph.path(6), 2)
    >>> s
    <2 parts with 3 to 3 vertices, 1 edge between them>
    >>> sorted(s.parts), s.cut
    ([[1, 2, 3], [4, 5, 6]], [(3, 4)])
    """

    def __init__(self, parts, cut):
        self.parts, self.cut = parts, cut

    @property
    def sizes(self):
        """How many are in each part."""
        return [len(part) for part in self.parts]

    @property
    def balance(self):
        """The largest part divided by the average, 1 at best."""
        return Num(max(self.sizes)) * len(self.parts) / sum(self.sizes)

    def order(self):
        """All vertices or rows, one part after the other. For a matrix A, ``A.permuted(s.order())`` has a block for each part."""
        return [i for part in self.parts for i in part]

    def __repr__(self):
        n = len(self.cut)
        return f"<{len(self.parts)} parts with {min(self.sizes)} to {max(self.sizes)} vertices, {n} edge{'s' * (n != 1)} between them>"


def split_graph(graph, parts):
    """Split a graph or a sparse matrix into parts of about the same size, with few edges between them.

    Parameters
    ----------
    graph : Graph, SparseMatrix, Matrix or list
        For a matrix, two rows i and j have an edge if A[i, j] or A[j, i] isn't 0.
    parts : int
        How many.

    Returns
    -------
    GraphSplit
        With .parts and .cut.

    Raises
    ------
    ValueError
        If there are more parts than vertices.

    See Also
    --------
    schwarz_solve : Solves equations with the parts.
    distributed_conjugate_gradient : Sends less when the rows are in a good order.
    Graph.components : The pieces that have no edges between them anyway.

    Notes
    -----
    If each processor has one part, the edges in between are what they have to tell each other. The best split is hard to find (NP-hard), so this one is only good: it cuts in
    halves again and again by the distance from an end, and then moves single vertices as long as that helps (Fiduccia and Mattheyses).

    Examples
    --------
    >>> split_graph(Graph.grid(8, 8), 4)
    <4 parts with 16 to 16 vertices, 16 edges between them>
    >>> split_graph(SparseMatrix.grid_laplacian(30, 10), 3)
    <3 parts with 100 to 100 vertices, 20 edges between them>
    """
    parts = _whole_number(parts, "parts")
    if isinstance(graph, Graph):
        names = list(graph)
        place = {a: k for k, a in enumerate(names)}
        near = [{place[b] for b in graph.neighbors(a)} - {place[a]} for a in names]
    else:
        A = _as_sparse(graph)
        if not A.is_square():
            raise ValueError("this needs a square matrix")
        names, near = range(A.shape[0]), _near(A)
    if not 1 <= parts <= len(near):
        raise ValueError(f"parts must be from 1 to {len(near)}")
    found = _split(near, parts)
    return GraphSplit([[names[i] for i in part] for part in found], [(names[i], names[j]) for i, j in _cut(near, found)])


def _cut(near, parts):
    of = {i: k for k, part in enumerate(parts) for i in part}
    return [(i, j) for i in range(len(near)) for j in sorted(near[i]) if i < j and of[i] != of[j]]


def _parts_of(A, parts):
    """parts as lists of rows, from a number, a GraphSplit or lists."""
    n = A.shape[0]
    if isinstance(parts, (int, Num)):
        parts = split_graph(A, min(_whole_number(parts, "parts"), n))
    parts = [list(part) for part in (parts.parts if isinstance(parts, GraphSplit) else parts)]
    if sorted(i for part in parts for i in part) != list(range(n)) or not all(parts):
        raise ValueError("each row must be in exactly one part, and no part may be empty")
    return parts


def _piece(A, rows, columns):
    """The matrix of these rows and columns."""
    place = {j: k for k, j in enumerate(columns)}
    return SparseMatrix._make([{place[j]: v for j, v in A._rows[i].items() if j in place} for i in rows], (len(rows), len(columns)), A.is_fast)


# ---------------------------------------------------------------------------
# Parts that overlap
# ---------------------------------------------------------------------------

class SchwarzPreconditioner:
    """A quick, rough way to solve A x = b: each part is solved by itself, and the answers are added up (the additive Schwarz method).

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.
    parts : int, GraphSplit or list of lists, optional
        How many parts, or which rows are in each.
    overlap : int, optional
        How many rows of neighbors each part gets around it.
    coarse : bool, optional
        Also solve a tiny system with one unknown for each part before and after the parts, which carries news from one end to the other at once.

    Raises
    ------
    ZeroDivisionError
        If a part has no solution by itself.
    ValueError
        If the matrix isn't square, or the parts don't fit.

    See Also
    --------
    schwarz_solve : Uses it.
    preconditioner : Other kinds.
    Multigrid : With many levels instead of two.

    Notes
    -----
    Give it to `conjugate_gradient` or `gmres` as precondition=. Without the coarse system, more parts need more steps.

    Examples
    --------
    >>> A = SparseMatrix.grid_laplacian(24, 24, fast=True)
    >>> b = [1]*576
    >>> P = SchwarzPreconditioner(A, 9, overlap=2)
    >>> P
    <Schwarz preconditioner with 9 parts of 100 to 138 rows>
    >>> conjugate_gradient(A, b).steps, conjugate_gradient(A, b, precondition=P).steps
    (53, 32)
    """

    def __init__(self, A, parts=4, overlap=1, coarse=True):
        self.A = A = _as_sparse(A)
        if not A.is_square():
            raise ValueError("this needs a square matrix")
        overlap = _whole_number(overlap, "overlap")
        if overlap < 0:
            raise ValueError("overlap must be 0 or more")
        parts, near = _parts_of(A, parts), _near(A)
        self.parts = []
        for part in parts:
            inside, edge = set(part), set(part)
            for _ in range(overlap):
                edge = {j for i in edge for j in near[i]} - inside
                inside |= edge
            self.parts.append(sorted(inside))
        self._factors = [SparseLU(_piece(A, part, part)) for part in self.parts]
        self._coarse = None
        if coarse and len(parts) > 1:                    # one unknown for each part: a bump that is 1 inside it, and less where others overlap it
            often = [0] * A.shape[0]
            for part in self.parts:
                for i in part:
                    often[i] += 1
            one = 1.0 if A.is_fast else Num(1)
            self._down = SparseMatrix._make([{i: one / often[i] for i in part} for part in self.parts], (len(parts), A.shape[0]), A.is_fast)
            self._up = self._down.T
            self._coarse = SparseLU(self._down @ A @ self._up)

    def _parts_alone(self, r):
        out = [0.0 if self.A.is_fast else Num(0)] * len(r)
        for part, factor in zip(self.parts, self._factors):
            for i, v in zip(part, factor._solve([r[i] for i in part])):
                out[i] = out[i] + v
        return out

    def _solve(self, r):
        if not self._coarse:
            return self._parts_alone(r)
        zero = 0.0 if self.A.is_fast else Num(0)

        def roughly(r):
            return _times(self._up._rows, self._coarse._solve(_times(self._down._rows, r, zero)), zero)

        def less(r, x):                                  # r - A x
            return [v - w for v, w in zip(r, _times(self.A._rows, x, zero))]
        first = roughly(r)                               # the rough solution, the parts, and the rough one again, so that it stays symmetric
        rest = less(r, first)
        parts = self._parts_alone(rest)
        return [a + b + c for a, b, c in zip(first, parts, roughly(less(rest, parts)))]

    def __call__(self, r):
        return _vector(self._solve(_numbers(r, self.A.shape[0], self.A.is_fast, "the vector")), self.A.is_fast)

    def __repr__(self):
        sizes = [len(part) for part in self.parts]
        return f"<Schwarz preconditioner with {len(sizes)} parts of {min(sizes)} to {max(sizes)} rows>"


def schwarz_solve(A, b, parts=4, overlap=1, coarse=True, precision=15, steps=None):
    """Solve A x = b by solving parts of it again and again, until they fit together.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.
    b : Vector or list
        The right side.
    parts, overlap, coarse : optional
        As in `SchwarzPreconditioner`.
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

    See Also
    --------
    schur_solve : In one go.
    SchwarzPreconditioner : What it uses in each step.

    Notes
    -----
    It is `conjugate_gradient` with a `SchwarzPreconditioner`, or `gmres` if A isn't Hermitian. In each step the parts don't need to know anything from each other, so each can
    be on a different computer. This goes back to a proof by Hermann Schwarz from 1870.

    Examples
    --------
    >>> A = SparseMatrix.grid_laplacian(20, 20, fast=True)
    >>> s = schwarz_solve(A, [1]*400, parts=4, overlap=2)
    >>> s.converged, s.steps < 25
    (True, True)
    """
    A = _as_sparse(A)
    P = SchwarzPreconditioner(A, parts, overlap, coarse)
    if A.is_fast:
        precision = min(precision, 12)
    if A.is_hermitian():
        return conjugate_gradient(A, b, precondition=P, precision=precision, steps=steps)
    return gmres(A, b, precondition=P, precision=precision, steps=steps)


# ---------------------------------------------------------------------------
# Parts that only meet at their borders
# ---------------------------------------------------------------------------

def _condensed(inner, right, left, b, digits):
    """What a part leaves for its border: (left inner^-1 right, left inner^-1 b)."""
    old, Num.precision = Num.precision, digits
    try:
        factor, zero = SparseLU(inner), 0.0 if inner.is_fast else Num(0)
        used = sorted({j for row in right._rows for j in row})
        columns, n = right.T._rows, inner.shape[0]
        out = {}
        for j in used:
            x = factor._solve([columns[j].get(i, zero) for i in range(n)])
            for i, row in enumerate(left._rows):
                if row:
                    out[i, j] = sum([v * x[k] for k, v in row.items()], zero)
        x = factor._solve(b)
        return out, {i: sum([v * x[k] for k, v in row.items()], zero) for i, row in enumerate(left._rows) if row}
    finally:
        Num.precision = old


def _inside(inner, right, b, border, digits):
    """The solution inside a part, when its border is known."""
    old, Num.precision = Num.precision, digits
    try:
        return SparseLU(inner)._solve([v - sum([w * border[j] for j, w in row.items()], v * 0) for v, row in zip(b, right._rows)])
    finally:
        Num.precision = old


def schur_solve(A, b, parts=4):
    """Solve A x = b in one go, in parts that only meet at a border, on all cores.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.
    b : Vector or list
        The right side.
    parts : int, GraphSplit or list of lists, optional
        How many parts, or which rows are in each.

    Returns
    -------
    Vector
        x.

    Raises
    ------
    ZeroDivisionError
        If A has no inverse, or a part of it hasn't.
    ValueError
        If the sizes don't fit.

    See Also
    --------
    schwarz_solve : Step by step.
    SparseMatrix.solve : Without parts.

    Notes
    -----
    A few rows along the cuts become the border. Without them, the parts have nothing to do with each other, so each can be eliminated by itself, on a core of its own. What is
    left is a small full system for the border, the Schur complement. When that is solved, each part finds the rest by itself.

    Examples
    --------
    >>> A = SparseMatrix.grid_laplacian(12, 12)
    >>> x = schur_solve(A, [1]*144, parts=4)
    >>> norm(A @ x - Vector([1]*144)) < Num("1e-45")
    True
    """
    A = _as_sparse(A)
    if not A.is_square():
        raise ValueError(f"this needs a square matrix, not {A.shape[0]}x{A.shape[1]}")
    n, fast = A.shape[0], A.is_fast
    b, near, parts = _numbers(b, n, fast), _near(A), _parts_of(A, parts)
    meets = {}
    for i, j in _cut(near, parts):
        meets.setdefault(i, set()).add(j)
        meets.setdefault(j, set()).add(i)
    border = []
    heap = [(-len(some), i) for i, some in meets.items()]
    heapify(heap)
    while heap:                                          # those with the most cut edges first, until no cut edge is left
        size, i = heappop(heap)
        if not meets[i]:
            continue
        if -size != len(meets[i]):
            heappush(heap, (-len(meets[i]), i))
            continue
        border.append(i)
        for j in meets[i]:
            meets[j].discard(i)
        meets[i] = set()
    border.sort()
    on = set(border)
    parts = [[i for i in part if i not in on] for part in parts]
    parts = [part for part in parts if part]
    with _MoreDigits(0 if fast else 10):
        digits = Num.precision
        inner = [_piece(A, part, part) for part in parts]
        right = [_piece(A, part, border) if border else SparseMatrix._make([{} for _ in part], (len(part), 1), fast) for part in parts]
        left = [_piece(A, border, part) if border else SparseMatrix._make([], (0, len(part)), fast) for part in parts]
        bs, all_digits = [[b[i] for i in part] for part in parts], [digits] * len(parts)
        x = [None] * n
        found = []
        if border:
            rest = [[A._rows[i].get(j, 0.0 if fast else Num(0)) for j in border] for i in border]
            goal = [b[i] for i in border]
            for matrix, vector in parallel_map(_condensed, inner, right, left, bs, all_digits):
                for (i, j), v in matrix.items():
                    rest[i][j] = rest[i][j] - v
                for i, v in vector.items():
                    goal[i] = goal[i] - v
            found = SparseLU(SparseMatrix(Matrix(rest, fast=fast)))._solve(goal)
            for i, v in zip(border, found):
                x[i] = v
        for part, values in zip(parts, parallel_map(_inside, inner, right, bs, [found] * len(parts), all_digits)):
            for i, v in zip(part, values):
                x[i] = v
    return _vector(x, fast)
