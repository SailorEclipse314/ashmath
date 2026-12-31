"""Matrices that are spread over a cluster."""

from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..linear_algebra.linear_maps import _matrix_of
from ..numerical_algebra.iterative import _dot
from ..numerical_algebra.sparse import _as_sparse, _MoreDigits, _numbers, _times, _vector
from .clusters import Cluster
from .speedups import _cores

__all__ = ["distributed_product", "distributed_conjugate_gradient", "communication_bound"]


def _cluster(x):
    return x if isinstance(x, Cluster) else Cluster(x)


def _ends(n, parts):
    return [n * k // parts for k in range(parts + 1)]


def _blocks(A, rows, columns):
    return [[Matrix([r[c:d] for r in A[a:b]]) for c, d in zip(columns, columns[1:])] for a, b in zip(rows, rows[1:])]


def distributed_product(A, B, cluster, method="cannon"):
    """The product of two matrices on a simulated cluster, where each process has only a block of each.

    Parameters
    ----------
    A, B : Matrix
        The matrices.
    cluster : Cluster or int
        The computer, or how many processes it has. That must be a square number.
    method : str, optional
        * "cannon" moves all blocks one place on after each step. Every process has just one block of each matrix at any time.
        * "summa" sends blocks of A along the rows and blocks of B down the columns.

    Returns
    -------
    (Matrix, ClusterRun)
        The product, and how it went.

    Raises
    ------
    ValueError
        If the sizes don't fit, there are more rows of processes than rows in a matrix, or the number of processes isn't a square.

    See Also
    --------
    communication_bound : The fewest numbers that any method has to send.
    Cluster : For your own programs.

    Notes
    -----
    It begins when the blocks are already where they belong, and ends with a block of the product on each process.

    Examples
    --------
    >>> A = Matrix([[i + j for j in range(6)] for i in range(6)])
    >>> C, run = distributed_product(A, A, 9)
    >>> C == A @ A
    True
    >>> run.messages, run.numbers
    (48, 192)
    >>> distributed_product(A, A, 9, "summa")[1].messages
    36
    """
    A, B, cluster = _matrix_of(A), _matrix_of(B), _cluster(cluster)
    (n, m), (m2, k) = A.shape, B.shape
    if m != m2:
        raise ValueError(f"can't multiply a {n}x{m} matrix by a {m2}x{k} matrix")
    q = next(q for q in range(cluster.processes + 1) if q * q >= cluster.processes)
    if q * q != cluster.processes:
        raise ValueError("this needs a square number of processes, such as 4, 9 or 16")
    if q > min(n, m, k):
        raise ValueError(f"{q} rows of processes are too many for these matrices")
    if method not in ("cannon", "summa"):
        raise ValueError('method must be "cannon" or "summa"')
    a, b = _blocks(A.entries, _ends(n, q), _ends(m, q)), _blocks(B.entries, _ends(m, q), _ends(k, q))

    def times(me, x, y, total):
        yield me.work(2 * x.shape[0] * x.shape[1] * y.shape[1])
        return x @ y if total is None else total + x @ y

    def move(me, block, to, source):
        if to % me.size == me.rank:
            return block
        yield me.send(to, block)
        return (yield me.receive(source))

    def cannon(me):
        i, j = divmod(me.rank, q)
        at = lambda i, j: i % q * q + j % q
        x = yield from move(me, a[i][j], at(i, j - i), at(i, j + i))
        y = yield from move(me, b[i][j], at(i - j, j), at(i + j, j))
        total = yield from times(me, x, y, None)
        for _ in range(q - 1):
            x = yield from move(me, x, at(i, j - 1), at(i, j + 1))
            y = yield from move(me, y, at(i - 1, j), at(i + 1, j))
            total = yield from times(me, x, y, total)
        return total

    def spread(me, value, place, root, name):
        """A broadcast among q processes, where name(place) is a rank."""
        here, k = (place - root) % q, 1
        while k < q:
            if here < k and here + k < q:
                yield me.send(name((place + k) % q), value)
            elif k <= here < 2 * k:
                value = yield me.receive(name((place - k) % q))
            k *= 2
        return value

    def summa(me):
        i, j = divmod(me.rank, q)
        total = None
        for s in range(q):
            x = yield from spread(me, a[i][j] if j == s else None, j, s, lambda c: i * q + c)
            y = yield from spread(me, b[i][j] if i == s else None, i, s, lambda r: r * q + j)
            total = yield from times(me, x, y, total)
        return total
    run = cluster.run(cannon if method == "cannon" else summa)
    rows = []
    for i in range(q):
        some = [block.entries for block in run.answers[i * q:(i + 1) * q]]
        rows += [[v for part in line for v in part] for line in zip(*some)]
    return Matrix(rows), run


def distributed_conjugate_gradient(A, b, cluster, precision=15, steps=None):
    """Solve A x = b on a simulated cluster with the method of conjugate gradients, where each process has some of the rows.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A Hermitian positive definite matrix.
    b : Vector or list
        The right side.
    cluster : Cluster or int
        The computer, or how many processes it has.
    precision : int, optional
        It stops when b - A x is ``10**-precision`` times as long as b. For fast matrices 12 is the most.
    steps : int, optional
        It gives up after so many.

    Returns
    -------
    (Vector, ClusterRun)
        x, and how it went.

    Raises
    ------
    ValueError
        If the matrix isn't positive definite, or there are more processes than rows.
    ArithmeticError
        If it isn't there after all steps.

    See Also
    --------
    conjugate_gradient : The same on one processor.
    split_graph : An order of the rows for which the processes send each other less.
    schwarz_solve : Needs fewer steps.

    Notes
    -----
    Before each product, the processes only send each other the numbers that the rows of the other one need. Twice in each step they have to add something up together, and
    with many processes most of the time goes to that.

    Examples
    --------
    >>> A = SparseMatrix.grid_laplacian(20, 20, fast=True)
    >>> x, run = distributed_conjugate_gradient(A, [1]*400, 4, precision=10)
    >>> norm(A @ x - Vector([1]*400)) < Num("1e-8")
    True
    >>> one = distributed_conjugate_gradient(A, [1]*400, 1, precision=10)[1]
    >>> one.time < run.time
    True

    So messages take too long for such a small problem. On a computer with quick messages four processes do help:

    >>> quick = Cluster(4, latency=20, per_number=1)
    >>> round(one.time/distributed_conjugate_gradient(A, [1]*400, quick, precision=10)[1].time, 1)
    3.5
    """
    A, cluster = _as_sparse(A), _cluster(cluster)
    n, fast, p = A.shape[0], A.is_fast, cluster.processes
    if not A.is_square():
        raise ValueError("this needs a square matrix")
    if p > n:
        raise ValueError(f"{p} processes are too many for {n} rows")
    b, zero = _numbers(b, n, fast), 0.0 if fast else Num(0)
    goal = 10.0 ** -min(precision, 12) if fast else Num(10) ** -precision
    steps = 10 * n + 100 if steps is None else steps
    ends = _ends(n, p)
    owner = [r for r in range(p) for _ in range(ends[r], ends[r + 1])]
    needs = [{} for _ in range(p)]                       # needs[r][s]: the places of s that r's rows use
    for r in range(p):
        for j in sorted({j for i in range(ends[r], ends[r + 1]) for j in A._rows[i]}):
            if owner[j] != r:
                needs[r].setdefault(owner[j], []).append(j)

    def program(me):
        r, low, high = me.rank, ends[me.rank], ends[me.rank + 1]
        rows, size = A._rows[low:high], high - low
        count = sum(map(len, rows))

        def total(x, y):
            yield me.work(2 * size)
            return (yield from me.all_reduce(_dot(x, y, zero)))
        x, rest = [zero] * size, b[low:high]
        way = rest
        whole = first = (yield from total(rest, rest)).real
        done = 0
        while whole > goal * goal * first:
            if done == steps:
                return None
            for s in range(p):
                if r in needs[s]:
                    yield me.send(s, [way[j - low] for j in needs[s][r]])
            known = {low + k: v for k, v in enumerate(way)}
            for s, places in needs[r].items():
                known.update(zip(places, (yield me.receive(s))))
            q = _times(rows, known, zero)
            yield me.work(2 * count)
            bend = (yield from total(way, q)).real
            if bend <= 0:
                raise ValueError("the matrix isn't positive definite")
            k = whole / bend
            x = [u + k * v for u, v in zip(x, way)]
            rest = [u - k * v for u, v in zip(rest, q)]
            old, whole = whole, (yield from total(rest, rest)).real
            k = whole / old
            way = [u + k * v for u, v in zip(rest, way)]
            yield me.work(6 * size)
            done += 1
        return x
    with _MoreDigits(0 if fast else 10):
        run = cluster.run(program)
    if any(x is None for x in run.answers):
        raise ArithmeticError(f"it isn't there after {steps} steps")
    return _vector([v for x in run.answers for v in x], fast), run


def communication_bound(n, processes, memory=None):
    """How many numbers at least one process must send or receive to multiply two n x n matrices, whatever the method.

    Parameters
    ----------
    n : int
        The size of the matrices.
    processes : int
        How many processes share the work equally.
    memory : int, optional
        How many numbers fit into the memory of each. Without it, as many as you like.

    Returns
    -------
    Num
        A lower bound.

    Raises
    ------
    ValueError
        If n, processes or memory isn't a whole number above 0.

    See Also
    --------
    distributed_product : Two methods.

    Notes
    -----
    It is for methods that do all ``n**3`` products, not for those like Strassen's. With endless memory it is ``3*n**2/p**(2/3) - 3*n**2/p`` for p processes, and with memory for M
    numbers at least ``n**3/(p*sqrt(8*M)) - M`` (Irony, Toledo and Tiskin). It counts from when each process has its share of all three matrices.

    Examples
    --------
    >>> communication_bound(1000, 64)
    140625
    >>> A = Matrix([[i*j % 7 for j in range(16)] for i in range(16)])
    >>> run = distributed_product(A, A, 64)[1]
    >>> communication_bound(16, 64), max(sum(k for (a, b), (_, k) in run.traffic.items() if r in (a, b)) for r in range(64))
    (36, 128)
    """
    n, p = _cores(n), _cores(processes)
    least = 3 * Num(n) ** 2 * (Num(p) ** (Num(-2) / 3) - Num(1) / p)
    if memory is not None:
        m = _cores(memory)
        least = max(least, Num(n) ** 3 / (p * sqrt(8 * Num(m))) - m)
    whole = round(least)
    return Num(whole) if abs(least - whole) < Num(10) ** (10 - Num.precision) * (1 + abs(least)) else least
