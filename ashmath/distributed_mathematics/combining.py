"""Putting many things together on all cores: totals, running totals and random averages."""

import time

from ..core.float_functions import fsum, sqrt
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.randomness import Random
from ..monte_carlo.averages import MonteCarloEstimate
from ..parallel_computing.many_cores import _spread_out
from ..stochastic_processes.chances import _randomness

__all__ = ["parallel_reduce", "parallel_scan", "parallel_monte_carlo"]


class _Folded:
    """What a process does: the total of a piece."""

    def __init__(self, operation):
        self.operation = operation

    def __call__(self, piece):
        total = piece[0]
        for x in piece[1:]:
            total = self.operation(total, x)
        return total


class _Running:
    """All running totals of a piece, after a total from before."""

    def __init__(self, operation):
        self.operation = operation

    def __call__(self, piece):
        before, items = piece
        out = []
        for x in items:
            before = x if before is _Nothing else self.operation(before, x)
            out.append(before)
        return out


class _Nothing:
    """There is nothing before the first piece."""


def _cut(items, most=64):
    size = max(1, -(-len(items) // most))
    return [items[k:k + size] for k in range(0, len(items), size)]


def _on_pieces(work, pieces):
    """work for each piece. The first is done here, to see how long they take."""
    start = time.perf_counter()
    first = work(pieces[0])
    seconds = (time.perf_counter() - start) * (len(pieces) - 1)
    return [first] + (list(_spread_out(work, pieces[1:], seconds, 4)) if len(pieces) > 1 else [])


def parallel_reduce(operation, items):
    """All things of a list put together by an operation, on all cores.

    Parameters
    ----------
    operation : function
        It takes two things and puts them together. It must not matter where the brackets go: ``(a*b)*c`` is the same as ``a*(b*c)``. The order does stay.
    items : list
        Numbers, matrices, permutations, sets, or anything else.

    Returns
    -------
    any
        The total.

    Raises
    ------
    ValueError
        If the list is empty.

    See Also
    --------
    parallel_scan : All totals on the way too.
    parallel_sum : The sum of f(k), which is quicker for sums.
    parallel_map : A function of each one.

    Notes
    -----
    Each core puts together a piece of the list, and then the pieces are put together. The pieces don't depend on the number of cores, so rounding doesn't either. As with
    `parallel_map`, short work is just done on one core.

    Examples
    --------
    >>> parallel_reduce(lcm, range(1, 41))
    5342931457063200
    >>> parallel_reduce(lambda A, B: A @ B, [Matrix([[1, k], [0, 1]]) for k in range(101)])
    Matrix([[1, 5050],
            [0,    1]])
    """
    if not callable(operation):
        raise TypeError("parallel_reduce needs a function of two things")
    items = list(items)
    if not items:
        raise ValueError("there is nothing to put together")
    work = _Folded(operation)
    return work(_on_pieces(work, _cut(items)))


def parallel_scan(operation, items):
    """All running totals of a list under an operation, on all cores (the prefix sums).

    Parameters
    ----------
    operation : function
        It takes two things and puts them together, as in `parallel_reduce`.
    items : list
        The things.

    Returns
    -------
    list
        The first one, the first two put together, the first three, and so on.

    Raises
    ------
    TypeError
        If operation isn't a function.

    See Also
    --------
    parallel_reduce : Only the last one.

    Notes
    -----
    It looks as if each total had to wait for the one before. But the totals of the pieces can be found first, all at once, and then every piece can start with the total
    of those before it. That is nearly twice the work, so it only helps with more than two cores and an operation that takes long.

    Examples
    --------
    >>> parallel_scan(lambda a, b: a + b, [3, 1, 4, 1, 5])
    [3, 4, 8, 9, 14]
    >>> parallel_scan(max, [3, 1, 4, 1, 5])
    [3, 3, 4, 4, 5]
    """
    if not callable(operation):
        raise TypeError("parallel_scan needs a function of two things")
    items = list(items)
    if not items:
        return []
    pieces, running = _cut(items), _Running(operation)
    start = time.perf_counter()
    first = running((_Nothing, pieces[0]))
    seconds = (time.perf_counter() - start) * (len(pieces) - 1)
    if seconds < 0.2:                                    # one after the other, with half the steps
        return running((_Nothing, items))
    totals = [first[-1]] + list(_spread_out(_Folded(operation), pieces[1:-1], seconds, 3))
    starts = running((_Nothing, totals))
    rest = _spread_out(running, list(zip(starts, pieces[1:])), seconds, 3)
    return first + [x for part in rest for x in part]


class _RandomPiece:
    """The sum and the sum of squares of some random values."""

    def __init__(self, f, seed):
        self.f, self.seed = f, seed

    def __call__(self, piece):
        k, count = piece
        rng = Random(f"{self.seed}/{k}")            # each piece has its own random numbers
        values = [float(self.f(rng)) for _ in range(count)]
        mean = fsum(values) / count
        return count, mean, fsum((v - mean) ** 2 for v in values)


def parallel_monte_carlo(f, count=100000, seed=None):
    """The average of a random experiment, on all cores.

    Parameters
    ----------
    f : function
        One experiment. It gets a random number generator, like Python's random.Random, with methods such as .random(), .gauss(0, 1) and .randint(1, 6), and returns a
        number.
    count : int, optional
        How often to do it.
    seed : optional
        The same seed gives the same answer, on any number of cores.

    Returns
    -------
    MonteCarloEstimate
        The average and how far off it can be.

    Raises
    ------
    ValueError
        If count is less than 2.

    See Also
    --------
    monte_carlo_integral : For integrals, with points that are spread more evenly.
    monte_carlo_mean : For random variables.

    Notes
    -----
    Every piece of the work has a generator of its own, so no two cores ever use the same random numbers. The error falls like 1/sqrt(count): 100 cores give one more digit
    in the same time.

    Examples
    --------
    The chance that two dice show more than 9 is 1/6:

    >>> parallel_monte_carlo(lambda r: r.randint(1, 6) + r.randint(1, 6) > 9, 20000, seed=1)
    <0.1666 +- 0.0026 from 20000 points>
    """
    if not callable(f):
        raise TypeError("parallel_monte_carlo needs a function of a random number generator")
    count = _whole_number(count, "count")
    if count < 2:
        raise ValueError("count must be 2 or more")
    if seed is None:
        seed = _randomness(None).getrandbits(64)
    parts = min(64, count)
    ends = [count * k // parts for k in range(parts + 1)]
    found = _on_pieces(_RandomPiece(f, seed), [(k, b - a) for k, (a, b) in enumerate(zip(ends, ends[1:]))])
    mean = fsum(n * m for n, m, _ in found) / count
    spread = fsum(s + n * (m - mean) ** 2 for n, m, s in found)
    return MonteCarloEstimate(mean, sqrt(spread / (count - 1) / count), count)
