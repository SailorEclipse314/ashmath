"""Your own functions on several cores, with all digits."""

import time
import warnings

from ..core.compiled import _compiled, _Compiled
from ..core.matrix import _rounded
from ..core.num import Num
from ..core.state import _floats
from .devices import _cores_now
from .sending import packed

__all__ = ["parallel_map", "parallel_sum"]

_START_TIME = 3.0                  # seconds that new processes take, about, because each imports ashmath
_WORTH_IT = 0.05                   # seconds to save, once they have started
_missed = [0.0]                    # seconds that other processes would have saved so far. When it is worth it, they start
_PIECE_TIME = 0.1                  # seconds of work that a process gets at once


class _Each:
    """What a process does with a piece of work: f for each of its inputs."""

    def __init__(self, f):
        self.f = f

    def __call__(self, inputs):
        return [self.f(*x) for x in inputs]


class _Total:
    """The same for a sum: it gets the first number and how many there are."""

    def __init__(self, f):
        self.f = f

    def __call__(self, piece):
        return _sum_here(self.f, *piece)


def _sum_here(f, first, count):
    total = f(Num(first))
    for k in range(first + 1, first + count):
        total = total + f(Num(k))
    return total


def _spread_out(work, pieces, seconds, level):
    """[work(piece) for piece in pieces] on several processes if that is faster, or here. seconds is about what all of it takes,
    and level is how many functions are between a warning and the user."""
    from . import workers
    count = min(_cores_now(), len(pieces)) or 1
    saves = seconds * (1 - 1 / count)
    if workers.ready() < count:
        _missed[0] += saves
        useful = _missed[0] > _START_TIME
    else:
        useful = saves > _WORTH_IT
    if count > 1 and useful:
        try:
            sent = packed(work)
            data = [packed(("piece", piece)) for piece in pieces]
        except Exception as e:                   # pickle has many kinds of errors
            warnings.warn(f"this runs on only one core, because other processes can't get the function or its inputs: {e}", RuntimeWarning, stacklevel=level)
        else:
            try:
                return workers.run(sent, (Num.precision, _floats[0]), data, count)
            except OSError as e:
                warnings.warn(f"this runs on only one core, because no other process can start: {e}", RuntimeWarning, stacklevel=level)
    return [work(piece) for piece in pieces]


def parallel_map(f, *inputs):
    """The list of f(x) for every x in a list, worked out on all cores of the processor.

    Parameters
    ----------
    f : function
        Any function, also a lambda.
    *inputs : list
        What to give it. With several lists, f gets one thing from each, as in Python's map.

    Returns
    -------
    list
        The answers, in the order of the inputs.

    Raises
    ------
    Exception
        What f raises. If it does so for several inputs, the error of one of them comes out.

    See Also
    --------
    parallel_sum : The sum of f(k) over whole numbers.
    use_cores : Use fewer cores.
    FloatArray : Millions of numbers with 15 digits, also on a graphics card.

    Notes
    -----
    If all inputs are Nums and f is a formula, it runs in ashmath's C++ core. Anything else goes to other Python processes. They need a few seconds to start the first
    time, so short work is just done here. They stay for the next call and end with your program.

    The other processes get copies. So f can't change your variables there, and what it prints goes to the error output. Random numbers come from each process's own
    generator, so give f a seed as an input if they should be the same every time. A class that f uses must be in a file that can be imported, not in the program that
    runs. If something can't be sent, everything is done here on one core, with a RuntimeWarning.

    Num.precision holds in the other processes too.

    Examples
    --------
    >>> parallel_map(lambda n: factorint(2**n - 1), [29, 37, 41])
    [{233: 1, 1103: 1, 2089: 1}, {223: 1, 616318177: 1}, {13367: 1, 164511353: 1}]
    >>> parallel_map(lambda x, y: sqrt(x*x + y*y), [Num(3), Num(5)], [Num(4), Num(12)])
    [5, 13]
    """
    if not callable(f):
        raise TypeError("parallel_map needs a function and at least one list")
    if not inputs:
        raise TypeError("parallel_map needs at least one list of inputs")
    points = list(zip(*inputs))
    if not points:
        return []
    if all(type(v) is Num for x in points for v in x):
        g = _compiled(f, len(inputs))
        if isinstance(g, _Compiled):
            return g.current().many(points)
    # Some are done here first, to see how long it takes.
    start, answers = time.perf_counter(), []
    while len(answers) < len(points):
        answers.append(f(*points[len(answers)]))
        spent = time.perf_counter() - start
        if spent > _PIECE_TIME:
            break
    rest = points[len(answers):]
    if rest:
        each = spent / len(answers)
        size = max(1, min(int(_PIECE_TIME / each), len(rest) // (4 * _cores_now()) + 1))
        pieces = [rest[k:k + size] for k in range(0, len(rest), size)]
        for found in _spread_out(_Each(f), pieces, each * len(rest), 3):
            answers += found
    return answers


def parallel_sum(f, start, end):
    """The sum of f(k) for the whole numbers k from start to end, worked out on all cores of the processor.

    Parameters
    ----------
    f : function
        The term for k, which it gets as a Num.
    start, end : int
        The first and the last k.

    Returns
    -------
    Num
        The sum. It is what a loop gives, but a few more digits are used on the way. If f returns something else that can be added, such as Vectors, their sum.

    Raises
    ------
    ValueError
        If start or end isn't a whole number.

    See Also
    --------
    nsum : Sums without an end.
    exact_sum : A formula for the sum, if there is one.
    parallel_map : All the values of a function.
    FloatArray.sum : Adds up millions of floats, also on a graphics card.

    Notes
    -----
    A formula runs in ashmath's C++ core, and other functions in other processes, as in `parallel_map`. The answer doesn't depend on the number of cores.

    Examples
    --------
    >>> parallel_sum(lambda k: 1/k**2, 1, 100000)
    1.6449240668982262698057485033126918556475213298116
    >>> parallel_sum(lambda k: k**3, 1, 1000)
    250500250000
    """
    if not callable(f):
        raise TypeError("parallel_sum needs a function")
    ends = []
    for v in (start, end):
        try:
            whole = Num(v).is_integer()
        except (TypeError, ValueError, AttributeError):
            whole = False
        if not whole:
            raise ValueError("start and end must be whole numbers. nsum does endless sums")
        ends.append(int(Num(v)))
    first, count = ends[0], ends[1] - ends[0] + 1
    if count < 1:
        return Num(0)
    old = Num.precision
    try:
        Num.precision = old + len(str(count)) + 10
        total = _total(f, first, count)
    finally:
        Num.precision = old
    return _rounded(total if not isinstance(total, (int, float)) else Num(total))


def _total(f, first, count):
    g = _compiled(f, 1)
    if isinstance(g, _Compiled) and max(abs(first), abs(first + count)) < 1 << 62:
        return g.current().sum(first, count)
    # The pieces depend only on count, so that rounding does too. The first one shows how long it takes.
    size, here = min(256, -(-count // 512)), _Total(f)
    pieces = [(k, min(size, first + count - k)) for k in range(first, first + count, size)]
    start = time.perf_counter()
    total = here(pieces[0])
    seconds = (time.perf_counter() - start) * (len(pieces) - 1)
    for part in _spread_out(here, pieces[1:], seconds, 4):
        total = total + part
    return total
