"""A simulated cluster: many computers that can only send each other messages."""

from collections import deque
from inspect import isgenerator

from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from .speedups import _cores

__all__ = ["Cluster", "ClusterRun", "ClusterProcess"]


# ---------------------------------------------------------------------------
# A program is a generator. It yields what it wants to do, and the cluster sends
# back what it receives. Every process has its own clock. A message with n numbers
# keeps the sender busy for latency + n*per_number, and is there when that is over.
# Whoever receives it waits until then. That is Hockney's model.
# ---------------------------------------------------------------------------

def _count_numbers(x):
    """How many numbers a message has."""
    if x is None:
        return 0
    if isinstance(x, Matrix):
        return x.shape[0] * x.shape[1]
    if isinstance(x, Vector):
        return len(x)
    if isinstance(x, (list, tuple, set, frozenset)):
        return sum(map(_count_numbers, x))
    if isinstance(x, dict):
        return sum(map(_count_numbers, x.values()))
    return 1


def _add(a, b):
    return a + b


class ClusterProcess:
    """One process of a program on a `Cluster`. The program gets it as its first input.

    Parameters
    ----------
    rank : int
        Its number, from 0 on.
    size : int
        How many there are.

    See Also
    --------
    Cluster : Runs programs.

    Notes
    -----
    ``yield`` goes before send, receive and work, and ``yield from`` before all others, in which all processes must take part.

    Examples
    --------
    Each process sends its number to the next one, around a ring:

    >>> def program(me):
    ...     yield me.send((me.rank + 1) % me.size, me.rank)
    ...     return (yield me.receive((me.rank - 1) % me.size))
    >>> Cluster(4).run(program).answers
    [3, 0, 1, 2]
    """

    def __init__(self, rank, size):
        self.rank, self.size = rank, size

    def __repr__(self):
        return f"<process {self.rank} of {self.size}>"

    # ----- one step -----

    def send(self, to, value):
        """``yield me.send(to, value)`` sends a number, Vector, Matrix or list to another process. It doesn't wait until that one receives it."""
        if not (isinstance(to, int) and 0 <= to < self.size) or to == self.rank:
            raise ValueError(f"process {self.rank} can't send to {to!r}")
        return "send", to, value

    def receive(self, source):
        """``x = yield me.receive(source)`` waits for the next message of another process."""
        if not (isinstance(source, int) and 0 <= source < self.size) or source == self.rank:
            raise ValueError(f"process {self.rank} can't receive from {source!r}")
        return "receive", source, None

    def work(self, steps):
        """``yield me.work(steps)`` lets the clock run on as for this many calculations. Python's own time doesn't count."""
        return "work", None, steps

    # ----- all together -----

    def broadcast(self, value=None, root=0):
        """``x = yield from me.broadcast(x, root)`` gives the value of one process to all, in about log2(size) rounds."""
        place, k = (self.rank - root) % self.size, 1
        while k < self.size:
            if place < k and place + k < self.size:
                yield self.send((self.rank + k) % self.size, value)
            elif k <= place < 2 * k:
                value = yield self.receive((self.rank - k) % self.size)
            k *= 2
        return value

    def reduce(self, value, operation=_add, root=0):
        """``total = yield from me.reduce(x, operation, root)`` puts the values of all processes together, in the order of their numbers. Only the root gets the total, and
        the others None."""
        k = 1
        while k < self.size:
            if self.rank & k:
                yield self.send(self.rank - k, value)
                value = None
                break
            if self.rank + k < self.size:
                other = yield self.receive(self.rank + k)
                yield self.work(_count_numbers(other))
                value = operation(value, other)
            k *= 2
        if root:
            if self.rank == 0:
                yield self.send(root, value)
                value = None
            elif self.rank == root:
                value = yield self.receive(0)
        return value

    def all_reduce(self, value, operation=_add, ring=False):
        """``total = yield from me.all_reduce(x, operation)`` puts all values together, for all processes. With ring=True, value must be a long list, and the operation
        works on each number: then pieces of it go around in a ring, which takes more messages but sends far fewer numbers."""
        if not ring or self.size == 1:
            total = yield from self.reduce(value, operation)
            return (yield from self.broadcast(total))
        if not isinstance(value, (list, tuple, Vector)):
            raise TypeError("with ring=True the value must be a list or a Vector")
        n, p, r = len(value), self.size, self.rank
        ends = [n * k // p for k in range(p + 1)]
        pieces = [list(value[a:b]) for a, b in zip(ends, ends[1:])]
        for k in range(p - 1):
            yield self.send((r + 1) % p, pieces[(r - k) % p])
            other = yield self.receive((r - 1) % p)
            i = (r - k - 1) % p
            yield self.work(len(other))
            pieces[i] = [operation(b, a) for a, b in zip(pieces[i], other)]
        for k in range(p - 1):
            yield self.send((r + 1) % p, pieces[(r + 1 - k) % p])
            pieces[(r - k) % p] = yield self.receive((r - 1) % p)
        total = [x for piece in pieces for x in piece]
        return Vector(total) if isinstance(value, Vector) else type(value)(total)

    def gather(self, value, root=0):
        """``values = yield from me.gather(x, root)`` gives the root a list with the values of all, and the others None."""
        k, values = 1, [value]
        while k < self.size:
            if self.rank & k:
                yield self.send(self.rank - k, values)
                values = None
                break
            if self.rank + k < self.size:
                values = values + (yield self.receive(self.rank + k))
            k *= 2
        if root:
            if self.rank == 0:
                yield self.send(root, values)
                values = None
            elif self.rank == root:
                values = yield self.receive(0)
        return values

    def scatter(self, values=None, root=0):
        """``x = yield from me.scatter(values, root)`` gives each process one thing from a list that the root has."""
        if self.rank == root and (values is None or len(values) != self.size):
            raise ValueError(f"scatter needs a list with {self.size} things")
        if root:
            if self.rank == root:
                yield self.send(0, values)
            elif self.rank == 0:
                values = yield self.receive(root)
        low, high = 0, self.size                         # whoever is low has the values from low to high
        while high - low > 1:
            middle = (low + high + 1) // 2
            if self.rank == low:
                yield self.send(middle, values[middle - low:])
                values = values[:middle - low]
            elif self.rank == middle:
                values = yield self.receive(low)
            low, high = (low, middle) if self.rank < middle else (middle, high)
        return values[0]

    def all_gather(self, value):
        """``values = yield from me.all_gather(x)`` gives all processes a list with the values of all. They go around in a ring."""
        values, p, r = [None] * self.size, self.size, self.rank
        values[r] = value
        for k in range(p - 1):
            yield self.send((r + 1) % p, values[(r - k) % p])
            values[(r - k - 1) % p] = yield self.receive((r - 1) % p)
        return values

    def all_to_all(self, values):
        """``mine = yield from me.all_to_all(values)`` sends values[k] to process k, for all k, and gives the list of what the others sent."""
        p, r = self.size, self.rank
        if len(values) != p:
            raise ValueError(f"all_to_all needs a list with {p} things")
        out = [None] * p
        out[r] = values[r]
        for k in range(1, p):
            yield self.send((r + k) % p, values[(r + k) % p])
            out[(r - k) % p] = yield self.receive((r - k) % p)
        return out

    def scan(self, value, operation=_add):
        """``total = yield from me.scan(x, operation)`` puts together the values of all processes up to this one."""
        total, k = value, 1
        while k < self.size:
            if self.rank + k < self.size:
                yield self.send(self.rank + k, total)
            if self.rank >= k:
                other = yield self.receive(self.rank - k)
                yield self.work(_count_numbers(other))
                total = operation(other, total)
            k *= 2
        return total

    def barrier(self):
        """``yield from me.barrier()`` waits until all processes are here."""
        yield from self.all_reduce(None, lambda a, b: None)


class ClusterRun:
    """What happened when a `Cluster` ran a program.

    Parameters
    ----------
    answers : list
        What each process returned.
    clocks : list
        When each process was done.
    timeline : list
        What the processes did, as (rank, what, start, end). What is "work", "send" or "wait".
    traffic : dict
        ``{(from, to): (messages, numbers)}``.

    See Also
    --------
    Cluster.run : Makes it.

    Examples
    --------
    >>> def program(me):
    ...     yield me.work(500*(me.rank + 1))
    ...     return (yield from me.all_reduce(me.rank))
    >>> run = Cluster(4, latency=100, per_number=1).run(program)
    >>> run
    <4 processes, time 2406, 6 messages with 6 numbers, 52% busy>
    >>> run.answers
    [6, 6, 6, 6]
    """

    def __init__(self, answers, clocks, timeline, traffic):
        self.answers, self.clocks, self.timeline, self.traffic = answers, clocks, timeline, traffic

    @property
    def time(self):
        """When the last process was done."""
        return max(self.clocks)

    @property
    def messages(self):
        """How many messages there were."""
        return sum(m for m, _ in self.traffic.values())

    @property
    def numbers(self):
        """How many numbers were in all messages."""
        return sum(n for _, n in self.traffic.values())

    def spent(self, rank, what="work"):
        """How long a process worked, or how long it did something else: "send" or "wait"."""
        return sum((b - a for r, w, a, b in self.timeline if r == rank and w == what), Num(0))

    @property
    def busy(self):
        """The share of the time that the processes calculated, from 0 to 1."""
        total = self.time * len(self.answers)
        return sum((b - a for _, w, a, b in self.timeline if w == "work"), Num(0)) / total if total else Num(1)

    def __repr__(self):
        p, m, n = len(self.answers), self.messages, self.numbers
        return (f"<{p} process{'es' * (p != 1)}, time {self.time:.10}, {m} message{'s' * (m != 1)} with {n} number{'s' * (n != 1)}, "
                f"{round(100 * self.busy)}% busy>")


class Cluster:
    """A simulated computer with many processes that have no memory in common. It runs real programs and says how long they would take.

    Parameters
    ----------
    processes : int
        How many processes there are.
    latency : number, optional
        How long a message takes even if it is empty.
    per_number : number, optional
        How much longer it takes for each number in it.
    per_step : number, optional
        How long one calculation takes. The usual values mean that a message takes as long as a thousand calculations, and each number in it as long as ten.

    Raises
    ------
    ValueError
        If there is no process, or a time is below 0.

    See Also
    --------
    ClusterProcess : What a program can do.
    TaskGraph : Work where sending costs nothing.
    parallel_map : Really runs on several cores.

    Notes
    -----
    A program is a generator function. All processes run the same one, and find out from ``me.rank`` which part is theirs. That is how programs for large computers are
    written, with a library such as MPI. Here you can find out how many messages an algorithm needs, how it does on ten thousand processes, and where it waits, without
    having such a computer.

    The answers are real, and the clocks are not: they count what `ClusterProcess.work` says, and the messages. The same program always takes the same time.

    Examples
    --------
    The sum of 1/k**2 on 8 processes:

    >>> def program(me, n):
    ...     mine = range(me.rank + 1, n + 1, me.size)
    ...     yield me.work(2*len(mine))
    ...     return (yield from me.reduce(sum(1/Num(k)**2 for k in mine)))
    >>> run = Cluster(8).run(program, 10000)
    >>> round(run.answers[0], 10), run.messages, run.time
    (1.6448340718, 7, 5533)

    On one process it takes 20000, so 8 are only 3.6 times as fast. For more numbers it gets better.
    """

    def __init__(self, processes, latency=1000, per_number=10, per_step=1):
        self.processes = _cores(processes)
        self.latency, self.per_number, self.per_step = Num(latency), Num(per_number), Num(per_step)
        if min(self.latency, self.per_number, self.per_step) < 0:
            raise ValueError("times must be 0 or more")

    def __repr__(self):
        return f"<cluster of {self.processes} process{'es' * (self.processes != 1)}, latency {self.latency}, {self.per_number} for each number, {self.per_step} for each step>"

    def run(self, program, *inputs):
        """Runs ``program(me, *inputs)`` on all processes and gives a `ClusterRun`. If all wait for messages that nobody sends, that is a RuntimeError.

        >>> Cluster(3).run(lambda me, x: x + me.rank, 10).answers
        [10, 11, 12]
        """
        p = self.processes
        me = [ClusterProcess(r, p) for r in range(p)]
        clocks, answers, timeline = [Num(0)] * p, [None] * p, []
        boxes, traffic, waiting = {}, {}, {}
        running = [program(m, *inputs) for m in me]
        ready = deque()
        for r, g in enumerate(running):
            if isgenerator(g):
                ready.append((r, None))
            else:
                answers[r] = g

        def note(r, what, end):
            if end > clocks[r]:
                timeline.append((r, what, clocks[r], end))
                clocks[r] = end
        while ready:
            r, given = ready.popleft()
            while True:
                try:
                    step = running[r].send(given)
                except StopIteration as done:
                    answers[r] = done.value
                    break
                given = None
                if not (isinstance(step, tuple) and len(step) == 3 and step[0] in ("send", "receive", "work")):
                    raise TypeError("a program can only yield me.send(...), me.receive(...) and me.work(...). Write yield from before the others, such as me.broadcast(...)")
                what, other, value = step
                if what == "work":
                    steps = Num(value)
                    if steps < 0:
                        raise ValueError("work needs 0 steps or more")
                    note(r, "work", clocks[r] + steps * self.per_step)
                elif what == "send":
                    n = _count_numbers(value)
                    note(r, "send", clocks[r] + self.latency + n * self.per_number)
                    old = traffic.get((r, other), (0, 0))
                    traffic[r, other] = old[0] + 1, old[1] + n
                    boxes.setdefault((r, other), deque()).append((clocks[r], value))
                    if waiting.get(other) == r:
                        del waiting[other]
                        there, message = boxes[r, other].popleft()
                        note(other, "wait", there)
                        ready.append((other, message))
                else:
                    box = boxes.get((other, r))
                    if not box:
                        waiting[r] = other
                        break
                    there, given = box.popleft()
                    note(r, "wait", there)
        if waiting:
            some = ", ".join(f"{r} for {s}" for r, s in sorted(waiting.items())[:8]) + (", ..." if len(waiting) > 8 else "")
            raise RuntimeError(f"the program hangs, because processes wait for messages that never come: {some}")
        return ClusterRun(answers, clocks, timeline, traffic)
