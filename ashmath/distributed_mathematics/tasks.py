"""Work that is made of tasks, some of which have to wait for others."""

from heapq import heappop, heappush

from ..core.num import Num
from ..graph_theory.directed import DirectedGraph
from .speedups import _cores

__all__ = ["TaskGraph", "Schedule"]


class Schedule:
    """Who does which task when. `TaskGraph.schedule` makes one.

    Parameters
    ----------
    graph : TaskGraph
        The tasks.
    cores : int
        How many cores there are.
    places : dict
        ``{task: (core, start)}``.

    Raises
    ------
    ValueError
        If a task is missing or starts too early, or a core does two at the same time.

    See Also
    --------
    TaskGraph : The tasks.

    Examples
    --------
    >>> work = TaskGraph({"wash": 3, "peel": 2, "cook": 4}, {"cook": ["wash", "peel"]})
    >>> plan = work.schedule(2)
    >>> plan
    <3 tasks on 2 cores in 7, 64% busy>
    >>> plan.places["cook"]
    (0, 3)
    """

    def __init__(self, graph, cores, places):
        self.graph, self.cores = graph, _cores(cores)
        self.places = {t: (core, Num(start)) for t, (core, start) in places.items()}
        if set(self.places) != set(graph.works):
            raise ValueError("a schedule needs a place for each task")
        ends = {t: start + graph.works[t] for t, (_, start) in self.places.items()}
        for t, (core, start) in self.places.items():
            if not 0 <= core < self.cores or start < 0:
                raise ValueError(f"there is no such place for {t!r}")
            for before in graph.after[t]:
                if ends[before] > start:
                    raise ValueError(f"{t!r} starts before {before!r} is done")
        for row in self.rows():
            for (_, _, end), (t, start, _) in zip(row, row[1:]):
                if end > start:
                    raise ValueError(f"{t!r} starts while its core is busy")

    @property
    def time(self):
        """When the last task is done."""
        return max(start + self.graph.works[t] for t, (_, start) in self.places.items())

    @property
    def speedup(self):
        """How many times as fast as one core that is."""
        return self.graph.work / self.time

    @property
    def efficiency(self):
        """The share of the time that the cores work, from 0 to 1."""
        return self.speedup / self.cores

    def rows(self):
        """For each core, its tasks in order as (task, start, end)."""
        rows = [[] for _ in range(self.cores)]
        for t, (core, start) in self.places.items():
            rows[core].append((t, start, start + self.graph.works[t]))
        return [sorted(row, key=lambda r: (r[1], r[2])) for row in rows]

    def __repr__(self):
        n = len(self.places)
        return f"<{n} task{'s' * (n != 1)} on {self.cores} core{'s' * (self.cores != 1)} in {self.time}, {round(100 * self.efficiency)}% busy>"

    def __str__(self):
        lines = []
        for k, row in enumerate(self.rows()):
            lines.append(f"core {k}: " + (", ".join(f"{t} {start}-{end}" for t, start, end in row) or "nothing"))
        return "\n".join(lines)


class TaskGraph:
    """Work that is made of tasks, where some can only start when others are done.

    Parameters
    ----------
    works : dict or list
        How long each task takes on one core, as ``{task: time}``. With a list of tasks, each takes 1.
    after : dict, optional
        ``{task: [tasks that must be done before]}``. Tasks that wait for nothing can be left out.

    Raises
    ------
    ValueError
        If a time isn't above 0, a task isn't known, or tasks wait for each other in a circle.

    See Also
    --------
    Schedule : A plan for some cores.
    amdahl_speedup : A simpler law.
    DirectedGraph : Graphs with arrows.

    Notes
    -----
    Two numbers say almost everything. The work is the time on one core, and the span is the length of the longest chain of tasks that wait for each other: no number of
    cores can be faster. Work divided by span is the parallelism, and more cores than that are of little use. Any plan that never lets a core wait when there is a task for
    it takes at most ``(work - span)/cores + span`` (Brent's and Graham's theorem), which is less than twice the best.

    Examples
    --------
    >>> work = TaskGraph({"a": 2, "b": 3, "c": 4, "d": 1}, {"c": ["a"], "d": ["b", "c"]})
    >>> work.work, work.span, work.critical_path()
    (10, 7, ['a', 'c', 'd'])
    >>> work.bounds(2)
    (7, 8.5)
    >>> print(work.schedule(2))
    core 0: a 0-2, c 2-6, d 6-7
    core 1: b 0-3

    Adding up 1024 numbers in pairs needs 1023 additions, but only 10 rounds:

    >>> adding = TaskGraph.sum_in_pairs(1024)
    >>> adding.work, adding.span, adding.schedule(16).time
    (1023, 10, 67)
    """

    def __init__(self, works, after=None):
        self.works = {t: Num(w) for t, w in works.items()} if isinstance(works, dict) else {t: Num(1) for t in works}
        if not self.works:
            raise ValueError("there must be at least one task")
        if any(not w.is_real() or w <= 0 for w in self.works.values()):
            raise ValueError("each task needs a time above 0")
        after = {} if after is None else dict(after)
        for t, before in after.items():
            for u in [t] + list(before):
                if u not in self.works:
                    raise ValueError(f"there is no task {u!r}")
        self.after = {t: tuple(dict.fromkeys(after.get(t, ()))) for t in self.works}
        self._next = {t: [] for t in self.works}
        for t, before in self.after.items():
            for u in before:
                self._next[u].append(t)
        waits = {t: len(before) for t, before in self.after.items()}
        self._order = [t for t in self.works if not waits[t]]
        for t in self._order:
            for u in self._next[t]:
                waits[u] -= 1
                if not waits[u]:
                    self._order.append(u)
        if len(self._order) < len(self.works):
            raise ValueError("some tasks wait for each other in a circle: " + ", ".join(repr(t) for t in self.works if waits[t]))
        self._left = {}                          # the longest chain from the start of a task to the end of everything
        for t in reversed(self._order):
            self._left[t] = self.works[t] + max([self._left[u] for u in self._next[t]], default=Num(0))

    # ----- some to start with -----

    @classmethod
    def sum_in_pairs(cls, n):
        """Adding up n numbers in pairs, then the sums in pairs, and so on. A task is (round, place).

        >>> TaskGraph.sum_in_pairs(8).parallelism
        2.3333333333333333333333333333333333333333333333333
        """
        if n < 2:
            raise ValueError("this needs 2 numbers or more")
        after, level, tasks = {}, [None] * n, []
        k = 1
        while len(level) > 1:
            above = []
            for i in range(0, len(level) - 1, 2):
                t = (k, i // 2)
                tasks.append(t)
                after[t] = [u for u in level[i:i + 2] if u is not None]
                above.append(t)
            level = above + ([level[-1]] if len(level) % 2 else [])
            k += 1
        return cls(tasks, after)

    @classmethod
    def fourier(cls, n):
        """The fast Fourier transform of n numbers, a power of 2. A task is one butterfly, (round, place).

        >>> T = TaskGraph.fourier(16)
        >>> T.work, T.span
        (32, 4)
        """
        if n < 2 or n & n - 1:
            raise ValueError("n must be a power of 2")
        after, rounds = {}, n.bit_length() - 1
        for k in range(rounds):
            for i in range(n):
                if not i >> k & 1:
                    after[k, i] = [] if not k else list(dict.fromkeys((k - 1, j & ~(1 << k - 1)) for j in (i, i | 1 << k)))
        return cls(list(after), after)

    @classmethod
    def cholesky(cls, n):
        """The Cholesky decomposition of a matrix of n x n blocks. A task is ("factor", k), ("solve", i, k) or ("update", i, j, k), and takes 1, 3 or 6 units of time (3 on
        the diagonal), like the number of steps for each block.

        >>> T = TaskGraph.cholesky(6)
        >>> T.work, T.span
        (216, 44)
        """
        works, after, last = {}, {}, {}

        def task(t, time, *blocks):
            works[t] = time
            after[t] = [last[b] for b in blocks if b in last]
            last[blocks[0]] = t
        for k in range(n):
            task(("factor", k), 1, (k, k))
            for i in range(k + 1, n):
                task(("solve", i, k), 3, (i, k), (k, k))
            for i in range(k + 1, n):
                for j in range(k + 1, i + 1):
                    task(("update", i, j, k), 3 if i == j else 6, (i, j), (i, k), (j, k))
        return cls(works, after)

    # ----- its numbers -----

    @property
    def work(self):
        """The time on one core."""
        return sum(self.works.values(), Num(0))

    @property
    def span(self):
        """The time on endlessly many cores: the longest chain."""
        return max(self._left.values())

    @property
    def parallelism(self):
        """Work divided by span: the largest speedup there can be, for any number of cores."""
        return self.work / self.span

    def critical_path(self):
        """The longest chain of tasks that wait for each other. Only if one of these gets faster can everything get faster."""
        t = max(self._order, key=lambda t: self._left[t])
        path = [t]
        while self._next[t]:
            t = max(self._next[t], key=lambda u: self._left[u])
            path.append(t)
        return path

    def slack(self):
        """How much later than possible each task may start without making everything later, on endlessly many cores."""
        start = {}
        for t in self._order:
            start[t] = max([start[u] + self.works[u] for u in self.after[t]], default=Num(0))
        return {t: self.span - self._left[t] - start[t] for t in self.works}

    def bounds(self, cores):
        """(least, most): the best plan for this many cores takes at least this long, and any that never lets a core wait for no reason at most that long."""
        cores = _cores(cores)
        return max(self.work / cores, self.span), (self.work - self.span) / cores + self.span

    def schedule(self, cores, best=False):
        """A plan for this many cores. Whenever a core is free, it takes the task with the longest chain behind it. With best=True, the very best plan, for up to 14
        tasks.

        >>> T = TaskGraph({"a": 3, "b": 3, "c": 2, "d": 2, "e": 2})
        >>> T.schedule(2).time, T.schedule(2, best=True).time
        (7, 6)
        """
        cores = _cores(cores)
        plan = self._greedy(cores)
        if best:
            if len(self.works) > 14:
                raise ValueError("the best plan can take forever to find for more than 14 tasks. bounds says how far off the usual one can be")
            plan = self._best(cores, plan)
        return Schedule(self, cores, plan)

    def _greedy(self, cores):
        number = {t: k for k, t in enumerate(self._order)}
        waits = {t: len(before) for t, before in self.after.items()}
        ready, free, running, places, now = [], list(range(cores)), [], {}, Num(0)
        for t in self._order:
            if not waits[t]:
                heappush(ready, (-self._left[t], number[t]))
        while ready or running:
            while ready and free:
                t = self._order[heappop(ready)[1]]
                core = heappop(free)
                places[t] = core, now
                heappush(running, (now + self.works[t], number[t], core))
            now = running[0][0]
            while running and running[0][0] == now:
                _, k, core = heappop(running)
                heappush(free, core)
                for u in self._next[self._order[k]]:
                    waits[u] -= 1
                    if not waits[u]:
                        heappush(ready, (-self._left[u], number[u]))
        return places

    def _best(self, cores, plan):
        """Tries all orders, but gives up on one as soon as it can't be better than the best so far."""
        works, best = self.works, [max(s + self.works[t] for t, (_, s) in plan.items()), plan]
        least, seen = self.bounds(cores)[0], set()

        def add(places, ends, free, last):
            if best[0] <= least:
                return
            if len(places) == len(works):
                time = max(ends.values())
                if time < best[0]:
                    best[:] = time, dict(places)
                return
            left = [t for t in self._order if t not in places]
            if (sum(free) + sum(works[t] for t in left)) / cores >= best[0]:
                return
            state = frozenset(places), tuple(sorted(free)), last, tuple(ends[t] for t in self._order if t in places and any(u not in places for u in self._next[t]))
            if state in seen:
                return
            seen.add(state)
            options = []
            for t in left:
                if all(u in places for u in self.after[t]):
                    start = max([ends[u] for u in self.after[t]] + [min(free), last])
                    if start + self._left[t] < best[0]:
                        options.append((start, -self._left[t], self._order.index(t), t))
            for start, _, _, t in sorted(options):
                core = max((k for k in range(cores) if free[k] <= start), key=lambda k: free[k])
                add({**places, t: (core, start)}, {**ends, t: start + works[t]}, free[:core] + [start + works[t]] + free[core + 1:], start)
        add({}, {}, [Num(0)] * cores, Num(0))
        return best[1]

    def graph(self):
        """The tasks as a DirectedGraph, with an arrow to each task from those that it waits for."""
        return DirectedGraph([(u, t) for t, before in self.after.items() for u in before], on=list(self.works))

    def __len__(self):
        return len(self.works)

    def __repr__(self):
        return f"<{len(self.works)} tasks, work {self.work}, span {self.span}>"
