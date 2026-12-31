"""Agreeing without anybody in charge: averages in a network where everyone only talks to neighbors."""

from ..core.num import Num
from ..core.precision import _whole_number
from ..graph_theory.graphs import Graph
from ..linear_algebra.eigen import eigenvalues
from ..core.matrix import Matrix
from ..stochastic_processes.chances import _randomness

__all__ = ["consensus", "gossip", "ConsensusRun"]


class ConsensusRun:
    """How the vertices of a network came closer to their average. `consensus` and `gossip` give it.

    Parameters
    ----------
    history : list of dict
        ``{vertex: value}`` at the start and after each step.
    rate : Num or None
        What the distance from the average is multiplied by in each step, in the long run.
    converged : bool
        Did all get close enough?

    See Also
    --------
    consensus, gossip : Make it.

    Examples
    --------
    >>> run = consensus(Graph.complete(4), {1: 1, 2: 2, 3: 3, 4: 6})
    >>> run
    <all agree on 3 after 1 step>
    """

    def __init__(self, history, rate, converged):
        self.history, self.rate, self.converged = history, rate, converged

    @property
    def values(self):
        """The values at the end."""
        return self.history[-1]

    @property
    def steps(self):
        """How many steps it took."""
        return len(self.history) - 1

    @property
    def average(self):
        """The average, which never changes."""
        first = self.history[0]
        return sum(first.values(), Num(0)) / len(first)

    def spread(self):
        """The largest distance from the average, at the start and after each step."""
        return [max(abs(v - self.average) for v in now.values()) for now in self.history]

    def __repr__(self):
        steps = f"after {self.steps} step{'s' * (self.steps != 1)}"
        return f"<all agree on {self.average:.10} {steps}>" if self.converged else f"<they don't agree yet {steps}, up to {self.spread()[-1]:.2} from the average>"


def _ready(graph, values, precision, steps):
    if not isinstance(graph, Graph):
        raise TypeError("this needs a Graph")
    names = list(graph)
    if not isinstance(values, dict):
        values = dict(zip(names, list(values)))
    if set(values) != set(names):
        raise ValueError("each vertex needs a value")
    if not graph.is_connected():
        raise ValueError("the graph has several pieces, which can't agree")
    return names, {a: Num(values[a]) for a in names}, Num(10) ** -_whole_number(precision, "precision"), _whole_number(steps, "steps")


def consensus(graph, values, precision=10, steps=10000):
    """Everyone in a network finds the average of all values by talking only to neighbors.

    Parameters
    ----------
    graph : Graph
        Who can talk to whom. It must be connected.
    values : dict or list
        The value of each vertex at the start.
    precision : int, optional
        It stops when nobody is further than ``10**-precision`` from the average.
    steps : int, optional
        It gives up after so many.

    Returns
    -------
    ConsensusRun
        With .values, .steps, .history and .rate.

    Raises
    ------
    ValueError
        If the graph isn't connected, or a vertex has no value.

    See Also
    --------
    gossip : One pair at a time.
    ClusterProcess.all_reduce : The quick way, if everything works.

    Notes
    -----
    In each step, everyone moves towards each neighbor by the difference divided by 1 + the larger of their two numbers of neighbors (Metropolis weights). So nobody needs
    to know the whole network, and nobody is so important that everything stops without them. How quickly it goes depends on the second largest eigenvalue of the matrix of
    a step, which is .rate: near 1 for long rings, and small for networks where everybody is close to everybody.

    Examples
    --------
    >>> ring, cube = Graph.cycle(16), Graph.hypercube(4)
    >>> values = [k**2 for k in range(16)]
    >>> slow, quick = consensus(ring, values), consensus(cube, values)
    >>> slow.steps, quick.steps
    (527, 55)
    >>> round(slow.rate, 4), round(quick.rate, 4)
    (0.9493, 0.6)
    """
    names, now, goal, steps = _ready(graph, values, precision, steps)
    weights = {}
    for a in names:
        for b in graph.neighbors(a) - {a}:
            weights.setdefault(a, []).append((b, Num(1) / (1 + max(len(graph.neighbors(a) - {a}), len(graph.neighbors(b) - {b})))))
    average = sum(now.values(), Num(0)) / len(names)
    history = [now]
    while max(abs(v - average) for v in now.values()) > goal and len(history) <= steps:
        now = {a: now[a] + sum((w * (now[b] - now[a]) for b, w in weights.get(a, ())), Num(0)) for a in names}
        history.append(now)
    rate = None
    if len(names) > 1:
        place = {a: k for k, a in enumerate(names)}
        rows = [[Num(0)] * len(names) for _ in names]
        for a in names:
            rows[place[a]][place[a]] = 1 - sum((w for _, w in weights[a]), Num(0))
            for b, w in weights[a]:
                rows[place[a]][place[b]] = w
        found = sorted((v.real for v in eigenvalues(Matrix(rows, fast=True))))
        rate = max(abs(found[0]), abs(found[-2]))
    return ConsensusRun(history, rate, bool(max(abs(v - average) for v in now.values()) <= goal))


def gossip(graph, values, precision=6, steps=100000, seed=None):
    """Random pairs of neighbors meet and both take their average, until all agree.

    Parameters
    ----------
    graph : Graph
        Who can meet whom. It must be connected.
    values : dict or list
        The value of each vertex at the start.
    precision : int, optional
        It stops when nobody is further than ``10**-precision`` from the average of all.
    steps : int, optional
        How many meetings at most.
    seed : optional
        The same seed gives the same meetings.

    Returns
    -------
    ConsensusRun
        One step is one meeting. .rate is None.

    Raises
    ------
    ValueError
        If the graph isn't connected, or a vertex has no value.

    See Also
    --------
    consensus : All at the same time.

    Notes
    -----
    No clock is needed, and nobody has to wait for more than one other. A meeting changes nothing about the average of all.

    Examples
    --------
    >>> run = gossip(Graph.petersen(), range(10), seed=1)
    >>> run.converged, run.average, run.steps > 50
    (True, 4.5, True)
    """
    names, now, goal, steps = _ready(graph, values, precision, steps)
    rng = _randomness(seed)
    average = sum(now.values(), Num(0)) / len(names)
    pairs = [(a, b) for a, b in graph.edges() if a != b]
    history = [now]
    while max(abs(v - average) for v in now.values()) > goal and len(history) <= steps:
        a, b = pairs[rng.randrange(len(pairs))]
        middle = (now[a] + now[b]) / 2
        now = {**now, a: middle, b: middle}
        history.append(now)
    return ConsensusRun(history, None, bool(max(abs(v - average) for v in now.values()) <= goal))
