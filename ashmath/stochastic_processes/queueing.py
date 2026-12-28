"""Queues: how many wait, and how long."""

import heapq
from fractions import Fraction

from ..calculus.series import _Infinity
from ..core.functions import exp
from ..core.num import Num
from ..probability_theory.random_variables import RandomVariable
from .chances import _alike_rows, _as_number, _count_of, _Digits, _done, _Picker, _positive_number, _randomness, _short, _solve, _to_num
from .jump_processes import BirthDeathProcess

__all__ = ["Queue", "QueueNetwork"]


class Queue:
    """Customers who come at random times and wait until one of the servers is free.

    Parameters
    ----------
    arrivals : number
        How many come for each unit of time (as a Poisson process).
    service : number or RandomVariable
        How many one server can serve for each unit of time, if the times are exponential. Or the time for one customer as a RandomVariable, for one server.
    servers : int, optional
        How many servers there are. inf if nobody ever waits.
    room : int, optional
        How many can be there in total, with those who are served. Others go away. There is always room if you leave it out.

    Raises
    ------
    ValueError
        If more come than can be served, so that the queue gets longer and longer.

    See Also
    --------
    QueueNetwork : Several queues, one after the other.
    BirthDeathProcess : Rates that change with the number of customers.
    PoissonProcess : How they come.

    Notes
    -----
    In Kendall's notation these are M/M/c, M/M/c/K, M/M/inf and M/G/1. All answers are for the long run. The times are averages for those who come in, and they go with
    the numbers by Little's law: ``customers = rate * time``.

    If the rates are fractions, the numbers are exact fractions, except with inf servers or a RandomVariable.

    Examples
    --------
    4 customers an hour, and 5 can be served:

    >>> shop = Queue(4, 5)
    >>> shop.customers, shop.time, shop.waiting_time
    (Fraction(4, 1), Fraction(1, 1), Fraction(4, 5))

    With two servers hardly anyone waits long:

    >>> Queue(4, 5, servers=2).waiting_time, Queue(4, 5, servers=2).chance_to_wait
    (Fraction(4, 105), Fraction(8, 35))

    If serving always takes the same time, they wait half as long:

    >>> Queue(4, RandomVariable({"0.2": 1})).waiting_time
    Num('0.4')
    """

    def __init__(self, arrivals, service, servers=1, room=None):
        self.arrivals = _as_number(arrivals, "the rate")
        if self.arrivals <= 0:
            raise ValueError("the rates must be above 0")
        self._X = service if isinstance(service, RandomVariable) else None
        self._endless = isinstance(servers, _Infinity) or isinstance(servers, float) and servers == float("inf")
        self.servers = servers if self._endless else _count_of(servers, "servers", 1)
        self.room = None if room is None else _count_of(room, "room", 1)
        if self._X is not None:
            if self._X.support()[0] < 0 or not self._X.mean() > 0:
                raise ValueError("the time to serve someone must be above 0")
            if (self.servers != 1 or room is not None) and not self._endless:
                raise ValueError("with a RandomVariable there are only formulas for one server and enough room")
            self.arrivals = _to_num(self.arrivals)
            self.service = 1 / self._X.mean()
        else:
            self.service = _as_number(service, "the rate")
            if self.service <= 0:
                raise ValueError("the rates must be above 0")
            if self._endless or not (isinstance(self.arrivals, Fraction) and isinstance(self.service, Fraction)):
                self.arrivals, self.service = _to_num(self.arrivals), _to_num(self.service)
        self._a = self.arrivals / self.service           # the work that comes, in servers (erlangs)
        if self._endless:
            if room is not None:
                raise ValueError("with endlessly many servers there is always room")
        elif self.room is not None:
            if self.room < self.servers:
                raise ValueError("there must be room for those who are served")
        elif self._a >= self.servers:
            raise ValueError(f"more come than can be served, so the queue gets longer and longer: {_short(self._a)} server"
                             f"{'s have' if self._a != 1 else ' has'} work, and there {'is' if self.servers == 1 else 'are'} {self.servers}")
        self._start()

    def _start(self):
        """How many are in line, and the chances of 0, 1, 2, ... customers as far as they have no simple formula."""
        a, c = self._a, self.servers
        one = a * 0 + 1
        with _Digits():
            if self._endless:
                self._line, self._lost = one * 0, one * 0
                return
            if self._X is not None:                      # Pollaczek and Khinchine
                self._line = self.arrivals ** 2 * self._X.moment(2) / (2 * (1 - a))
                self._lost = one * 0
                return
            w = [one]
            for n in range(1, (c if self.room is None else self.room) + 1):
                w.append(w[-1] * a / min(n, c))
            if self.room is None:
                r = a / c
                total = sum(w[1:c], w[0]) + w[c] / (1 - r) if c > 1 else w[0] + w[1] / (1 - r)
                self._line, self._lost = w[c] / total * r / (1 - r) ** 2, one * 0
            else:
                total = sum(w[1:], w[0])
                self._line = sum(((n - c) * v for n, v in enumerate(w) if n > c), one * 0) / total
                self._lost = w[-1] / total
            self._w = [v / total for v in w]

    @property
    def load(self):
        """How much of the time a server works. With endlessly many, how many servers work."""
        busy = self._a * (1 - self._lost)
        return _done(busy if self._endless else busy / self.servers)

    @property
    def waiting(self):
        """How many wait on average, without those who are served."""
        return _done(self._line)

    @property
    def customers(self):
        """How many are there on average, with those who are served."""
        return _done(self._line + self._a * (1 - self._lost))

    @property
    def waiting_time(self):
        """How long they wait on average before they are served."""
        return _done(self._line / (self.arrivals * (1 - self._lost)))

    @property
    def time(self):
        """How long they stay on average, with the time in which they are served."""
        return _done(self._line / (self.arrivals * (1 - self._lost)) + 1 / self.service)

    @property
    def chance_lost(self):
        """The chance that there is no room for someone (Erlang's formula B if nobody can wait)."""
        return _done(self._lost)

    @property
    def chance_to_wait(self):
        """The chance that someone who comes in has to wait (Erlang's formula C)."""
        if self._endless:
            return self._a * 0
        if self._X is not None:
            return _done(self._a)
        with _Digits():
            c = self.servers
            if self.room is None:
                out = self._w[c] / (1 - self._a / c)
            else:
                out = sum(self._w[c:-1], self._a * 0) / (1 - self._lost)
        return _done(out)

    def chance(self, n):
        """The chance that exactly n customers are there."""
        n = _count_of(n, "n")
        with _Digits():
            if self._endless:
                out = RandomVariable.poisson(self._a).pmf(n)
            elif self._X is not None:
                out = self._embedded(n)
            elif n < len(self._w):
                out = self._w[n]
            else:
                out = self._w[-1] * (self._a / self.servers) ** (n - self.servers) if self.room is None else self._a * 0
        return _done(out)

    def _embedded(self, n):
        """M/G/1: from the chances that k come while one is served."""
        rate, X = self.arrivals, self._X
        if X.is_discrete():
            pairs = list(X.chances().items())

            def come(k):
                out = Num(0)
                for t, p in pairs:
                    out += p * RandomVariable.poisson(rate * t).pmf(k) if t else p * (k == 0)
                return out
        else:
            from ..probability_theory.random_variables import expectation

            def come(k):
                f = 1
                for i in range(2, k + 1):
                    f *= i
                return expectation(exp(-rate * X) * (rate * X) ** k / f if k else exp(-rate * X))
        a = [come(k) for k in range(n + 1)]
        pi = [1 - self._a]
        for k in range(n):
            pi.append((pi[k] - pi[0] * a[k] - sum((pi[j] * a[k + 1 - j] for j in range(1, k + 1)), Num(0))) / a[0])
        return Num(f"{pi[n]:.10}")

    def chance_to_wait_longer(self, time):
        """The chance that someone waits longer than this time, for exponential times and enough room."""
        if self._endless:
            return Num(0)
        if self._X is not None or self.room is not None:
            raise ValueError("there is only a formula for this with exponential times and enough room")
        time = _positive_number(time, "the time", zero=True)
        with _Digits():
            out = _to_num(self.chance_to_wait) * exp(-_to_num(self.servers * self.service - self.arrivals) * time)
        return out + 0

    def process(self):
        """The number of customers as a BirthDeathProcess."""
        if self._X is not None:
            raise ValueError("this needs exponential times")
        come, serve, c = _to_num(self.arrivals), _to_num(self.service), self.servers
        return BirthDeathProcess(come, (lambda n: n * serve) if self._endless else (lambda n: min(n, c) * serve), most=self.room)

    def simulate(self, customers, seed=None):
        """What happens to this many customers, one after the other: a list of (when it comes, when it is served, when it leaves). The first one comes to an empty
        shop. Those who find no room are left out."""
        rng, now, out = _randomness(seed), 0.0, []
        count, rate = _count_of(customers, "customers"), float(_to_num(self.arrivals))
        times = None
        if self._X is not None:
            if self._X.is_discrete():
                pairs = list(self._X.chances().items())
                pick, values = _Picker([p for _, p in pairs]), [float(v) for v, _ in pairs]
                times = (values[pick(rng)] for _ in range(count))
            else:
                times = map(float, self._X.sample(count))
        else:
            speed = float(_to_num(self.service))
            times = (rng.expovariate(speed) for _ in range(count))
        free, there = [] if self._endless else [0.0] * self.servers, []
        for _ in range(count):
            now += rng.expovariate(rate)
            while there and there[0] <= now:
                heapq.heappop(there)
            if self.room is not None and len(there) >= self.room:
                continue
            begin = now if self._endless else max(now, heapq.heappop(free))
            end = begin + next(times)
            if not self._endless:
                heapq.heappush(free, end)
            heapq.heappush(there, end)
            out.append((now, begin, end))
        return out

    def __repr__(self):
        kind = f"M/{'M' if self._X is None else 'G'}/{'inf' if self._endless else self.servers}{'' if self.room is None else f'/{self.room}'}"
        return f"<{kind} queue: {_short(self.customers)} customer{'' if self.customers == 1 else 's'} on average, who wait for {_short(self.waiting_time)}>"


class QueueNetwork:
    """Several queues, where customers go from one to the next (Jackson).

    Parameters
    ----------
    arrivals : list or dict
        How many come from outside to each queue for each unit of time.
    services : list or dict
        How many one server can serve there.
    routes : Matrix, list of list or dict
        routes[i][j] is the chance to go on to j after i. What is missing to 1 is the chance to leave.
    servers : list or dict, optional
        How many servers each queue has, one if you leave it out.

    Raises
    ------
    ValueError
        If customers can never leave, or a queue gets longer and longer.

    See Also
    --------
    Queue : One of them.

    Notes
    -----
    In the long run each one behaves as if it were alone, and the numbers in them are independent at any moment. Use dicts to give them names.

    Examples
    --------
    One in ten things has to go back to the workshop after the check:

    >>> factory = QueueNetwork({"make": 3}, {"make": 5, "check": 6}, {"make": {"check": 1}, "check": {"make": "0.1"}})
    >>> factory.rates
    {'make': Fraction(10, 3), 'check': Fraction(10, 3)}
    >>> factory.customers, factory.time
    (Fraction(13, 4), Fraction(13, 12))
    >>> factory["make"]
    <M/M/1 queue: 2 customers on average, who wait for 2/5>
    """

    def __init__(self, arrivals, services, routes, servers=None):
        names = list(services) if isinstance(services, dict) else list(range(len(services)))

        def listed(v, default):
            if isinstance(v, dict):
                if set(v) - set(names):
                    raise ValueError("every queue needs a service")
                return [v.get(s, default) for s in names]
            v = list(v)
            if len(v) != len(names):
                raise ValueError("all lists must have a number for each queue")
            return v
        come, serve = [_as_number(v, "a rate") for v in listed(arrivals, 0)], [_as_number(v, "a rate") for v in listed(services, 0)]
        if isinstance(routes, dict):
            routes = [listed(routes.get(s, {}), 0) for s in names]
        rows = [[_as_number(v) for v in listed(row, 0)] for row in getattr(routes, "entries", routes)]
        if len(rows) != len(names) or any(v < 0 for row in rows for v in row) or any(sum(map(_to_num, row), Num(0)) > 1 + Num("1e-15") for row in rows):
            raise ValueError("the routes must be chances, and those from one queue can't add up to more than 1")
        if any(v < 0 for v in come) or not any(come):
            raise ValueError("someone must come from outside, and no rate can be below 0")
        count = listed(servers, 1) if servers is not None else [1] * len(names)
        rows, come = _alike_network(rows, come, serve)
        n = range(len(names))
        try:
            with _Digits():
                flow = [_done(v) for v in _solve([[(i == j) - rows[j][i] for j in n] for i in n], come)]
        except ZeroDivisionError:
            raise ValueError("some customers can never leave") from None
        self._come = come
        self.rates = dict(zip(names, flow))
        self.queues = {}
        for name, f, s, c in zip(names, flow, serve, count):
            if f:
                try:
                    self.queues[name] = Queue(f, s, c)
                except ValueError as problem:
                    raise ValueError(f"queue {name!r}: {problem}") from None

    def __getitem__(self, name):
        return self.queues[name]

    @property
    def customers(self):
        """How many are in all queues together on average."""
        values = [q.customers for q in self.queues.values()]
        return sum(values[1:], values[0])

    @property
    def time(self):
        """How long someone stays on average, from coming in to leaving."""
        return _done(self.customers / sum(self._come[1:], self._come[0]))

    def chance(self, *numbers):
        """The chance that there are exactly these numbers in the queues, in their order."""
        if len(numbers) != len(self.rates):
            raise ValueError(f"give a number for each of the {len(self.rates)} queues")
        out = Fraction(1)
        for name, n in zip(self.rates, numbers):
            p = self.queues[name].chance(n) if name in self.queues else Fraction(int(n == 0))
            out = out * p if isinstance(p, Fraction) == isinstance(out, Fraction) else _to_num(out) * _to_num(p)
        return out

    def __repr__(self):
        n = len(self.rates)
        return f"<network of {n} queue{'s' * (n > 1)}: {_short(self.customers)} customers on average, who stay for {_short(self.time)}>"


def _alike_network(rows, come, serve):
    new = _alike_rows(rows + [come, serve])
    return new[:len(rows)], new[len(rows)]
