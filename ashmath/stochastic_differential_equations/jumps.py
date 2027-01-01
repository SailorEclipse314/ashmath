"""Processes that also jump at random times."""

from ..calculus.float_code import _float_function, _NoCode, _TROUBLE
from ..core.expressions import _arity, _evaluate, _Formula, _K, _put, _simplify, Expr
from ..core.float_functions import comb, isfinite
from ..core.functions import exp
from ..core.num import Num
from ..core.vector import _is_function
from ..probability_theory.formulas import _ids
from ..probability_theory.random_variables import expectation, RandomVariable
from ..statistics import samples
from ..stochastic_calculus.ito_formulas import _polynomial, _slope, _traced
from ..stochastic_calculus.ito_processes import _in_variable, ItoProcess
from ..stochastic_processes.chances import _count_of, _Digits, _done, _positive_number, _randomness
from .methods import _stepping
from .solving import _checked_process, _METHODS

__all__ = ["JumpDiffusion"]


class JumpDiffusion:
    """A random process that moves like an ItoProcess, and jumps at random times.

    Parameters
    ----------
    process : ItoProcess
        What happens between the jumps.
    rate : number or function
        How many jumps there are in one unit of time on average. It can be a function of the time, or of the time and X.
    size : RandomVariable or number
        How large each jump is, z. The jumps don't depend on each other.
    jump : function, optional
        What a jump of size z adds, as a function of X and z, or of t, X and z. For several variables it gives a list. Without it, z itself is added.
    most : number, optional
        If rate is a function: a number that the rate never gets above.

    Raises
    ------
    ValueError
        If these don't fit together.

    See Also
    --------
    ItoProcess : Without jumps.
    PoissonProcess : Only the times of the jumps.

    Notes
    -----
    The process is dX = drift dt + diffusion dW + jump(X, z) dN, where N counts the jumps.

    `JumpDiffusion.merton` is a stock that sometimes crashes.

    Examples
    --------
    Something that is pulled back to 0, and gets a kick of 1 about twice in one unit of time:

    >>> X = JumpDiffusion(ItoProcess(lambda t, x: -x, "0.5"), rate=2, size=1)
    >>> X.mean(1, start=0), 2*(1 - exp(-1))
    (1.2642411176571153568089524596770782651083777379365, 1.2642411176571153568089524596770782651083777379365)
    >>> X.variance(1, start=0)
    0.97274780635881072161925056815595504616641451085173
    >>> path = X.simulate(5, 0, seed=1)
    >>> len(X.jump_times(path))
    8
    """

    def __init__(self, process, rate, size, jump=None, most=None):
        self.process, self.n = _checked_process(process), process.n
        self.size = size if isinstance(size, RandomVariable) else Num(size)
        n = self.n
        self._varies = _is_function(rate)
        if self._varies:
            if _arity(rate) not in (1, n + 1):
                raise ValueError("the rate is a number, a function of the time, or one of the time and X")
            if most is None:
                raise ValueError("if the rate is a function, say what it never gets above: most=...")
            self.rate, self._most, self._timed = rate, float(_positive_number(most, "most")), _arity(rate) == 1
        else:
            self.rate = _positive_number(rate, "the rate", zero=True)
            self._most = float(self.rate)
        if jump is None:
            if n > 1:
                raise ValueError("for several variables, say what a jump does: jump=lambda x, y, z: [z, 0]")
            trees = [Expr("x", 2)]
        else:
            count = _arity(jump) if _is_function(jump) else 0
            if count not in (n + 1, n + 2):
                raise ValueError(f"jump must be a function of {', '.join(process.names[1:])} and z, or of the time too")
            trees = _traced(jump, count, "the jump")
            trees = trees if isinstance(trees, list) else [trees]
            if len(trees) != n or any(isinstance(v, list) for v in trees):
                raise ValueError(f"a jump must give {n} number{'s' * (n > 1)}")
            if count == n + 1:
                trees = [_put(v, [Expr("x", k + 1) for k in range(n + 1)], {}) for v in trees]
        self._jump = [_simplify(v) for v in trees]        # in the places t, x, ..., z
        try:
            self._leap = _float_function(self._jump, n + 2)
        except _NoCode:
            raise ValueError("the jump has a function that random paths can't work with") from None

    @classmethod
    def merton(cls, mu, sigma, rate, mean, sd):
        """Merton's model for the price of a stock. Between the jumps it is like ItoProcess.geometric. A jump multiplies it with exp(z), where z is normal with this mean and
        sd. On average the price grows like exp(mu*t), jumps included."""
        mu, sigma, rate, mean, sd = Num(mu), Num(sigma), Num(rate), Num(mean), Num(sd)
        away = rate * (exp(mean + sd * sd / 2) - 1)
        return cls(ItoProcess.geometric(mu - away, sigma), rate, RandomVariable.normal(mean, sd) if sd else mean, lambda x, z: x * (exp(z) - 1))

    # ----- paths -----

    def _sizes(self, rng):
        """Endless random sizes, as floats."""
        if not isinstance(self.size, RandomVariable):
            while True:
                yield float(self.size)
        while True:
            old = samples._generator[0]
            samples.set_seed(rng.getrandbits(64))
            try:
                row = self.size.sample(32)
            finally:
                samples._generator[0] = old
            yield from map(float, row)

    def _walk(self, step, x, end, steps, rng, sizes, keep=None):
        h, now, gauss, motions, most = end / steps, 0.0, rng.gauss, range(self.process.motions), self._most
        next_jump = rng.expovariate(most) if most else float("inf")
        k = 0
        try:
            while k < steps:
                goal = (k + 1) * h if k + 1 < steps else end
                jumps = next_jump < goal
                if jumps:
                    goal = next_jump
                else:
                    k += 1
                if goal > now:
                    s = goal - now
                    x = step(now, x, s, [gauss(0.0, s ** 0.5) for _ in motions])
                    now = goal
                    if keep is not None:
                        keep.append((now, *x))
                if jumps:
                    next_jump = now + rng.expovariate(most)
                    if self._varies:
                        rate = float(self.rate(now) if self._timed else self.rate(now, *x))
                        if not 0 <= rate <= most * (1 + 1e-12):
                            raise ValueError(f"the rate is {rate:.6g} at t = {now:.6g}, but it must be from 0 to {most:.6g}")
                        if rng.random() * most >= rate:
                            continue
                    x = [a + b for a, b in zip(x, self._leap(now, *x, next(sizes)))]
                    if keep is not None:
                        keep.append((now, *x))
        except _TROUBLE as problem:
            if isinstance(problem, ValueError) and "the rate is" in str(problem):
                raise
            raise ArithmeticError("the path blows up, or came to a place where the equation has no value") from None
        if not all(map(isfinite, x)):
            raise ArithmeticError("the path gets infinitely large. More steps can help")
        return x

    def _prepared(self, time, start, steps, seed, method):
        if method not in (None, *_METHODS):
            raise ValueError(f"method must be one of {', '.join(_METHODS)}")
        rng = _randomness(seed)
        return (_stepping(self.process, method or "milstein"), [float(v) for v in self.process._start(start)], float(_positive_number(time, "the time")),
                _count_of(steps, "steps", 1), rng, self._sizes(rng))

    def simulate(self, time, start, steps=1000, seed=None, method=None):
        """A random path: a list of (time, X) or (time, X, Y, ...), as floats. A jump is there as two points with the same time. The jumps are at their exact times,
        not only at the steps. The methods are those of solve_sde."""
        step, x, end, steps, rng, sizes = self._prepared(time, start, steps, seed, method)
        out = [(0.0, *x)]
        self._walk(step, x, end, steps, rng, sizes, out)
        return out

    def sample(self, time, start, count, steps=100, seed=None, method=None):
        """Random values of X at this time, from this many paths, as a list of floats, or of tuples."""
        step, x, end, steps, rng, sizes = self._prepared(time, start, steps, seed, method)
        ends = [self._walk(step, x, end, steps, rng, sizes) for _ in range(_count_of(count, "count", 1))]
        return [v[0] for v in ends] if self.n == 1 else [tuple(v) for v in ends]

    @staticmethod
    def jump_times(path):
        """The times at which a path from simulate jumps."""
        return [a[0] for a, b in zip(path, path[1:]) if a[0] == b[0]]

    # ----- averages -----

    def _moments(self, time, start, most):
        """The averages of X, X**2, ... at this time."""
        if self.n != 1 or self._varies:
            raise ValueError("there are formulas only for one variable and a rate that is a number. .sample works for all")
        X, time, (x0,) = self.process, _positive_number(time, "the time", zero=True), self.process._start(start)
        a, s = _polynomial(X._a[0], [1]), _polynomial(X._spread[0][0], [1])
        jump = self._jump[0]
        grow = _slope(jump, 1)
        if a is None or s is None or max(a, default=(0,)) > (1,) or max(s, default=(0,)) > (2,) or _ids(grow) & {0, 1} or 0 in _ids(jump):
            raise ValueError("there is no formula for this average. .sample gives random values")
        z = self.size
        add, times = (_Formula(_put(v, [_K(0), _K(0), Expr("x", 0)], {}), ["z"]) for v in (jump, grow))

        def average(i, j):
            """The average of (what is added)**i * (1 + what it is multiplied with)**j."""
            both = _Formula(_simplify((add.tree ** i if i else _K(1)) * ((1 + times.tree) ** j if j else _K(1))), ["z"])
            if not _ids(both.tree):
                return Num(_evaluate(both.tree, [], {}))
            return Num(expectation(_in_variable(both, z))) if isinstance(z, RandomVariable) else both(z)
        from ..core.matrix import Matrix
        from ..linear_algebra.decompositions import expm
        with _Digits(20):
            rows = [[Num(0)] * (most + 1) for _ in range(most + 1)]
            for p in range(1, most + 1):
                for (k,), c in a.items():
                    rows[p][p - 1 + k] += p * c
                for (k,), c in s.items():
                    if p > 1:
                        rows[p][p - 2 + k] += p * (p - 1) * c / 2
                for i in range(p + 1):                    # (x + jump)**p - x**p
                    rows[p][p - i] += self.rate * comb(p, i) * average(i, p - i)
                rows[p][p] -= self.rate
            E = expm(Matrix([[v * time for v in row] for row in rows])).entries if time else Matrix.identity(most + 1).entries
            begin = [Num(1)]
            for _ in range(most):
                begin.append(begin[-1] * x0)
            return [sum((e * b for e, b in zip(row, begin)), Num(0)) for row in E]

    def mean(self, time, start):
        """The average of X at this time. It is exact if the drift and the jumps are linear in X."""
        return _done(self._moments(time, start, 1)[1])

    def variance(self, time, start):
        """The variance of X at this time, if the drift and the jumps are linear in X and diffusion**2 is at most quadratic."""
        with _Digits(20):
            _, m, q = self._moments(time, start, 2)
            v = q - m * m
        return _done(v)

    def __repr__(self):
        name = self.process.names[1]
        rate = "a rate that changes" if self._varies else f"rate {self.rate}"
        what = f" of {_Formula(self._jump[0], [self.process.names[0], name, 'z']).text}" if self.n == 1 else ""
        return f"{repr(self.process)[:-1]} and jumps{what} with {rate}>"
