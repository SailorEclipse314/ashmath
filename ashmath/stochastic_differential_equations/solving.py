"""One path of a stochastic differential equation, with steps so small that it has the error you want."""

from bisect import bisect_right

from ..calculus.float_code import _TROUBLE
from ..core.float_functions import isfinite, sqrt as _root
from ..core.num import Num
from ..stochastic_calculus.ito_processes import ItoProcess
from ..stochastic_processes.chances import _count_of, _positive_number
from .methods import _commutes, _is_stiff, _stepping
from .noises import BrownianPath

__all__ = ["SDEPath", "solve_sde"]

_METHODS = "euler", "milstein", "implicit", "tamed"


class SDEPath:
    """One random path that solves a stochastic differential equation, as solve_sde gives it.

    See Also
    --------
    solve_sde : How to get one.

    Notes
    -----
    ``path(t)`` is the value at t, a float or a tuple. Between two steps it is on the straight line. ``path.points`` is the list of (t, X), or of (t, X, Y, ...), and
    you can give it to Plot.points. ``path.noise`` is the BrownianPath, ``path.steps`` how many steps were made, ``path.method`` how, and ``path.error`` about how far
    off the points are at most, or None if you chose the number of steps.

    Examples
    --------
    >>> path = solve_sde(ItoProcess.geometric("0.1", "0.4"), 1, start=1, error="0.001", seed=1)
    >>> W = path.noise(1)
    >>> abs(path(1) - exp(Num("0.1") - Num("0.08") + Num("0.4")*W)) < 0.002
    True
    >>> path(0), path.error <= 0.001
    (1.0, True)
    """

    def __init__(self, points, noise, method, error):
        self.points, self.noise, self.method, self.error = points, noise, method, error
        self.steps = len(points) - 1
        self._times = [p[0] for p in points]

    def __call__(self, t):
        t = float(Num(t))
        if not 0 <= t <= self._times[-1]:
            raise ValueError(f"this path goes from 0 to {self._times[-1]:.6g}")
        k = min(bisect_right(self._times, t), self.steps)
        a, b = self.points[k - 1], self.points[k]
        part = (t - a[0]) / (b[0] - a[0])
        out = tuple(u + part * (v - u) for u, v in zip(a[1:], b[1:]))
        return out[0] if len(out) == 1 else out

    def __repr__(self):
        return f"<random path to t = {self._times[-1]:.6g} with {self.steps} steps (method: {self.method})" + (">" if self.error is None else f", error about {self.error:.1g}>")


def _checked_process(process):
    if not isinstance(process, ItoProcess):
        raise TypeError("the equation must be an ItoProcess, like ItoProcess(lambda t, x: -x, 1)")
    process._needs_numbers()
    return process


def solve_sde(process, time, start, error=None, steps=None, seed=None, method=None, noise=None):
    """Solve a stochastic differential equation along one random path, with the error that you want.

    Parameters
    ----------
    process : ItoProcess
        The equation dX = drift dt + diffusion dW, with any number of variables and Brownian motions.
    time : number
        How long.
    start : number or list
        Where X begins at the time 0.
    error : number, optional
        How far off the path may be. 0.01 if you leave out this and steps.
    steps : int, optional
        A fixed number of steps in place of an error.
    seed : int, optional
        The same seed gives the same path.
    method : {"milstein", "implicit", "tamed", "euler"}, optional
        How to make the steps. Without it, "implicit" is taken for stiff equations, and "milstein" for all others.
    noise : BrownianPath, optional
        The Brownian motions, if you want to choose them, for example with correlations or the same for two equations.

    Returns
    -------
    SDEPath
        The path, which you can call.

    Raises
    ------
    ArithmeticError
        If more than 2**18 steps would be needed, or the path blows up.
    ValueError
        If the arguments don't fit together.

    See Also
    --------
    ItoProcess.sample : Many values at one time, with a fixed number of steps.
    multilevel_monte_carlo : Averages.
    JumpDiffusion : With sudden jumps.
    solve_ode : Without noise.

    Notes
    -----
    The number of steps is doubled, always with the same noise, until the path stays where it is. With Milstein's method each doubling halves the error. If several
    motions push in ways that depend on their order, only four times as many steps do.

    An equation is stiff if something in it dies out very fast. The usual methods then need tiny steps, or they blow up. The implicit method asks for the drift at the end
    of the step, which it finds with Newton's method. "tamed" never makes a large step because of the drift, for drifts such as -x**3 that grow quickly.

    Examples
    --------
    >>> X = ItoProcess(lambda t, x: x - x**3, "0.5")
    >>> path = solve_sde(X, 10, start=0, error="0.001", seed=1)
    >>> path.method, path.error <= 0.001
    ('milstein', True)

    A sensor that follows a random temperature 1000 times faster than that changes:

    >>> Y = ItoProcess(lambda t, x, y: [-x, 1000*(x - y)], lambda t, x, y: [1, 0])
    >>> path = solve_sde(Y, 2, start=[1, 0], error="0.02", seed=2)
    >>> path.method, path.steps < 20000
    ('implicit', True)
    """
    X = _checked_process(process)
    end, x = float(_positive_number(time, "the time")), [float(v) for v in X._start(start)]
    if error is not None and steps is not None:
        raise ValueError("give an error or a number of steps, not both")
    if method not in (None, *_METHODS):
        raise ValueError(f"method must be one of {', '.join(_METHODS)}")
    if noise is None:
        noise = BrownianPath(X.motions, seed)
    elif seed is not None:
        raise ValueError("a noise that is given has its own seed")
    elif not isinstance(noise, BrownianPath) or noise.motions != X.motions:
        raise ValueError(f"the noise must be a BrownianPath with {X.motions} motion{'s' * (X.motions > 1)}")
    count = _count_of(steps, "steps", 1) if steps is not None else 64
    if method is None:
        method = "implicit" if _is_stiff(X, x, end / max(count, 64)) else "milstein"
    step = _stepping(X, method)

    def walked(count):
        """The points for this many steps, or None if they blow up."""
        h, here, out = end / count, x, [(0.0, *x)]
        times = [end * k / count for k in range(count + 1)]
        values = noise.at(times)
        try:
            for t, new, u, v in zip(times, times[1:], values, values[1:]):
                here = step(t, here, h, [b - a for a, b in zip(u, v)])
                out.append((new, *here))
        except _TROUBLE:
            return None
        return out if all(map(isfinite, here)) else None
    if steps is not None:
        points = walked(count)
        if points is None:
            raise ArithmeticError("the path blows up, or came to a place where the equation has no value. More steps or the implicit method can help")
        return SDEPath(points, noise, method, None)
    goal = float(_positive_number(error if error is not None else "0.01", "the error"))
    # What is still missing after the last doubling, compared with what that changed
    rest = 1.0 if method != "euler" and _commutes(X) else 1 / (_root(2) - 1)
    points, before = walked(count), float("inf")
    while count < 2 ** 18:
        count *= 2
        new = walked(count)
        if new is not None and points is not None:
            moved = max(abs(a - b) for p, q in zip(points, new[::2]) for a, b in zip(p[1:], q[1:]))
            about = rest * max(moved, before / 3 if before < float("inf") else 0.0)
            if about <= goal:
                return SDEPath(new, noise, method, about)
            before = moved
        points = new
    if points is None:
        raise ArithmeticError("the path blows up, or came to a place where the equation has no value")
    raise ArithmeticError(f"this needs too many steps. With {count} of them, the error is about {rest * before:.1g}")
