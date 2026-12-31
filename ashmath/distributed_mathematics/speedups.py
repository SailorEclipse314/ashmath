"""How much faster many processors can be."""

from ..calculus.series import _infinite
from ..core.functions import floor, sqrt
from ..core.num import Num
from ..core.precision import _whole_number

__all__ = ["amdahl_speedup", "gustafson_speedup", "serial_fraction", "fit_scaling", "ScalingLaw"]


def _share(serial):
    serial = Num(serial)
    if not serial.is_real() or not 0 <= serial <= 1:
        raise ValueError("serial must be between 0 and 1: the share of the work that can't be split")
    return serial


def _cores(cores):
    cores = _whole_number(cores, "cores")
    if cores < 1:
        raise ValueError("cores must be 1 or more")
    return cores


def amdahl_speedup(serial, cores):
    """How many times as fast a fixed amount of work gets with more cores, by Amdahl's law.

    Parameters
    ----------
    serial : number
        The share of the time on one core, from 0 to 1, that goes to work which can't be split.
    cores : int or inf
        How many cores. inf gives the limit that no number of cores can pass.

    Returns
    -------
    Num
        ``1/(serial + (1 - serial)/cores)``.

    Raises
    ------
    ValueError
        If serial isn't between 0 and 1, or there is less than one core. Also for endlessly many cores without serial work.

    See Also
    --------
    gustafson_speedup : For work that grows with the number of cores.
    serial_fraction : The other way round, from a measured speedup.

    Examples
    --------
    If 5 percent of the work can't be split, 100 cores are less than 17 times as fast as one, and endlessly many only 20 times:

    >>> round(amdahl_speedup("0.05", 100), 2), amdahl_speedup("0.05", inf)
    (16.81, 20)
    """
    serial = _share(serial)
    if _infinite(cores) == 1:
        if not serial:
            raise ValueError("without serial work there is no limit")
        return 1 / serial
    return Num(_cores(cores)) / (1 + serial * (cores - 1))


def gustafson_speedup(serial, cores):
    """How many times as much work many cores do in the same time, by Gustafson's law.

    Parameters
    ----------
    serial : number
        The share of the time on all the cores, from 0 to 1, in which only one of them works.
    cores : int
        How many cores.

    Returns
    -------
    Num
        ``cores - serial*(cores - 1)``.

    Raises
    ------
    ValueError
        If serial isn't between 0 and 1, or there is less than one core.

    See Also
    --------
    amdahl_speedup : For a fixed amount of work.

    Notes
    -----
    Amdahl asks how much faster the same problem gets, and Gustafson how much larger a problem can be. More cores are usually bought for larger problems, and the part of the
    work that can't be split often doesn't grow with them.

    Examples
    --------
    >>> gustafson_speedup("0.05", 100)
    95.05
    """
    serial, cores = _share(serial), _cores(cores)
    return cores - serial * (cores - 1)


def serial_fraction(speedup, cores):
    """The share of the work that seems to be serial, from a measured speedup (the Karp-Flatt metric).

    Parameters
    ----------
    speedup : number
        The time on one core divided by the time on all of them.
    cores : int
        How many cores, 2 or more.

    Returns
    -------
    Num
        ``(1/speedup - 1/cores)/(1 - 1/cores)``.

    Raises
    ------
    ValueError
        If there are fewer than 2 cores, or the speedup isn't positive.

    See Also
    --------
    amdahl_speedup : The other way round.
    fit_scaling : From several measurements.

    Notes
    -----
    If it stays the same for more and more cores, some work can't be split. If it grows, the cores lose time by talking to each other or waiting.

    Examples
    --------
    >>> round(serial_fraction("3.4", 4), 4)
    0.0588
    """
    speedup, cores = Num(speedup), _cores(cores)
    if cores < 2:
        raise ValueError("this needs 2 cores or more")
    if not speedup.is_real() or speedup <= 0:
        raise ValueError("the speedup must be above 0")
    return (1 / speedup - Num(1) / cores) / (1 - Num(1) / cores)


class ScalingLaw:
    """How the speedup depends on the number of cores, with work that can't be split and with cores that disturb each other (Gunther's law).

    Parameters
    ----------
    serial : number
        The share of the work that can't be split, or that the cores wait in line for.
    crosstalk : number, optional
        How much time each pair of cores costs, because they have to agree about something. With 0 this is Amdahl's law.
    one_core : number, optional
        The time that the work takes on one core.

    Raises
    ------
    ValueError
        If a number is below 0.

    See Also
    --------
    fit_scaling : From measured times.
    amdahl_speedup : Without crosstalk.

    Notes
    -----
    The speedup on n cores is ``n/(1 + serial*(n - 1) + crosstalk*n*(n - 1))``. With crosstalk it has a highest point, and more cores than that make everything slower.

    Examples
    --------
    >>> law = ScalingLaw("0.02", "0.0005")
    >>> law.best_cores
    44
    >>> round(law.speedup(44), 2), round(law.speedup(200), 2)
    (15.68, 8.04)
    """

    def __init__(self, serial, crosstalk=0, one_core=1):
        self.serial, self.crosstalk, self.one_core = Num(serial), Num(crosstalk), Num(one_core)
        if self.serial < 0 or self.crosstalk < 0 or self.one_core <= 0:
            raise ValueError("serial and crosstalk must be 0 or more, and one_core above 0")

    def speedup(self, cores):
        """How many times as fast as one core this many are."""
        n = _cores(cores)
        return n / (1 + self.serial * (n - 1) + self.crosstalk * n * (n - 1))

    def time(self, cores):
        """How long the work takes on this many cores."""
        return self.one_core / self.speedup(cores)

    @property
    def best_cores(self):
        """The number of cores with the largest speedup, or None if more are always better."""
        if not self.crosstalk:
            return None if self.serial < 1 else 1
        if self.serial >= 1:
            return 1
        n = int(floor(sqrt((1 - self.serial) / self.crosstalk)))
        return max((k for k in (n, n + 1) if k), key=self.speedup)

    def __repr__(self):
        return f"<speedup law with {100 * self.serial:.3}% serial work and crosstalk {self.crosstalk:.3}>"


def fit_scaling(cores, times):
    """The law that fits measured times on different numbers of cores best.

    Parameters
    ----------
    cores : list of int
        The numbers of cores, at least two different ones besides 1.
    times : list of numbers
        How long the same work took on each.

    Returns
    -------
    ScalingLaw
        Its .best_cores and .speedup(n) say what to expect for other numbers.

    Raises
    ------
    ValueError
        If the lists don't fit together, or there are too few numbers.

    See Also
    --------
    serial_fraction : From one measurement.

    Notes
    -----
    By the law, the time on n cores is ``a/n + b*(n - 1)/n + c*(n - 1)``. That is linear in a, b and c, so it takes the least squares of the relative errors, where none
    may be below 0.

    Examples
    --------
    >>> law = fit_scaling([1, 2, 4, 8, 16], [100, "53.5", "31.75", "23.875", "25.9375"])
    >>> law
    <speedup law with 5% serial work and crosstalk 0.01>
    >>> law.best_cores
    10
    """
    from ..linear_algebra.decompositions import least_squares
    from ..core.matrix import Matrix
    from ..core.vector import Vector
    ns, ts = [_cores(n) for n in cores], [Num(t) for t in times]
    if len(ns) != len(ts):
        raise ValueError("there must be a time for each number of cores")
    if any(not t.is_real() or t <= 0 for t in ts):
        raise ValueError("the times must be above 0")
    if len(set(ns)) < 3:
        raise ValueError("this needs times for at least 3 different numbers of cores")
    columns = [[1 / (n * t) for n, t in zip(ns, ts)], [Num(n - 1) / n / t for n, t in zip(ns, ts)], [(n - 1) / t for n, t in zip(ns, ts)]]
    best = None
    for used in ((0, 1, 2), (0, 1), (0, 2), (0,)):                # the least squares with nothing below 0
        found = least_squares(Matrix.from_columns(*[Vector(columns[k]) for k in used]), Vector([1] * len(ns)))
        if any(v < -Num(10) ** (10 - Num.precision) for v in found):
            continue
        parts = dict(zip(used, found))
        error = sum((sum(parts[k] * columns[k][i] for k in used) - 1) ** 2 for i in range(len(ns)))
        if best is None or error < best[0] * (1 - Num("1e-9")) - Num(10) ** (10 - 2 * Num.precision):
            best = error, parts
    parts = best[1]
    one = parts[0]
    return ScalingLaw(max(parts.get(1, Num(0)), Num(0)) / one, max(parts.get(2, Num(0)), Num(0)) / one, one)
