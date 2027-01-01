"""FloatArray: long lists of ordinary floats, on all cores of the processor or on a graphics card."""

from array import array
from ctypes import c_uint64
from operator import index

from ..core import float_functions as floats
from ..core.expressions import Expr, _arity, _as_expr, _var_names
from ..core.num import Num
from ..core.state import _drawing, _naming, _tracing
from ..plotting.drawing import _float_steps
from ..stochastic_processes.chances import _count_of, _randomness
from . import opencl
from .devices import _device, _native
from .kernels import dot_program, ends_program, formula_program, places_program, random_program, sum_program
from .plain import apply_steps, random_floats

__all__ = ["FloatArray"]

_AT_ONCE = 1 << 24             # places in one program, because Windows stops those that take more than 2 seconds
_TOO_LARGE = "a number is too large for a float"
_PARTS = 1 << 14               # how many places of a card add up


class FloatArray:
    """A long list of ordinary floats that is worked out all at once, on every core or on a graphics card.

    Parameters
    ----------
    values : list of numbers
        Real numbers. They are rounded to 15 digits.
    device : str or ComputeDevice, optional
        "cpu", "gpu" or one from `compute_devices`. Without it, what `use_device` chose, which is the processor at first.
    single : bool, optional
        True keeps only 7 digits, which many graphics cards do far faster.

    Raises
    ------
    ValueError
        If a number isn't real, or if the device can't be used.
    MemoryError
        If a graphics card doesn't have enough memory.

    See Also
    --------
    use_device : Use the graphics card for all new arrays.
    parallel_map : Any function on several cores, with all digits.
    Matrix : With fast=True, for matrices of floats.

    Notes
    -----
    For arrays x and y of the same length on the same device, and a number k:

    * ``x + y``, ``x - y``, ``x*y``, ``x/y``, ``x**y``, ``-x`` and ``abs(x)`` work number by number, also with k in place of x or y.
    * `FloatArray.apply` does the same with a function of your own. That is faster than several steps with ``+`` and ``*``.
    * ``len(x)``, ``x[3]``, ``x[10:20]`` and a loop over x work as for a list. The numbers come out as Nums.

    Where a function has no real value, or one that is too large for a float, the array has NaN, Python's float for "not a number". Then sums raise an ArithmeticError.

    The numbers stay on the graphics card until you look at them. Sending them back and forth is slow, so make them there, with `FloatArray.spread` or
    `FloatArray.random`, and take only sums back.

    A card may differ from the processor in the last digit or two.

    Examples
    --------
    >>> x = FloatArray([1, 2, 3, 4])
    >>> x*x + 1
    FloatArray([2, 5, 10, 17])
    >>> x.apply(lambda x: exp(-x)).sum()
    0.571317431664653

    The integral of a function from its values at a million places:

    >>> t = FloatArray.spread(0, 1, 1000001)
    >>> y = t.apply(lambda t: exp(-t*t))
    >>> round((y.sum() - (y[0] + y[-1])/2)/1000000, 12)
    0.746824132812

    On a computer with a graphics card, the same is done there with ``FloatArray.spread(0, 1, 1000001, device="gpu")``.
    """

    __slots__ = ("_device", "_single", "_count", "_data")

    def __init__(self, values, device=None, single=None):
        if isinstance(values, FloatArray):
            data = values._bytes()
        else:
            numbers = array("d", [v if type(v) is float else _to_float(v) for v in values])
            if any(map(floats.isinf, numbers)):
                raise ValueError(_TOO_LARGE)
            data = numbers.tobytes()
        self._set(*_device(device, single), len(data) // 8, data)

    def _set(self, device, single, count, data):
        """data has bytes of doubles, or it is a Buffer on the card."""
        self._device, self._single, self._count = device, single, count
        if device._card and isinstance(data, bytes):
            if single:
                data = array("f", array("d", data)).tobytes()
            data = device._card.buffer(len(data), data)
        self._data = data

    def _like(self, data, count=None):
        """An array on the same device."""
        new = object.__new__(FloatArray)
        new._device, new._single, new._count, new._data = self._device, self._single, self._count if count is None else count, data
        return new

    @staticmethod
    def _empty(count, device, single):
        new = object.__new__(FloatArray)
        new._device, new._single = _device(device, single)
        new._count, new._data = _count_of(count, "count", 0), None
        return new

    # ---- making them ----

    @staticmethod
    def spread(a, b, count, device=None, single=None):
        """count numbers from a to b, all as far apart as the next ones. Both ends are in it.

        >>> FloatArray.spread(0, 1, 5)
        FloatArray([0, 0.25, 0.5, 0.75, 1])
        """
        a, b = _to_float(a), _to_float(b)
        places = FloatArray._empty(count, device, single)
        if places._count < 2:
            raise ValueError("count must be 2 or more")
        card = places._device._card
        if card:
            places._data = places._room()
            card.queue.run(places_program(places._single), [places._data], (places._count,))
        else:
            places._data = _native.array_places(places._count) if _native else array("d", range(places._count)).tobytes()
        return places._formula(_SPREAD, 9, {0: places._count - 1, 1: 1, 2: a, 3: b})

    @staticmethod
    def random(count, seed=None, device=None, single=None):
        """count random numbers between 0 and 1, all equally likely.

        The same seed gives the same numbers on every device, to as many digits as it has. Without one, `set_seed` decides. For other kinds of random numbers, use a formula. This gives a third of
        the volume of a cube, that of a pyramid:

        >>> x, y, z = [FloatArray.random(1000000, seed=k) for k in (1, 2, 3)]
        >>> round(x.apply(lambda x, y, z: (1 - sign(z - x))*(1 - sign(z - y))/4, y, z).mean(), 2)
        0.33
        """
        made = FloatArray._empty(count, device, single)
        start = _randomness(seed).getrandbits(64)
        card = made._device._card
        if card:
            made._data = made._room()
            if made._count:
                card.queue.run(random_program(made._single), [made._data, c_uint64(start)], (made._count,))
        else:
            made._data = _native.array_random(start, made._count) if _native else random_floats(start, made._count)
        return made

    def _room(self, count=None):
        """Memory on the card for as many numbers."""
        return self._device._card.buffer((4 if self._single else 8) * (self._count if count is None else count))

    # ---- looking inside ----

    @property
    def device(self):
        """The ComputeDevice where it is."""
        return self._device

    @property
    def digits(self):
        """15, or 7 with single=True."""
        return 7 if self._single else 15

    def to(self, device, single=None):
        """The same numbers on another device.

        >>> FloatArray([1, 2]).to("cpu")
        FloatArray([1, 2])
        """
        return FloatArray(self, device, single)

    def _bytes(self, start=0, stop=None):
        """The numbers from start to stop as bytes of doubles."""
        stop = self._count if stop is None else stop
        if not self._device._card:
            return self._data if stop - start == self._count else self._data[8 * start:8 * stop]
        size = 4 if self._single else 8
        data = self._data.read(size * start, size * (stop - start))
        return array("d", array("f", data)).tobytes() if self._single else data

    def floats(self):
        """The numbers as a list of Python's floats.

        >>> FloatArray([1, 2.5]).floats()
        [1.0, 2.5]
        """
        return array("d", self._bytes()).tolist()

    def _number(self, x):
        """A float as a Num, but NaN stays a float, because a Num is always a number."""
        return Num(f"{x:.{self.digits}g}") if floats.isfinite(x) else floats.nan

    def __len__(self):
        return self._count

    def __getitem__(self, i):
        if isinstance(i, slice):
            start, stop, step = i.indices(self._count)
            data = self._bytes(start, max(start, stop)) if step == 1 else array("d", self._bytes())[i].tobytes()
            new = object.__new__(FloatArray)
            new._set(self._device, self._single, len(data) // 8, data)
            return new
        k = index(i)
        k += self._count * (k < 0)
        if not 0 <= k < self._count:
            raise IndexError("there is no such place in the array")
        return self._number(array("d", self._bytes(k, k + 1))[0])

    def __iter__(self):
        return map(self._number, self.floats())

    def __repr__(self):
        texts = [str(x) for x in (self if self._count <= 8 else [self[0], self[1], self[2], self[-1]])]
        if self._count > 8:
            texts[3:3] = ["..."]
        where = f", {self._count} numbers" * (self._count > 8) + f" on {self._device.name}" * bool(self._device._card)
        return f"FloatArray([{', '.join(texts)}]{where})"

    __hash__ = None

    def __eq__(self, other):
        if not isinstance(other, FloatArray):
            return NotImplemented
        return self._count == other._count and self.floats() == other.floats()

    def __reduce__(self):      # for pickle and copy. A graphics card belongs to one process
        return FloatArray, (self.floats(), "cpu")

    # ---- calculating ----

    def _with(self, other):
        if not isinstance(other, FloatArray):
            raise TypeError("this needs another FloatArray")
        if other._count != self._count:
            raise ValueError(f"the arrays have different lengths: {self._count} and {other._count}")
        if other._device != self._device or other._single != self._single:
            raise ValueError("the arrays are on different devices, or have different digits. Move one with .to(...)")
        return other

    def _formula(self, steps, end, numbers=None, others=()):
        """The array of the results of a formula with these steps. numbers has the values of steps that are constants."""
        if numbers:
            steps = [("c", None, None, complex(numbers[k])) if k in numbers else step for k, step in enumerate(steps)]
        if any(kind == "c" and extra.imag for kind, _, _, extra in steps):
            raise ValueError("a FloatArray has only real numbers, but this formula has complex ones")
        inputs, card = [self] + list(others), self._device._card
        if not card:
            data = [x._data for x in inputs]
            return self._like(_native.array_apply(steps, end, data) if _native else apply_steps(steps, end, data))
        source, constants = formula_program(steps, end, len(inputs), self._single)
        out = self._room()
        if self._count:
            args = [x._data for x in inputs] + [out] + [opencl.real(c, self._single) for c in constants]
            for first in range(0, self._count, _AT_ONCE):
                card.queue.run(source, args, (min(_AT_ONCE, self._count - first),), first=first)
        return self._like(out)

    def apply(self, f, *others):
        """The array of f(x) for every number x in it.

        With more arrays, f gets a number from each: ``x.apply(f, y)`` has f(x[0], y[0]), f(x[1], y[1]) and so on.

        f is read once with symbols, as in `derivative`, and then works as a formula. So it can use ``+ - * / **``, ashmath's sqrt, exp, ln, sin and so on, abs, sign,
        floor, ceil, gamma and erf, but no ``if``. ``(1 + sign(x - y))/2`` is 1 where x > y and 0 where x < y.

        >>> x, y = FloatArray([1, 2, 3]), FloatArray([4, 5, 6])
        >>> x.apply(lambda x, y: x**2 + sqrt(y*y), y)
        FloatArray([5, 9, 15])

        A ValueError tells that f can't be written as a formula, or that a graphics card can't do it.
        """
        for other in others:
            self._with(other)
        steps, ends = _steps_of(f, 1 + len(others))
        return self._formula(steps, ends[0], others=others)

    def _operate(self, kind, other, turned=False):
        if isinstance(other, FloatArray):
            return self._formula([("var", 0, None, None), ("var", 1, None, None), (kind, 0, 1, None)], 2, others=[self._with(other)])
        if not isinstance(other, (int, float, Num)):
            return NotImplemented
        a, b = (1, 0) if turned else (0, 1)
        return self._formula([("var", 0, None, None), None, (kind, a, b, None)], 2, {1: _to_float(other)})

    def __add__(self, other):
        return self._operate("add", other)

    def __radd__(self, other):
        return self._operate("add", other, True)

    def __sub__(self, other):
        return self._operate("sub", other)

    def __rsub__(self, other):
        return self._operate("sub", other, True)

    def __mul__(self, other):
        return self._operate("mul", other)

    def __rmul__(self, other):
        return self._operate("mul", other, True)

    def __truediv__(self, other):
        return self._operate("div", other)

    def __rtruediv__(self, other):
        return self._operate("div", other, True)

    def __pow__(self, other):
        return self._operate("power", other)

    def __rpow__(self, other):
        return self._operate("power", other, True)

    def __neg__(self):
        return self._formula([("var", 0, None, None), ("neg", 0, None, None)], 1)

    def __abs__(self):
        return self._formula([("var", 0, None, None), ("abs", 0, None, None)], 1)

    # ---- adding up ----

    def _in_parts(self, source, others=()):
        """What the places of a card found, two numbers for each."""
        parts = min(self._count, _PARTS)
        out = self._room(2 * parts)
        self._device._card.queue.run(source(self._single), [self._data] + [x._data for x in others] + [out, c_uint64(self._count)], (parts,))
        return self._like(out, 2 * parts).floats()

    def _answer(self, x):
        if not floats.isfinite(x):
            raise ArithmeticError("a function had no real value somewhere in the array, or a number got too large")
        return self._number(x)

    def _total(self):
        if not self._count:
            return 0.0
        if self._device._card:
            return _added(self._in_parts(sum_program))
        return _native.array_sum(self._data) if _native else _added(array("d", self._data))

    def sum(self):
        """All numbers added up, with an error that hardly grows with their count.

        >>> FloatArray.spread(1, 100, 100).sum()
        5050
        """
        return self._answer(self._total())

    def mean(self):
        """The average.

        >>> FloatArray([1, 2, 6]).mean()
        3
        """
        if not self._count:
            raise ValueError("an empty array has no average")
        return self._answer(self._total() / self._count)

    def dot(self, other):
        """The sum of the products with the numbers of another array.

        >>> FloatArray([1, 2, 3]).dot(FloatArray([4, 5, 6]))
        32
        """
        self._with(other)
        if not self._count:
            return Num(0)
        if self._device._card:
            return self._answer(_added(self._in_parts(dot_program, [other])))
        if _native:
            return self._answer(_native.array_dot(self._data, other._data))
        return self._answer(_added([a * b for a, b in zip(array("d", self._data), array("d", other._data))]))

    def _ends(self):
        if not self._count:
            raise ValueError("an empty array has no smallest or largest number")
        if self._device._card:
            parts = self._in_parts(ends_program)
            return _ends_of(parts[::2])[0], _ends_of(parts[1::2])[1]
        return _native.array_ends(self._data) if _native else _ends_of(array("d", self._data))

    def min(self):
        """The smallest number.

        >>> FloatArray([3, 1, 2]).min()
        1
        """
        return self._answer(self._ends()[0])

    def max(self):
        """The largest number.

        >>> FloatArray([3, 1, 2]).max()
        3
        """
        return self._answer(self._ends()[1])


# a*(1 - t) + b*t, where t is the place divided by count - 1. The first four are put in later: count - 1, 1, a and b.
_SPREAD = [None, None, None, None, ("var", 0, None, None), ("div", 4, 0, None), ("sub", 1, 5, None), ("mul", 2, 6, None),
           ("mul", 3, 5, None), ("add", 7, 8, None)]


def _added(numbers):
    try:
        return floats.fsum(numbers)
    except (OverflowError, ValueError):
        return floats.nan


def _ends_of(numbers):
    return (floats.nan, floats.nan) if any(x != x for x in numbers) else (min(numbers), max(numbers))


def _to_float(x):
    if not isinstance(x, (int, float)):
        x = Num(x)
        if not x.is_real():
            raise ValueError("a FloatArray has only real numbers")
    try:
        x = float(x)
    except OverflowError:                    # an int
        raise ValueError(_TOO_LARGE) from None
    if floats.isinf(x):
        raise ValueError(_TOO_LARGE)
    return x


def _steps_of(f, n):
    """(steps, which are the answers) of a function of n numbers."""
    if not callable(f):
        raise TypeError("this needs a function")
    if _arity(f) not in (0, n):
        raise ValueError(f"the function takes {_arity(f)} numbers, but there are {n} arrays")
    old = Num.precision
    switches = (_tracing, _naming, _drawing)
    for switch in switches:
        switch[0] += 1
    try:
        tree = _as_expr(f(*[Expr("x", k) for k in range(n)]))
        problem = None
    except Exception as e:
        tree, problem = None, e
    finally:
        Num.precision = old
        for switch in switches:
            switch[0] -= 1
    if tree is not None:
        try:
            return _float_steps([tree], {}, n)
        except (KeyError, ValueError, OverflowError) as e:
            problem = e
    raise ValueError("this function can't be written as a formula, for example because it has an if. parallel_map takes any function") from problem
