"""Sliders: numbers you can change while the plot is on the screen."""

from ..core.expressions import Expr
from ..core.num import Num
from ..core.state import _Live, _tracing

__all__ = []


def _real(x, what="this"):
    """x, a number of any kind or a Slider, as an ordinary float."""
    if isinstance(x, str) or not isinstance(x, (int, float, Num, _Live)):
        x = Num(x)
    try:
        value = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a real number, not {x}") from None
    if value != value or abs(value) == float("inf"):
        raise ValueError(f"{what} must be a finite number")
    return value


class Slider(_Live):
    """A number to use in the functions of a plot. Plot.slider() makes these.

        a = p.slider("a", 1, low=0, high=5)
        p.function(lambda x: sin(a*x))

    a.value is the number now. The page changes it, and so can you: a.value = 2
    """

    __slots__ = ("name", "low", "high", "step", "loop", "how", "unit", "choices", "_value", "_changed")

    def __init__(self, name, value, low, high, step, changed, loop=False):
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"{name!r} can't be a name, use something like 'a'")
        value = _real(value, "a slider's value")
        if low is None:
            low = min(2 * value, 0) if value else -10
        if high is None:
            high = max(2 * value, 0) if value else 10
        low, high = _real(low, "low"), _real(high, "high")
        if not low < high:
            raise ValueError("low must be less than high")
        if not low <= value <= high:
            raise ValueError(f"the value of {name} must be from {low:g} to {high:g}")
        step = float(f"{(high - low) / 500:.0e}") if step is None else _real(step, "step")
        if step <= 0:
            raise ValueError("step must be more than 0")
        self.name, self.low, self.high, self.step = name, low, high, step
        self.loop = bool(loop)           # does playing start again at low, or go back?
        self.unit, self.choices = "", None        # choices: names, and the value is the number of one
        self.how = "slider"              # None if something else made it, such as p.pde
        self._value, self._changed = value, changed

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        self._value = _real(value, "a slider's value")
        self._changed()

    @property
    def _written_name(self):
        """What a saved program calls it."""
        return self.name if self.how else f'p.sliders["{self.name}"]'

    def _now(self):
        # In a formula it is like an unknown function with no inputs, so derivatives
        # treat it as a constant.
        return Expr("u", self.name, (), ()) if _tracing[0] else Num(self._value)

    def __repr__(self):
        return f"<slider {self.name} = {self._value:g}, from {self.low:g} to {self.high:g}>"

    def __float__(self):
        return self._value

    def __neg__(self):
        return -self._now()

    def __pos__(self):
        return +self._now()

    def __abs__(self):
        return abs(self._now())

    def __bool__(self):
        return bool(self._now())

    def __int__(self):
        return int(self._now())

    def __round__(self, places=None):
        return round(self._now(), places)

    def __getattr__(self, name):               # a.sqrt() and so on
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._now(), name)

    __hash__ = None


def _operator(name):
    def method(self, other):
        if isinstance(other, _Live):
            other = other._now()
        mine = self._now()
        if not isinstance(mine, type(other)) and isinstance(other, (int, float, complex)):
            other = Num(other)
        return getattr(mine, name)(other)
    method.__name__ = name
    return method


for _name in ("add", "sub", "mul", "truediv", "pow", "floordiv", "mod"):
    setattr(Slider, f"__{_name}__", _operator(f"__{_name}__"))
    setattr(Slider, f"__r{_name}__", _operator(f"__r{_name}__"))
for _name in ("lt", "le", "gt", "ge", "eq", "ne"):
    setattr(Slider, f"__{_name}__", _operator(f"__{_name}__"))
del _name
