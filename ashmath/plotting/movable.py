"""Points that you can drag in the page, for use in functions."""

from .axes import ORDINARY
from .layers import _PointsLayer
from .sliders import _real, Slider

__all__ = []

_FAR = 1e300                 # these have no ends


class _MovablePoint(_PointsLayer):
    """Plot.point() makes these. .x and .y (and .z) are numbers for your functions."""

    follows = False

    def __init__(self, name, place, on, sliders, changed, moved, style):
        n = len(place) + (on is not None)
        self.name, self.on, self.numbers_of = name, on, []
        for letter, v in zip("xyz", place):
            slider = Slider(f"{name}_{letter}", _real(v, "a coordinate"), -_FAR, _FAR, 1.0, moved)
            slider.how = "point"
            self.numbers_of.append(slider)
        super().__init__([[s] for s in self.numbers_of] + [[0.0]] * (n - len(place)), changed,
                         dict({"size": 13}, **style))
        if on is not None:
            _real(on(*self.numbers_of), "the height of the graph")      # to see mistakes now

    def _coordinate(self, k):
        if k < len(self.numbers_of):
            return self.numbers_of[k]
        if self.on is not None and k == len(self.numbers_of):
            return self.on(*self.numbers_of)
        raise AttributeError("a point in a 2D plot has no z")

    x = property(lambda self: self._coordinate(0))
    y = property(lambda self: self._coordinate(1))
    z = property(lambda self: self._coordinate(2))

    def __iter__(self):
        return iter([self._coordinate(k) for k in range(self.dimensions)])

    @property
    def value(self):
        """The coordinates as they are now."""
        return tuple(self._now())

    @value.setter
    def value(self, place):
        place = [_real(v, "a coordinate") for v in place]
        if len(place) not in (len(self.numbers_of), self.dimensions):
            raise ValueError(f"{self.name} needs {len(self.numbers_of)} coordinates")
        for slider, v in zip(self.numbers_of, place):
            slider.value = v

    def _now(self):
        place = [s.value for s in self.numbers_of]
        if self.on is not None:
            try:
                place.append(_real(self.on(*self.numbers_of)))
            except (ArithmeticError, ValueError):       # the graph has no point here
                place.append(float("nan"))
        return place

    def _usual_text(self):
        return f"{self.name} ({', '.join(f'{v:.4g}' for v in self._now())})"

    def _places(self, axes):
        self.numbers = [[v] for v in self._now()]
        return super()._places(axes)

    def _deep_functions(self):
        return None

    def points(self, view, out):
        axes = view.get("axes", ORDINARY)
        return dict(super().points(dict(view, axes=axes), out), label=self.text())

    def about(self):
        # drag: the sliders that move with it, one for each axis that it can go along
        return dict(super().about(), drag=[s.name for s in self.numbers_of], name=self.name)
