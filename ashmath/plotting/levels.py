"""Layers that show where a function has which values: heat maps, equations and contours."""

from array import array

from ..core.float_functions import floor, log10
from ..core.num import Num
from ..core.state import _Live
from .axes import ORDINARY
from .drawing import _Data, _Function, _names_of, _Solution
from .layers import _CONTOURS, _CURVE, _ends, _EQUATION, _HEAT, Layer
from .sliders import _real

__all__ = []


class _FieldLayer(Layer):
    """A layer for a function of the places in the plot, or for data on a grid."""

    graph = False
    _step = 1.5                 # pixels for each value of a picture

    def _use(self, f, ranges, dimensions, sliders, smooth=True):
        """Take f, a function of x and y (and z), or rows of data."""
        self.dimensions, self.ranges = dimensions, list(ranges)
        if callable(f):
            self.inputs = len(_names_of(f))
            if self.inputs != dimensions and not (dimensions == 3 and self.inputs == 2):
                raise ValueError(f"a {dimensions}D plot needs a function of "
                                 f"{'x and y' if dimensions == 2 else 'x, y and z, or of x and y,'} "
                                 f"here, not of {self.inputs} variable{'' if self.inputs == 1 else 's'}")
            self.function = _Function(f, self.inputs, 1, sliders)
            if None not in self.ranges[:self.inputs]:
                self.function.try_at(*[sum(_ends(r)) / 2 for r in self.ranges[:self.inputs]])
            return
        rows = [list(row) for row in f]
        if rows:                           # each number fills a square with sides of 1
            self.ranges[0] = _ends(self.ranges[0] or (0, len(rows[0]) or 1))
            self.ranges[1] = _ends(self.ranges[1] or (0, len(rows)))
        self.inputs, self.function = 2, _Data(rows, *self.ranges[:2], smooth)

    def _deep_functions(self):
        return [self.function] if isinstance(self.function, _Function) and self.dimensions == 2 else None

    def _box(self, view, room=0.0):
        """The ranges to fill, as places on the axes, and None if they are out of sight."""
        axes, box = view.get("axes", ORDINARY), []
        for d in range(self.inputs):
            a, b = view["ranges"][d]
            a, b = a - (b - a) * room, b + (b - a) * room
            if self.ranges[d] is not None:
                low, high = (axes.shown(d, v) for v in _ends(self.ranges[d]))
                a, b = max(a, low), min(b, high)
            if not a < b:
                return None
            box.append((a, b))
        return box

    def _values(self, box, counts, axes):
        """Bytes with the values in the middle of each cell. A pair (a, a) is one cell."""
        ranges = []
        for (a, b), n in zip(box, counts):
            half = (b - a) / n / 2
            ranges += [a + half, b - half]
        f = self.function
        return f.drawer.grid(ranges, counts, f.slider_values(), axes.data)

    def _picture(self, view, box, sizes, axes, out, fixed=None):
        """Values for a flat picture: where it is, how many each way, and the numbers.
        fixed is (d, place) for a slice at that place on axis d."""
        rough = view["rough"]
        if isinstance(self.function, (_Data, _Solution)):
            step = 3 if rough else 1
        elif self.function.fast:
            step = 5 if rough else self._step
        else:
            step = 24 if rough else 9
        step /= self._style["detail"]
        counts = [max(2, min(3000, int(size * (b - a) / (seen[1] - seen[0]) / step)))
                  for size, (a, b), seen in zip(sizes, box, view["ranges"])]
        shown = [d for d in range(len(box)) if fixed is None or d != fixed[0]]
        if fixed is not None:
            box, counts = list(box), list(counts)
            box[fixed[0]], counts[fixed[0]] = (fixed[1], fixed[1]), 1
        return {"box": [box[d] for d in shown], "counts": [counts[d] for d in shown],
                "values": out.add(self._values(box, counts, axes))}

    def _frame(self, view):
        """In 2D a unit is a pixel, and in 3D it's half the box, as for the other layers."""
        size = view["size"] if self.dimensions == 2 else [2, 2, 2]
        return {"center": [(a + b) / 2 for a, b in view["ranges"]],
                "scale": [n / (b - a) for n, (a, b) in zip(size, view["ranges"])]}

    def some_points(self, ranges, axes):
        """The corners of the ranges that were given."""
        found = [[] for _ in range(self.dimensions)]
        for d, given in enumerate(self.ranges[:self.dimensions]):
            if given is not None:
                found[d] = list(axes.sight(d, *_ends(given)))
        return found


class _HeatLayer(_FieldLayer):
    """Colors for the values of a function, or for data."""

    kind = "heatmap"

    def __init__(self, f, ranges, at, dimensions, sliders, changed, style):
        self._defaults = {k: v for k, v in _HEAT.items()
                          if not (k == "show" and dimensions == 2 or k == "smooth" and callable(f))}
        super().__init__(changed, style)
        self._use(f, ranges, dimensions, sliders, self._style.get("smooth", True))
        if at is not None:
            if dimensions == 2:
                raise ValueError("at is only for 3D plots")
            if self.inputs == 2:
                at = (None, None, at)
            at = tuple(at) if isinstance(at, (tuple, list)) else at
            if not isinstance(at, tuple) or len(at) != 3 or all(v is None for v in at):
                raise ValueError("at must be where to cut, like (0, 0, 0), or (None, None, 1) for one cut")
            at = tuple(v if v is None or isinstance(v, _Live) else _real(v, "at") for v in at)
        self.at = at
        if self.inputs == 2 and dimensions == 3 and self._style["show"] == "cloud":
            raise ValueError("a cloud needs a function of x, y and z")

    def points(self, view, out):
        axes, frame = view.get("axes", ORDINARY), self._frame(view)
        flat = self.dimensions == 2
        box = self._box(view, 0.1 if flat else 0)
        if box is None:
            return dict(frame, pictures=[])
        if flat:
            return dict(frame, pictures=[self._picture(view, box, view["size"], axes, out)])
        seen = view["ranges"]
        if self.inputs == 2:
            place = seen[2][0] if self.at is None else axes.shown(2, float(self.at[2]))
            picture = self._picture(view, box, [600, 600], axes, out)
            return dict(frame, pictures=[dict(picture, axis=2, at=place)])
        if self._style["show"] == "cloud":
            n = (24 if view["rough"] else 72) if self.function.fast else (10 if view["rough"] else 20)
            counts = [max(4, min(200, int(n * self._style["detail"])))] * 3
            return dict(frame, cloud={"box": box, "counts": counts,
                                      "values": out.add(self._values(box, counts, axes))})
        pictures = []
        for d in range(3):
            if self.at is None:                       # through 0, or else through the middle
                place = axes.shown(d, 0.0)
                if not box[d][0] < place < box[d][1]:
                    place = (box[d][0] + box[d][1]) / 2
            elif self.at[d] is None:
                continue
            else:
                place = axes.shown(d, float(self.at[d]))
                if not box[d][0] <= place <= box[d][1]:
                    continue
            picture = self._picture(view, box, [450] * 3, axes, out, (d, place))
            pictures.append(dict(picture, axis=d, at=place))
        return dict(frame, pictures=pictures)


class _EquationLayer(_FieldLayer):
    """The places where f is 0: curves in 2D and surfaces in 3D."""

    kind = "equation"

    def __init__(self, f, ranges, equals, dimensions, sliders, changed, style):
        self._defaults = _CURVE if dimensions == 2 else _EQUATION
        super().__init__(changed, style)
        self.sides = f, equals
        n = len(_names_of(f))
        if callable(equals) and len(_names_of(equals)) != n:
            raise ValueError("both sides must have the same variables")
        whole = f
        if callable(equals) or isinstance(equals, _Live) or Num(equals) != 0:
            def whole(*x):
                return f(*x) - (equals(*x) if callable(equals) else equals)
            whole._names = _names_of(f)
        self._use(whole, ranges, dimensions, sliders)
        if dimensions == 3 and n == 2:            # the same at every height
            flat = whole

            def whole(x, y, z):
                return flat(x, y)
            self._use(whole, ranges, dimensions, sliders)
        self.right = _Function(equals, n, 1, sliders) if callable(equals) else None
        self.left = _Function(f, n, 1, sliders)

    def _usual_text(self):
        f, equals = self.sides
        if self.left.trees is None:
            return "equation"
        right = self.right.text() if self.right else equals.name if isinstance(equals, _Live) \
            else str(equals)
        return f"{self.left.text()} = {right}"

    def _curves(self, view, box, touching=True, levels=(0,)):
        axes, frame, f = view.get("axes", ORDINARY), self._frame(view), self.function
        step = (8 if view["rough"] else 3) if f.fast else (30 if view["rough"] else 11)
        size = view["size"] if self.dimensions == 2 else [500, 500]
        detail = self._style.get("detail", 1)
        cells = [max(4, min(2000, int(n * (b - a) / (seen[1] - seen[0]) / step * detail)))
                 for n, (a, b), seen in zip(size, box, view["ranges"])]
        return f.drawer.level_curves(box[0] + box[1], *cells, levels, touching and f.fast,
                                     f.slider_values(),
                                     axes.data, frame["center"][:2], frame["scale"][:2], [1e6, 1e6])

    def _surfaces(self, view, box, levels=(0,)):
        axes, frame, f = view.get("axes", ORDINARY), self._frame(view), self.function
        cells = (30 if view["rough"] else 80) if f.fast else (5 if view["rough"] else 11)
        cells = max(4, min(300, int(cells * self._style["detail"])))
        return f.drawer.level_surfaces(box[0] + box[1] + box[2], cells, levels, f.slider_values(),
                                       axes.data, frame["center"], frame["scale"], [1, 1, 1])

    def points(self, view, out):
        frame = self._frame(view)
        box = self._box(view, 0.15 if self.dimensions == 2 else 0)
        if self.dimensions == 2:
            found = self._curves(view, box)[0] if box else b""
            return dict(frame, points=out.add(found))
        vertices, corners, _ = self._surfaces(view, box) if box else (b"", b"", b"")
        return dict(frame, vertices=out.add(vertices), corners=out.add(corners))

    def some_points(self, ranges, axes):
        """Points of the curve or surface in the usual ranges, for the ends of the axes."""
        size = 10.0 if self.dimensions == 2 else 5.0
        shown = [seen or axes.usual(d, -size, size) for d, seen in enumerate(ranges)]
        view = {"ranges": shown, "size": [500, 500], "rough": True, "axes": axes}
        box = self._box(view)
        if box is None:
            return [[] for _ in ranges]
        frame, numbers = self._frame(view), array("f")
        if self.dimensions == 2:
            numbers.frombytes(self._curves(view, box)[0])
        else:
            numbers.frombytes(self._surfaces(view, box)[0])
        step = 2 if self.dimensions == 2 else 6
        return [[v / frame["scale"][d] + frame["center"][d] for v in numbers[d::step] if v == v]
                for d in range(self.dimensions)]


class _ContourLayer(_EquationLayer):
    """Lines, or in 3D surfaces, where the function has each of some values."""

    kind = "contours"

    def __init__(self, f, ranges, levels, dimensions, sliders, changed, style):
        n = len(_names_of(f)) if callable(f) else 2
        self._defaults = {k: v for k, v in _CONTOURS.items() if k not in (
            ("light",) if dimensions == 2 else ("width", "filled", "labels") if n == 3
            else ("filled", "labels", "light"))}
        if n == 3:
            self._defaults["opacity"] = 0.35
        Layer.__init__(self, changed, style)
        self._use(f, ranges, dimensions, sliders)
        self.graph = dimensions == 3 and n == 2
        if levels is None:
            levels = 10 if n == 2 else 5
        if isinstance(levels, (list, tuple)):
            levels = [v if isinstance(v, _Live) else _real(v, "a level") for v in levels]
            if not levels:
                raise ValueError("there must be a level")
        elif not isinstance(levels, int) or not 1 <= levels <= 200:
            raise ValueError("levels must be how many, from 1 to 200, or a list of them")
        self.levels = levels

    def _deep_functions(self):
        return None                     # floats couldn't tell the levels apart

    def _usual_text(self):
        return self.function.text()

    def _chosen(self, view, box):
        """The levels. If only their number is known, they are round numbers, so that most of
        them stay the same when the plot is moved."""
        if isinstance(self.levels, list):
            return sorted({float(v) for v in self.levels})
        n = (40 if self.function.fast else 12) if len(box) == 2 else (16 if self.function.fast else 7)
        values = array("f")
        values.frombytes(self._values(box, [n] * len(box), view.get("axes", ORDINARY)))
        values = sorted(v for v in values if abs(v) < float("inf"))
        if not values:
            return []
        low, high = values[len(values) // 50], values[-1 - len(values) // 50]
        if not low < high:
            return []
        step = (high - low) / (self.levels + 1)
        size = 10.0 ** floor(log10(step))
        step = next(m * size for m in (1, 2, 2.5, 5, 10) if m * size >= step * 0.999)
        first = floor(low / step) + 1
        return [k * step for k in range(first, first + 2 * self.levels + 2) if k * step < high]

    def points(self, view, out):
        axes, frame = view.get("axes", ORDINARY), self._frame(view)
        box = self._box(view, 0.15 if self.dimensions == 2 else 0)
        levels = self._chosen(view, self._box(view)) if box and self._box(view) else []
        frame["levels"] = levels
        if self.inputs == 3:
            vertices, corners, heights = self._surfaces(view, box, levels) if levels else (b"",) * 3
            return dict(frame, vertices=out.add(vertices), corners=out.add(corners),
                        values=out.add(heights))
        lines = self._curves(view, box, False, levels) if levels else []
        if self.graph:                               # at their heights
            for k, (level, data) in enumerate(zip(levels, lines)):
                flat = array("f")
                flat.frombytes(data)
                place = axes.places(2, [level])[0]
                height = (place - frame["center"][2]) * frame["scale"][2]
                raised = array("f", [max(-1e6, min(1e6, height)) if height == height else height]) \
                    * (len(flat) // 2 * 3)
                raised[0::3], raised[1::3] = flat[0::2], flat[1::2]
                lines[k] = raised.tobytes()
        frame["curves"] = [out.add(data) for data in lines]
        if self._style.get("filled") and box:
            frame["pictures"] = [self._picture(view, box, view["size"], axes, out)]
        return frame

    def some_points(self, ranges, axes):
        if not self.graph:
            return _FieldLayer.some_points(self, ranges, axes)
        shown = [seen or axes.usual(d, -5.0, 5.0) for d, seen in enumerate(ranges[:2])]
        box = self._box({"ranges": shown, "axes": axes})
        if box is None:
            return [[], [], []]
        values = array("f")
        values.frombytes(self._values(box, [20, 20], axes))
        values = axes.places(2, [v for v in values if v == v])
        return [list(box[0]), list(box[1]), [v for v in values if abs(v) < float("inf")]]
