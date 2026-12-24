"""Inequalities: a shaded part of a 2D plot, or a solid shape in a 3D one."""

from array import array

from ..core.expressions import _Condition
from ..core.state import _comparing
from .axes import ORDINARY
from .drawing import _names_of, _tidy
from .layers import _EQUATION
from .levels import _EquationLayer
from .statistics import _FILLED

__all__ = []


class _RegionLayer(_EquationLayer):
    """The places where a condition such as x**2 + y**2 < 4 holds. Its function is above 0 there."""

    kind = "region"

    def __init__(self, f, ranges, dimensions, sliders, changed, style):
        self._defaults = dict(_FILLED, dash="solid", detail=1) if dimensions == 2 else _EQUATION
        self.f, self.read = f, []           # read: the condition as a formula

        def inside(*x):
            found = f(*x)
            if isinstance(found, _Condition):
                self.read.append(found)
                return found.inside
            if isinstance(found, bool):           # it ran with numbers, and may have an if
                return 1 if found else -1
            raise TypeError("a region needs a condition, like lambda x, y: x**2 + y**2 < 4")
        inside._names = _names_of(f)
        _comparing[0] += 1
        try:
            super(_EquationLayer, self).__init__(changed, style)
            n = len(inside._names)
            self._use(inside, ranges, dimensions, sliders)
            if dimensions == 3 and n == 2:        # the same at every height
                def tall(x, y, z):
                    return inside(x, y)
                self._use(tall, ranges, dimensions, sliders)
            self.names = inside._names
            if self.function.trees is None:
                self._check(f, n)
        finally:
            _comparing[0] -= 1
        # The page draws a line that doesn't belong to the region with dashes.
        if dimensions == 2 and "dash" not in style and self.read and self.read[-1].strict:
            self._style["dash"] = "dashed"

    @staticmethod
    def _check(f, n):
        """Without a formula, a mistake would only show in the page."""
        try:
            found = f(*[0.5] * n)
        except Exception:                         # it may not exist there
            return
        if not isinstance(found, (bool, _Condition)):
            raise TypeError("a region needs a condition, like lambda x, y: x**2 + y**2 < 4")

    def _deep_functions(self):
        return None

    def _usual_text(self):
        if self.function.trees is None:
            name = getattr(self.f, "__name__", "")
            return name if name.isidentifier() else "region"
        return _tidy(self.read[-1]._text(self.names), self.function.sliders)

    def points(self, view, out):
        frame = self._frame(view)
        flat = self.dimensions == 2
        box = self._box(view, 0.15 if flat else 0)
        if box is None:
            return dict(frame, points=out.add(b""), pictures=[]) if flat else \
                dict(frame, vertices=out.add(b""), corners=out.add(b""))
        axes = view.get("axes", ORDINARY)
        if flat:
            lines = self._curves(view, box, False)[0] if self.function.trees is not None else b""
            return dict(frame, points=out.add(lines), pictures=[self._picture(view, box, view["size"], axes, out)])
        vertices, corners, _ = self._surfaces(view, box)
        more, others = self._caps(view, box, axes, frame, len(vertices) // 24)
        return dict(frame, vertices=out.add(vertices + more.tobytes()), corners=out.add(corners + others.tobytes()))

    def _caps(self, view, box, axes, frame, first):
        """The flat sides where the box cuts the shape off, as (vertices, corners)."""
        n = 24 if view["rough"] or not self.function.fast else 80
        vertices, corners = array("f"), array("I")
        for d in range(3):
            e, f = [k for k in range(3) if k != d]
            steps = [[a + (b - a) * k / n for k in range(n + 1)] for a, b in (box[e], box[f])]
            shown = [[(v - frame["center"][k]) * frame["scale"][k] for v in c] for k, c in zip((e, f), steps)]
            for side, end in ((-1.0, box[d][0]), (1.0, box[d][1])):
                inputs = array("d")
                for u in steps[0]:
                    for v in steps[1]:
                        p = [0.0] * 3
                        p[d], p[e], p[f] = end, u, v
                        inputs.extend(p)
                values = array("d")
                values.frombytes(self.function.drawer.values(inputs.tobytes(), 3, self.function.slider_values(),
                                                             axes.data, 3 if axes.data else 0, False))
                height = (end - frame["center"][d]) * frame["scale"][d]
                self._fill(values, n, shown, (d, e, f), side, height, vertices, corners, first)
        return vertices, corners

    @staticmethod
    def _fill(values, n, shown, order, side, height, vertices, corners, first):
        d, e, f = order
        for i in range(n):
            for j in range(n):
                at = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                v = [values[p * (n + 1) + q] for p, q in at]
                if not any(w > 0 for w in v):
                    continue
                spots = []                          # the part of this square that is inside
                for k in range(4):
                    (p, q), (r, s) = at[k], at[(k + 1) % 4]
                    a, b = v[k], v[(k + 1) % 4]
                    if a > 0:
                        spots.append((shown[0][p], shown[1][q]))
                    if (a > 0) != (b > 0):
                        t = a / (a - b) if a == a and b == b and a != b else 0.5
                        # A hair further out, or the page shows gaps where this meets the surface.
                        t = min(t + 0.01, 1) if a > 0 else max(t - 0.01, 0)
                        spots.append((shown[0][p] + (shown[0][r] - shown[0][p]) * t,
                                      shown[1][q] + (shown[1][s] - shown[1][q]) * t))
                start = first + len(vertices) // 6
                for x, y in spots:
                    point = [0.0] * 6
                    point[d], point[e], point[f], point[3 + d] = height, x, y, side
                    vertices.extend(point)
                for k in range(1, len(spots) - 1):
                    corners.extend((start, start + k, start + k + 1))
