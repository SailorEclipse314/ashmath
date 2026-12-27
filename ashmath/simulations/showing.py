"""What a plot shows of a simulation: bodies, lines and boxes that move."""

from array import array

from ..plotting.axes import ORDINARY
from ..plotting.layers import _CURVE, _HEAT, _SURFACE, Layer

try:
    from .._native import shown_mesh, shown_places, shown_surface
except ImportError:            # not built, or built from older code
    shown_mesh = shown_places = shown_surface = None

__all__ = []

_BODIES = {"color": None, "colors": None, "limits": None, "size": 8, "opacity": 1, "names": True, "label": None,
           "visible": True}


class _MovingLayer(Layer):
    """Something whose places change with time. now() gives them as it is at the moment: a dict where
    "places" are floats, one coordinate after the other."""

    graph, simulated = False, True

    def __init__(self, now, dimensions, changed, style, words="", grab=None):
        super().__init__(changed, style)
        self.now, self.dimensions, self.words = now, dimensions, words
        self.grab = grab                 # what happens when one is dragged: grab(which, place or None)

    def _usual_text(self):
        return self.words() if callable(self.words) else self.words

    def _placed(self, places, axes):
        """The places on axes that show a function."""
        if not any(axes.axes):
            return places
        out = array("d", places)
        for d in range(self.dimensions):
            out[d::self.dimensions] = array("d", axes.places(d, list(places[d::self.dimensions])))
        return out

    def _sent(self, places, view, out):
        """These places for the page."""
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [2 / (b - a) for a, b in view["ranges"]]
        places = self._placed(places, view.get("axes", ORDINARY))
        return {"center": center, "scale": scale, "label": self.text(),
                "points": out.add(shown_places(places.tobytes(), center, scale))}

    def points(self, view, out):
        return self._sent(self.now()["places"], view, out)

    def some_points(self, ranges, axes):
        places = self._placed(self.now()["places"], axes)
        found = [[v for v in places[d::self.dimensions] if abs(v) < 1e300] for d in range(self.dimensions)]
        return found if all(found) else [[] for _ in found]


class _BodiesLayer(_MovingLayer):
    """Round bodies. now() may also give "radii", "values" for colors from a color map, "paints" (a color
    for each), "names", and "sizes": what to multiply the size with."""

    kind, _defaults = "bodies", _BODIES
    true_shape = True

    def __init__(self, *given, brush=None, press=False, **more):
        super().__init__(*given, **more)
        self.brush = brush               # a box where the mouse can touch anything, not only the bodies
        self.press = press               # is a click enough?

    def _set(self, style):
        style = dict(style)
        if "names" in style:
            style["names"] = bool(style["names"])
        super()._set(style)

    def about(self):
        now = self.now()
        return dict(super().about(), brush=self.grab and self.brush, paints=now.get("paints"), names=now.get("names"), sizes=now.get("sizes"),
                    grab=self.grab is not None, press=self.press, bar=now.get("bar", True))

    def points(self, view, out):
        now = self.now()
        found = self._sent(now["places"], view, out)
        if now.get("radii"):                # as wide as they are along x
            found["radii"] = out.add(array("f", [r * found["scale"][0] for r in now["radii"]]).tobytes())
        if now.get("values"):
            found["values"] = out.add(array("f", now["values"]).tobytes())
        if now.get("names"):                # they may change, such as the time on a clock
            found["called"] = now["names"]
        return found

    def some_points(self, ranges, axes):
        found, radii = super().some_points(ranges, axes), self.now().get("radii")
        if radii and all(found) and len(found[0]) == len(radii):
            return [[v - r for v, r in zip(values, radii)] + [v + r for v, r in zip(values, radii)] for values in found]
        return found


class _LinesLayer(_MovingLayer):
    """Lines, with NaNs between those that aren't joined."""

    kind, _defaults, follows = "curve", _CURVE, True


class _ColorsLayer(_MovingLayer):
    """Colors for numbers in a grid. now() gives "values", row by row from below, "counts": how many each way, and
    "box": from where to where. With a grab, the mouse can touch it anywhere in the box."""

    kind, _defaults = "heatmap", dict({k: v for k, v in _HEAT.items() if k not in ("show", "detail")}, smooth=True)
    true_shape = True

    def __init__(self, *given, bar=True, **more):
        super().__init__(*given, **more)
        self.bar = bar                   # whether a color bar tells what the colors are

    def about(self):
        return dict(super().about(), grab=self.grab is not None, brush=self.grab and [list(b) for b in self.now()["box"]], bar=self.bar)

    def points(self, view, out):
        now, axes = self.now(), view.get("axes", ORDINARY)
        box = [[axes.shown(d, v) for v in ends] for d, ends in enumerate(now["box"])]
        return {"center": [(a + b) / 2 for a, b in view["ranges"]], "scale": [1, 1], "label": self.text(),
                "pictures": [{"box": box, "counts": list(now["counts"]),
                              "values": out.add(array("f", now["values"]).tobytes())}]}

    def some_points(self, ranges, axes):
        return [list(ends) for ends in self.now()["box"]]


class _GroundLayer(_MovingLayer):
    """A surface over a grid. now() gives "heights", row by row, "columns", and "box": from where to where both ways. With a
    grab, the mouse can touch it."""

    kind, _defaults = "surface", _SURFACE
    corners = lines = b""

    def about(self):
        return dict(super().about(), grab=self.grab is not None, brush=self.grab is not None)

    def points(self, view, out):
        now = self.now()
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [2 / (b - a) for a, b in view["ranges"]]
        heights, nx = now["heights"], now["columns"]
        if not self.corners:                  # they stay the same
            many = len(heights) - nx
            corners, lines = array("I"), array("I")
            for k in range(many):
                if (k + 1) % nx:
                    corners.extend((k, k + 1, k + nx, k + 1, k + nx + 1, k + nx))
            for j in range(0, len(heights) // nx, max(1, len(heights) // nx // 20)):
                lines.extend(v for i in range(nx - 1) for v in (j * nx + i, j * nx + i + 1))
            for i in range(0, nx, max(1, nx // 20)):
                lines.extend(v for k in range(i, many, nx) for v in (k, k + nx))
            self.corners, self.lines = corners.tobytes(), lines.tobytes()
        return {"center": center, "scale": scale, "label": self.text(), "corners": out.add(self.corners), "lines": out.add(self.lines),
                "vertices": out.add(shown_surface(heights.tobytes(), nx, tuple(v for ends in now["box"] for v in ends), center, scale))}

    def some_points(self, ranges, axes):
        now = self.now()
        return [list(ends) for ends in now["box"]] + [[min(now["heights"]), max(now["heights"])]]


class _TouchedLine(_LinesLayer):
    """A line where the mouse can touch anything inside of brush(), a box."""

    def __init__(self, *given, brush=None, **more):
        super().__init__(*given, **more)
        self.brush = brush

    def about(self):
        return dict(super().about(), grab=self.grab is not None, brush=self.grab and self.brush())


class _ChartLayer(_LinesLayer):
    """How numbers of a simulation change with time."""

    uneven, follows = True, False


class _SolidLayer(_MovingLayer):
    """A solid with flat sides. now() gives "faces", each a list of corners that go around it."""

    kind, _defaults, true_shape = "surface", dict(_SURFACE, colors=None, mesh=1), True

    def points(self, view, out):
        faces = self.now()["faces"]
        vertices, corners, lines = array("f"), array("I"), array("I")
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [2 / (b - a) for a, b in view["ranges"]]
        for face in faces:
            u, v = ([q - p for p, q in zip(face[0], face[k])] for k in (1, 2))
            normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
            size = max(map(abs, normal)) or 1
            start = len(vertices) // 6
            for corner in face:
                vertices.extend((p - c) * s for p, c, s in zip(corner, center, scale))
                vertices.extend(n / size / s * max(scale) for n, s in zip(normal, scale))
            for k in range(1, len(face) - 1):
                corners.extend((start, start + k, start + k + 1))
            for k in range(len(face)):
                lines.extend((start + k, start + (k + 1) % len(face)))
        return {"center": center, "scale": scale, "label": self.text(), "vertices": out.add(vertices.tobytes()),
                "corners": out.add(corners.tobytes()), "lines": out.add(lines.tobytes())}

    def some_points(self, ranges, axes):
        corners = [p for face in self.now()["faces"] for p in face]
        return [[p[d] for p in corners] for d in range(3)]


class _MeshLayer(_MovingLayer):
    """A bent sheet of triangles. now() gives "places" and "faces": three corners for each triangle, counted from 0. "lines" are
    those that show how it is woven, two corners for each."""

    kind, _defaults, true_shape = "surface", dict(_SURFACE, colors=None), True

    def points(self, view, out):
        now = self.now()
        center = [(a + b) / 2 for a, b in view["ranges"]]
        scale = [2 / (b - a) for a, b in view["ranges"]]
        return {"center": center, "scale": scale, "label": self.text(), "corners": out.add(array("I", map(int, now["faces"])).tobytes()),
                "vertices": out.add(shown_mesh(now["places"].tobytes(), now["faces"].tobytes(), center, scale)),
                "lines": out.add(array("I", now["lines"]).tobytes())}


def _joined(paths, dimensions):
    """Paths, each a list of places, as one row of floats for a _LinesLayer."""
    row = array("d")
    for path in paths:
        for place in path:
            row.extend(place)
        row.extend([float("nan")] * dimensions)
    return row


def _trails(shots, count, dimensions):
    """The paths of `count` bodies through places that were written down one after the other."""
    all_ = array("d")
    for shot in shots:
        all_.extend(shot)
    many, row = len(shots), array("d", [float("nan")]) * (count * (len(shots) + 1) * dimensions)
    for k in range(count):
        start = k * (many + 1) * dimensions
        for d in range(dimensions):
            row[start + d:start + many * dimensions:dimensions] = all_[k * dimensions + d::count * dimensions]
    return row

