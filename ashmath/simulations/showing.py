"""What a plot shows of a simulation: bodies, lines and boxes that move."""

from array import array

from ..plotting.axes import ORDINARY
from ..plotting.layers import _CURVE, _HEAT, _SURFACE, Layer

try:
    from .._native import shown_places
except ImportError:            # not built, or built from older code
    shown_places = None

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

    def _set(self, style):
        style = dict(style)
        if "names" in style:
            style["names"] = bool(style["names"])
        super()._set(style)

    def about(self):
        now = self.now()
        return dict(super().about(), paints=now.get("paints"), names=now.get("names"), sizes=now.get("sizes"), 
                    grab=self.grab is not None, bar=now.get("bar", True))

    def points(self, view, out):
        now = self.now()
        found = self._sent(now["places"], view, out)
        if now.get("radii"):                # as wide as they are along x
            found["radii"] = out.add(array("f", [r * found["scale"][0] for r in now["radii"]]).tobytes())
        if now.get("values"):
            found["values"] = out.add(array("f", now["values"]).tobytes())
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

    def about(self):
        return dict(super().about(), grab=self.grab is not None, brush=self.grab and [list(b) for b in self.now()["box"]])

    def points(self, view, out):
        now, axes = self.now(), view.get("axes", ORDINARY)
        box = [[axes.shown(d, v) for v in ends] for d, ends in enumerate(now["box"])]
        return {"center": [(a + b) / 2 for a, b in view["ranges"]], "scale": [1, 1], "label": self.text(),
                "pictures": [{"box": box, "counts": list(now["counts"]),
                              "values": out.add(array("f", now["values"]).tobytes())}]}

    def some_points(self, ranges, axes):
        return [list(ends) for ends in self.now()["box"]]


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

