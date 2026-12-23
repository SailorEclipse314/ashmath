"""Plot: functions, curves, surfaces and points in one picture."""

from ..core.num import Num
from .drawing import _names_of, _need_core
from .layers import _CurveLayer, _ends, _pair, _PointsLayer, _spread, _SurfaceLayer
from .sliders import _real, Slider

__all__ = ["Plot"]

_SETTINGS = {
    "title": None, "theme": "light", "background": None, "grid": True, "small_grid": True,
    "x_axis": True, "y_axis": True, "z_axis": True, "x_label": "x", "y_label": "y", "z_label": "z",
    "numbers": True, "text_size": 13, "legend": True, "box": True, "perspective": True,
    "equal": None,
}
_THEMES = ("light", "dark")


class Plot:
    """A picture of functions, curves, surfaces and points, in 2D or 3D.

        p = Plot()
        a = p.slider("a", 1, low=0, high=5)
        p.function(lambda x: sin(a*x), color="red")
        p.show()                                      # opens a page in your browser

        p = Plot(dimensions=3)
        p.function(lambda x, y: sin(x)*cos(y))        # z = sin(x)*cos(y)
        p.show()

    In the page, drag to move a 2D plot or to turn a 3D one, and scroll to zoom. In 3D,
    hold Shift to move. It also has the sliders, the settings, and a button for a PNG.

    These add something, and return it. .style(...) on it changes how it looks:

        p.function(f)              y = f(x), or z = f(x, y) in 3D
        p.parametric(f, t=(0, 1))  the points f(t), or in 3D also f(u, v)
        p.points(xs, ys)           data points

    x, y and z are the ranges of the axes, like x=(-10, 10). Without them the plot
    chooses. Everything in settings() can be given here too: Plot(grid=False).

    The points are worked out in C++, so plots need the C++ core.
    """

    def __init__(self, dimensions=2, x=None, y=None, z=None, **settings):
        _need_core()
        if dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        if z is not None and dimensions == 2:
            raise ValueError("a 2D plot has no z, use Plot(dimensions=3)")
        self.dimensions, self.layers, self.sliders = dimensions, [], {}
        self._version = 0                    # goes up when something changes
        self._ranges, self._angle = [None] * dimensions, (-60.0, 25.0)
        self._settings, self._server = dict(_SETTINGS), None
        self.view(x=x, y=y, z=z)
        self.settings(**settings)

    def __repr__(self):
        n = len(self.layers)
        return f"<{self.dimensions}D plot of {n} thing{'' if n == 1 else 's'}>"

    def _changed(self):
        self._version += 1

    # ---- what is in it ----

    def slider(self, name, value=1, low=None, high=None, step=None):
        """A number that you can change in the page. Use it in functions like any other:

            a = p.slider("a", 1, low=0, high=5)
            p.function(lambda x: a*x**2)

        Make the slider before the functions that use it. It also works in ranges, such as
        t=(0, a), and as a coordinate of a point. Don't use it in an if statement if you
        can avoid it: that is slower."""
        if name in self.sliders:
            raise ValueError(f"there is already a slider {name}")
        made = Slider(name, value, low, high, step, self._changed)
        self.sliders[name] = made
        self._changed()
        return made

    def function(self, f, x=None, y=None, **style):
        """The graph y = f(x), or z = f(x, y) in 3D.

            p.function(sin)
            p.function(lambda x: 1/x, x=(0, 5), color="green", width=4, dash="dashed")
            p.function(lambda x, y: x*y, colors="plasma", opacity=0.7)        # in 3D

        x and y are the intervals to draw it on, if not everywhere. Where the function has
        no real value, nothing is drawn.

        Styles: color, width, opacity, dash ("solid", "dashed" or "dotted"), label, visible.
        For a surface: color, colors (by height: "viridis", "plasma", "turbo", "coolwarm" or
        "gray"), opacity, mesh (how many lines), light, detail, label, visible."""
        self._function_check(f)
        n = len(_names_of(f))
        if n != self.dimensions - 1:
            raise ValueError(f"a {self.dimensions}D plot needs a function of {self.dimensions - 1} "
                             f"variable{'s' if self.dimensions == 3 else ''}, not {n}")
        x = None if x is None else _pair(x, "x")
        if self.dimensions == 2:
            if y is not None:
                raise ValueError("y is only for functions of x and y")
            return self._add(_CurveLayer(f, 2, x, True, self.sliders, self._changed, style))
        y = None if y is None else _pair(y, "y")
        return self._add(_SurfaceLayer(f, (x, y), True, self.sliders, self._changed, style))

    def parametric(self, f, t=None, u=None, v=None, **style):
        """The points f(t), or the surface f(u, v) in 3D.

            p.parametric(lambda t: [cos(t), sin(2*t)], t=(0, 2*pi()))
            p.parametric(Vector(cos, sin, lambda t: t/5), t=(0, 30))            # in 3D
            p.parametric(lambda u, v: [cos(u)*sin(v), sin(u)*sin(v), cos(v)],
                         u=(0, 2*pi()), v=(0, pi()))                            # a ball

        f returns a list or a Vector. A Curve or a Surface works too. t, u and v go from 0
        to 2*pi if you don't say. The styles are those of function()."""
        self._function_check(f)
        n = len(_names_of(f))
        if n == 1:
            if u is not None or v is not None:
                raise ValueError("this function has one variable, so give its range as t=(0, 1)")
            return self._add(_CurveLayer(f, self.dimensions, self._turn(t, "t"), False, self.sliders,
                                         self._changed, style))
        if n != 2 or self.dimensions == 2:
            raise ValueError(f"parametric needs a function of 1 variable"
                             f"{' or 2' if self.dimensions == 3 else ''} here, not {n}. "
                             f"Give constants their values first")
        if t is not None:
            raise ValueError("this function has two variables, so give their ranges as u= and v=")
        return self._add(_SurfaceLayer(f, (self._turn(u, "u"), self._turn(v, "v")), False, self.sliders,
                                       self._changed, style))

    def points(self, *coordinates, **style):
        """Data points: a list for each coordinate, or one list of points.

            p.points([1, 2, 3], [2, 4, 8])
            p.points([(1, 2), (2, 4), (3, 8)], shape="cross", line=True)

        Styles: color, size, opacity, shape ("circle", "square" or "cross"), line (join
        them?), width (of that line), label, visible."""
        if len(coordinates) == 1:
            points = [tuple(p) for p in coordinates[0]]
            if any(len(p) != self.dimensions for p in points):
                raise ValueError(f"each point needs {self.dimensions} coordinates")
            coordinates = list(zip(*points)) or [()] * self.dimensions
        if len(coordinates) != self.dimensions:
            raise ValueError(f"a {self.dimensions}D plot needs {self.dimensions} coordinates, "
                             f"not {len(coordinates)}")
        return self._add(_PointsLayer(coordinates, self._changed, style))

    def remove(self, layer):
        """Take something out of the plot again."""
        self.layers.remove(layer)
        self._changed()

    @staticmethod
    def _function_check(f):
        if not callable(f):
            raise TypeError("this needs a function, like lambda x: x**2")

    @staticmethod
    def _turn(range_, what):
        return (0, 2 * Num.pi()) if range_ is None else _pair(range_, what)

    def _add(self, layer):
        self.layers.append(layer)
        self._changed()
        return layer

    # ---- how it looks ----

    def settings(self, **changes):
        """Change how the plot looks.

            p.settings(grid=False, x_axis=False, title="Waves", theme="dark")

        title               text above it
        theme               "light" or "dark"
        background          a color of your own, like "white" or "#ffeedd"
        grid, small_grid    the lines behind it, and the thinner ones between them
        x_axis, y_axis, z_axis      each axis, with its numbers and its label
        axes                all of them at once
        x_label, y_label, z_label   their names
        numbers             the numbers along the axes
        text_size           in pixels
        legend              the list of what is shown
        equal               is 1 as long on each axis? Without it the plot chooses
        box, perspective    only in 3D: the edges around it, and whether far away is smaller
        """
        if "axes" in changes:
            shown = changes.pop("axes")
            changes = dict({"x_axis": shown, "y_axis": shown, "z_axis": shown}, **changes)
        for name, value in changes.items():
            if name not in _SETTINGS:
                raise TypeError(f"there is no setting {name!r}, only axes, {', '.join(_SETTINGS)}")
            if name == "theme" and value not in _THEMES:
                raise ValueError(f"theme must be one of {', '.join(_THEMES)}")
            if name == "text_size":
                value = _real(value, name)
                if not 5 <= value <= 60:
                    raise ValueError("text_size must be from 5 to 60")
            elif name in ("title", "background") or name.endswith("_label"):
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{name} must be text")
            elif name != "theme" and not (name == "equal" and value is None):
                value = bool(value)
            self._settings[name] = value
        self._changed()
        return self

    def view(self, x=None, y=None, z=None, angle=None):
        """Choose the ranges of the axes, like x=(-10, 10), and in 3D the angle that you look
        from, in degrees: angle=(around, up). The page's reset button goes back to this."""
        for d, given in enumerate((x, y, z)):
            if given is None:
                continue
            if d == self.dimensions:
                raise ValueError("a 2D plot has no z")
            self._ranges[d] = _ends(_pair(given, "xyz"[d]))
        if angle is not None:
            around, up = (_real(a, "angle") for a in angle)
            if not -90 <= up <= 90:
                raise ValueError("the second angle must be from -90 to 90")
            self._angle = around, up
        self._changed()
        return self

    # ---- for the page ----

    def _start(self):
        """(ranges, equal): the view that the page starts with. In 2D the range of y may be
        None, for as much as fits in the window."""
        ranges, shown = list(self._ranges), [l for l in self.layers if l._style["visible"]]
        graphs, others = [l for l in shown if l.graph], [l for l in shown if not l.graph]
        equal = self._settings["equal"]
        if equal is None:
            equal = not any(l.kind == "points" for l in shown) and (self.dimensions == 2 or not graphs)
            equal = equal and self._ranges.count(None) > 0
        if None not in ranges:
            return ranges, equal
        found = [l.some_points(ranges) for l in others]
        inputs = self.dimensions - 1
        for d in range(inputs):
            if ranges[d] is None:
                values = [v for points in found for v in points[d]]
                usual = (-10.0, 10.0) if self.dimensions == 2 else (-5.0, 5.0)
                ranges[d] = _spread(values, False) if values else usual
        if ranges[inputs] is None and (found or self.dimensions == 3):
            values = [v for points in found for v in points[inputs]]
            around = [v for l in graphs for v in l.some_points(ranges)[inputs]]
            low, high = _spread(around if around else values, bool(around))
            if values and around:
                other = _spread(values, False)
                low, high = min(low, other[0]), max(high, other[1])
            ranges[inputs] = low, high
        return ranges, equal

    def _fitted(self, ranges):
        """Ranges that show everything. Functions keep the x (and y) that are given."""
        saved, self._ranges = self._ranges, [None] * self.dimensions
        try:
            others = [l for l in self.layers if l._style["visible"] and not l.graph]
            graphs = [l for l in self.layers if l._style["visible"] and l.graph]
            if graphs and not others:
                self._ranges[:-1] = ranges[:-1]
            fitted = self._start()[0]
            if fitted[-1] is None:
                values = [v for l in graphs for v in l.some_points(fitted)[-1]]
                fitted[-1] = _spread(values, True)
            return fitted
        finally:
            self._ranges = saved

    # ---- showing it ----

    def show(self, wait=True, browser=True):
        """Open the plot in your browser.

        Your program waits until you close the page, or press Ctrl-C. With wait=False it goes
        on, and changes you make to the plot show up in the page. The page stops working when
        Python does. If a function can't run in C++, don't use ashmath for anything else
        meanwhile, because both would share Num.precision.

        browser=False only prints the address, for you to open."""
        from .server import _Server
        if self._server is None:
            self._server = _Server(self)
        self._server.open(browser)
        if wait:
            self._server.wait()
            self._server = None

    def close(self):
        """Stop a plot that was shown with wait=False."""
        if self._server is not None:
            self._server.stop()
            self._server = None
