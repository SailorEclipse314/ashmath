"""Plot: functions, curves, surfaces, equations, heat maps and points in one picture."""

from ..core.num import Num
from ..core.vector import Vector
from .axes import _Axes, _Axis
from .drawing import _names_of, _need_core
from .flows import _ArrowLayer, _PathLayer
from .layers import _CurveLayer, _ends, _pair, _PointsLayer, _spread, _SurfaceLayer
from .levels import _ContourLayer, _EquationLayer, _HeatLayer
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
    """A picture of functions, curves, surfaces, equations, heat maps and points, in 2D or 3D.

    Parameters
    ----------
    dimensions : 2 or 3, optional
        A flat plot, or one in space.
    x, y, z : tuple, optional
        The ranges of the axes, like (-10, 10). The plot chooses them if you leave them out.
    **settings : optional
        Everything that Plot.settings takes, like grid=False or title="Waves".

    Raises
    ------
    ValueError
        If dimensions isn't 2 or 3.
    TypeError
        If there is no such setting.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    derivative, solve_ode, VectorField : Things to draw.

    Notes
    -----
    Add things to it, and then call p.show(). That opens a page in your browser. In the page, drag
    to move a 2D plot or to turn a 3D one, and scroll to zoom. In 3D, hold Shift to move. The page
    also has the sliders, the settings, and a button that saves a PNG.

    These add something::

        p.function(f)              y = f(x), or z = f(x, y) in 3D
        p.parametric(f, t=(0, 1))  the points f(t), or in 3D also f(u, v)
        p.implicit(f, 1)           where f(x, y) = 1, or f(x, y, z) = 1 in 3D
        p.contours(f)              lines or surfaces where f has the same value
        p.heatmap(f)               colors for the values of f, or for rows of data
        p.field(F)                 arrows for a vector field
        p.slopes(f)                short lines for the slopes y' = f(x, y)
        p.solution(f, (0, 1))      a solution of a differential equation, against t
        p.trajectory(f, (1, 1, 1)) the path of a system, such as the Lorenz attractor
        p.points(xs, ys)           data points

    Each of them returns what it added. .style(color="red") on that changes how it looks, and
    p.remove takes it out again. p.scale(x=log) shows log(x) along the x axis.

    Examples
    --------
    >>> p = Plot(title="Waves")
    >>> a = p.slider("a", 1, low=0, high=5)
    >>> p.function(lambda x: sin(a*x), color="red")
    <function sin(a*x)>
    >>> p.points([0, 1, 2], [0, 1, 0])
    <points 3 points>
    >>> p
    <2D plot of 2 things>

    Now p.show() opens it in your browser. In 3D:

    >>> p = Plot(dimensions=3)
    >>> p.function(lambda x, y: sin(x)*cos(y))
    <function sin(x)*cos(y)>
    """

    def __init__(self, dimensions=2, x=None, y=None, z=None, **settings):
        _need_core()
        if dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        if z is not None and dimensions == 2:
            raise ValueError("a 2D plot has no z, use Plot(dimensions=3)")
        self.dimensions, self.layers, self.sliders = dimensions, [], {}
        self._version = 0                    # goes up when something changes
        self._scales = [None] * dimensions   # an _Axis for each axis that isn't ordinary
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

    def function(self, f, x=None, y=None, color_by=None, **style):
        """The graph y = f(x), or z = f(x, y) in 3D.

            p.function(sin)
            p.function(lambda x: 1/x, x=(0, 5), color="green", width=4, dash="dashed")
            p.function(lambda x, y: x*y, colors="plasma", opacity=0.7)        # in 3D
            p.function(primepi)                                               # it jumps
            p.function(piecewise((sin, (None, 0)), (sqrt, (0, None))))

        x and y are the intervals to draw it on, if not everywhere. Where the function has
        no real value, nothing is drawn. The line stops where the function jumps, with a filled
        dot for the value it has there.

        In 3D, color_by=g colors the surface by g(x, y) instead of its height.

        Styles: color, width, opacity, dash ("solid", "dashed" or "dotted"), dots (at jumps),
        label, visible. For a surface: color, colors ("viridis", "plasma", "turbo", "coolwarm"
        or "gray"), limits (the values for the first and last color), opacity, mesh (how many
        lines), light, detail, label, visible."""
        self._function_check(f)
        n = len(_names_of(f))
        if n != self.dimensions - 1:
            raise ValueError(f"a {self.dimensions}D plot needs a function of {self.dimensions - 1} "
                             f"variable{'s' if self.dimensions == 3 else ''}, not {n}")
        x = None if x is None else _pair(x, "x")
        if self.dimensions == 2:
            if y is not None:
                raise ValueError("y is only for functions of x and y")
            if color_by is not None:
                raise ValueError("color_by is only for surfaces")
            return self._add(_CurveLayer(f, 2, x, True, self.sliders, self._changed, style))
        y = None if y is None else _pair(y, "y")
        return self._add(_SurfaceLayer(f, (x, y), True, self._colorer(color_by), self.sliders,
                                       self._changed, style))

    def parametric(self, f, t=None, u=None, v=None, color_by=None, **style):
        """The points f(t), or the surface f(u, v) in 3D.

            p.parametric(lambda t: [cos(t), sin(2*t)], t=(0, 2*pi()))
            p.parametric(Vector(cos, sin, lambda t: t/5), t=(0, 30))            # in 3D
            p.parametric(lambda u, v: [cos(u)*sin(v), sin(u)*sin(v), cos(v)],
                         u=(0, 2*pi()), v=(0, pi()))                            # a ball

        f returns a list or a Vector. A Curve or a Surface works too. t, u and v go from 0
        to 2*pi if you don't say. The styles are those of function(), and color_by=g colors a
        surface by g(u, v)."""
        self._function_check(f)
        n = len(_names_of(f))
        if n == 1:
            if u is not None or v is not None:
                raise ValueError("this function has one variable, so give its range as t=(0, 1)")
            if color_by is not None:
                raise ValueError("color_by is only for surfaces")
            return self._add(_CurveLayer(f, self.dimensions, self._turn(t, "t"), False, self.sliders,
                                         self._changed, style))
        if n != 2 or self.dimensions == 2:
            raise ValueError(f"parametric needs a function of 1 variable"
                             f"{' or 2' if self.dimensions == 3 else ''} here, not {n}. "
                             f"Give constants their values first")
        if t is not None:
            raise ValueError("this function has two variables, so give their ranges as u= and v=")
        return self._add(_SurfaceLayer(f, (self._turn(u, "u"), self._turn(v, "v")), False,
                                       self._colorer(color_by), self.sliders, self._changed, style))

    @staticmethod
    def _colorer(f):
        if f is not None and (not callable(f) or len(_names_of(f)) != 2):
            raise ValueError("color_by must be a function of the surface's two variables")
        return f

    def implicit(self, f, equals=0, x=None, y=None, z=None, **style):
        """The points where f(x, y) = equals: a curve, or in 3D a surface where f(x, y, z) = equals.

            p.implicit(lambda x, y: x**2 + y**2, 9)                    # x**2 + y**2 = 9
            p.implicit(lambda x, y: sin(x*y), lambda x, y: cos(x))     # sin(x*y) = cos(x)
            p.implicit(lambda x, y, z: x**2 + y**2 - z**2, 1)          # in 3D

        x, y and z are the intervals to draw it in, if not everywhere. It's found on a fine
        grid, so parts that are smaller than a few pixels, such as a single point, can be
        missed. To use a slider, put it in the function, or give the slider itself as equals.
        The styles are those of function(), without mesh."""
        self._function_check(f)
        return self._add(_EquationLayer(f, self._intervals(x, y, z), equals, self.dimensions,
                                        self.sliders, self._changed, style))

    def contours(self, f, levels=None, x=None, y=None, z=None, **style):
        """Lines where f(x, y) has the same value, like heights on a map.

            p.contours(lambda x, y: x**2 - y**2)
            p.contours(lambda x, y: x*y, levels=[-1, 0, 1], filled=True)
            p.contours(lambda x, y, z: x**2 + y**2 + z**2, levels=[1, 4])     # in 3D: surfaces

        levels is about how many to show, or a list of them. In 3D the lines of a function of
        x and y are at their heights. f can also be rows of data, as in heatmap().

        Styles: color (one for all), colors, limits (the values for the first and last
        color), width, opacity, filled (color between the lines), labels (their values),
        light, detail, label, visible."""
        return self._add(_ContourLayer(f, self._intervals(x, y, z), levels, self.dimensions,
                                       self.sliders, self._changed, style))

    def heatmap(self, f, x=None, y=None, z=None, at=None, **style):
        """Colors for the values of a function, or of data.

            p.heatmap(lambda x, y: sin(x)*cos(y), colors="turbo")
            p.heatmap([[1, 2, 3], [4, 5, 6]], x=(0, 3), y=(0, 2))      # rows, the lowest y first

        In 3D, f(x, y, z) is shown on cuts through the box, which at=(1, None, 2) puts at
        x = 1 and z = 2. A slider works there too. show="cloud" gives a see-through cloud,
        with more color where the values are high. A function of x and y, or data, is shown
        flat at the height `at`.

        Styles: colors ("viridis", "plasma", "turbo", "coolwarm" or "gray"), limits (the
        values for the first and last color, or else the plot chooses), scale ("normal" or
        "log"), opacity, smooth (blend between data?), detail, label, visible."""
        return self._add(_HeatLayer(f, self._intervals(x, y, z), at, self.dimensions, self.sliders,
                                    self._changed, style))

    def field(self, f, x=None, y=None, z=None, **style):
        """Arrows for a vector field: a VectorField, or a function that returns a list.

            p.field(lambda x, y: [-y, x])
            p.field(VectorField(lambda x, y, z: y, lambda x, y, z: -x, lambda x, y, z: 1/5))
            p.field(gradient(f), colors="plasma", density=30)

        An arrow starts at the place that it belongs to. In 2D, double-click in the page to
        draw the path of something that moves along the arrows, or use .add(x, y) on what this
        returns. x, y and z are the intervals to fill, if not everywhere.

        Styles: density (how many arrows across), length (1 fills the space between them),
        normalize (make them all equally long), width, head (its size), colors (by magnitude),
        color (one for all), limits (the magnitudes for the first and last color), opacity,
        label, visible. The longest 2% are drawn equally long, so that one place where the field
        is huge doesn't make the others too small to see."""
        self._function_check(f)
        return self._add(_ArrowLayer(f, self._intervals(x, y, z), False, self.dimensions, self.sliders,
                                     self._changed, self._follow, style))

    def slopes(self, f, x=None, y=None, z=None, **style):
        """The slope field of y' = f(x, y): short lines that the solutions follow.

            p.slopes(lambda x, y: x - y)

        Double-click in the page to draw the solution through a place, or use .add(x, y) on
        what this returns. In 3D, f(t, y, z) returns both slopes: y' and z'. The styles are
        those of field()."""
        self._function_check(f)
        return self._add(_ArrowLayer(f, self._intervals(x, y, z), True, self.dimensions, self.sliders,
                                     self._changed, self._follow, style))

    def solution(self, f, start, t=None, **style):
        """Solutions of a differential equation, against t. f is written as for solve_ode: it
        gets t, the unknowns, and then their derivatives, and returns the highest derivatives.

            p.solution(lambda t, y: y*(1 - y), (0, 0.1))              # y' = y(1 - y), y(0) = 0.1
            p.solution(lambda t, y, dy: -y, (0, 1, 0))                # y'' = -y, y(0) = 1, y'(0) = 0
            p.solution(lambda t, y: t - y, [(0, 0), (0, 1), (0, 2)])  # three solutions
            p.solution(lambda t, x, y: [x - x*y, x*y - y], (0, 1, 2), t=(0, 30))   # a system

        start has the time and then the values there. Sliders work in it. The times t are what
        to show, if not everything in sight. A system gives a list with a line for each unknown,
        and in 3D one line (t, x, y) for a system of two. .add(0, 3) on a line adds a start.

        The solver keeps about 9 digits, with ordinary floats. The styles are those of
        function(). solve_ode gives a solution with as many digits as you like."""
        self._function_check(f)
        times = None if t is None else _pair(t, "t")
        if times is None and self.dimensions == 3:
            raise ValueError("in 3D this needs the times to show, like t=(0, 20)")
        first = _PathLayer(f, self._starts(start), True, 0, times, None, self.dimensions, self.sliders,
                           self._changed, style)
        if self.dimensions == 3 or first.unknowns == 1:
            return self._add(first)
        if style.get("label") is not None:
            raise ValueError("a system has a line for each unknown, so give them labels one by one, "
                             "like p.solution(...)[0].style(label=\"rabbits\")")
        for part in range(1, first.unknowns):
            first.others.append(_PathLayer(f, first.starts, True, part, times, None, self.dimensions,
                                           self.sliders, self._changed, style, first.others))
        return [self._add(layer) for layer in first.others]

    def trajectory(self, f, start, t=(0, 50), t0=None, **style):
        """The path of a system of differential equations, in the plane or in space.

            p.trajectory(lambda x, y: [x - x*y, x*y - y], (1, 2))          # predator and prey
            s = p.slider("s", 10, 0, 30)                                   # Lorenz, in 3D
            p.trajectory(lambda x, y, z: [s*(y - x), x*(28 - z) - y, x*y - 8*z/3], (1, 1, 1))
            p.trajectory(lambda t, x, y, dx, dy: [-x, -2*y], (1, 1, 0, 0))   # x'' = -x, y'' = -2y

        f can have t as its first variable or leave it out. A VectorField works too. start has
        the values at time t0, or a list of several starts. Without t0 that is time 0, or the
        first of the times t. .add(3, 1) on the result adds a start. In a chaotic system such as
        Lorenz's, the path is only right for t up to about 25, but its shape stays right."""
        self._function_check(f)
        times = _pair(t, "t")
        if t0 is not None and not _ends(times)[0] <= _real(t0, "t0") <= _ends(times)[1]:
            raise ValueError("t0 must be one of the times t")
        return self._add(_PathLayer(f, self._starts(start), False, 0, times, t0, self.dimensions,
                                    self.sliders, self._changed, style))

    @staticmethod
    def _starts(start):
        """One start, or a list of them, as a list."""
        many = isinstance(start, (list, tuple)) and start and isinstance(start[0], (list, tuple, Vector))
        if not many and not isinstance(start, (list, tuple, Vector)) or not len(start):
            raise ValueError("start must have the starting values, like (0, 1)")
        return list(start) if many else [start]

    def _follow(self, arrows, place):
        """Start a path at this place of a field or slope field."""
        if arrows.paths is None or arrows.paths not in self.layers:
            style = {"color": arrows._style["color"], "label": "paths" if not arrows.slopes else "solutions"}
            if arrows.slopes:
                arrows.paths = self.solution(arrows.f, place, **style)
            else:
                arrows.paths = self.trajectory(arrows.f, place, t=(-20, 20), **style)
        else:
            arrows.paths.add(*place)

    def _intervals(self, x, y, z):
        if z is not None and self.dimensions == 2:
            raise ValueError("a 2D plot has no z")
        return [None if r is None else _pair(r, name)
                for r, name in zip((x, y, z)[:self.dimensions], "xyz")]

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

    def scale(self, x=None, y=None, z=None):
        """Change an axis: multiply it by a number above 0, or show a function of it.

            p.scale(x=2)                 # everything is twice as wide
            p.scale(y=log)               # y = 100 is shown at log(100) = 2
            p.scale(x=(3, sqrt))         # 3*sqrt(x)
            p.scale(x=1)                 # an ordinary axis again

        The numbers along the axis change too, so 100 is where it says 2 on a log axis. The
        ranges in Plot() and view() are in those numbers, but the intervals of functions stay
        in ordinary ones. The function must go up wherever it exists, or at least for x >= 0.
        A slider works in it, or as the number."""
        for d, given in enumerate((x, y, z)):
            if given is None:
                continue
            if d == self.dimensions:
                raise ValueError("a 2D plot has no z")
            factor, f = given if isinstance(given, tuple) and len(given) == 2 else \
                (1, given) if callable(given) else (given, None)
            plain = f is None and not isinstance(factor, Slider) and _real(factor, "a scale") == 1
            self._scales[d] = None if plain else _Axis(f, factor, self.sliders)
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

    def _axes_now(self):
        return _Axes(self._scales)

    def _start(self, usual=None):
        """(ranges, equal): the view that the page starts with. In 2D the range of y may be
        None, for as much as fits in the window. usual has ranges for where nothing says more."""
        axes, ranges = self._axes_now(), list(self._ranges)
        shown = [l for l in self.layers if l._style["visible"]]
        graphs, others = [l for l in shown if l.graph], [l for l in shown if not l.graph]
        filled = [l for l in shown if isinstance(l, (_HeatLayer, _ContourLayer))]
        equal = self._settings["equal"]
        if equal is None:
            equal = not any(l.kind == "points" for l in shown) and (self.dimensions == 2 or not graphs)
            equal = equal and self._ranges.count(None) > 0
            equal = equal and not any(l.kind == "solution" and not l.graph for l in shown)
            equal = equal and not any(l.kind in ("field", "slopes") and l.ranges.count(None) == 0
                                      for l in shown)
            equal = equal and not any(r is not None for l in filled for r in l.ranges)
        if None not in ranges:
            return ranges, equal
        found = [l.some_points(ranges, axes) for l in others]
        inputs = self.dimensions - 1
        for d in range(inputs):
            if ranges[d] is None:
                values = [v for points in found for v in points[d]]
                size = 10.0 if self.dimensions == 2 else 5.0
                if values:                    # a heat map alone fills the whole plot
                    exact = len(filled) == len(shown)
                    ranges[d] = (min(values), max(values)) if exact else _spread(values, False)
                else:
                    ranges[d] = usual[d] if usual else axes.usual(d, -size, size)
        if ranges[inputs] is None and (any(points[inputs] for points in found) or usual
                                       or self.dimensions == 3):
            values = [v for points in found for v in points[inputs]]
            around = [v for l in graphs for v in l.some_points(ranges, axes)[inputs]]
            if not values and not around:
                if usual or self.dimensions == 3:
                    ranges[inputs] = usual[inputs] if usual else axes.usual(inputs, -5.0, 5.0)
                return ranges, equal
            if values and len(filled) == len(shown) and not graphs:
                ranges[inputs] = min(values), max(values)
                return ranges, equal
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
            fitted = self._start(ranges)[0]
            if fitted[-1] is None:
                axes = self._axes_now()
                values = [v for l in graphs for v in l.some_points(fitted, axes)[-1]]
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
