"""Plot: functions, curves, surfaces, equations, heat maps and points in one picture."""

import json
import runpy
import sys
import threading

from ..calculus.contours import Path
from ..core import functions
from ..core.float_functions import floor, log10
from ..core.num import Num
from ..core.vector import Vector
from .axes import _Axes, _Axis
from .complex_plane import _DomainLayer, _LinesLayer
from .copies import _CopiesLayer
from .coordinates import _coordinates, _two
from .drawing import _Function, _is_complex_path, _names_of, _need_core, _parts
from .flows import _ArrowLayer, _names, _PathLayer
from .fractals import _FormulaLayer, _FractalLayer, _newton
from .key_points import _KeyLayer, _WHAT
from .layers import _CurveLayer, _ends, _pair, Layer, _PointsLayer, _spread, _SurfaceLayer, _TextLayer
from .levels import _ContourLayer, _EquationLayer, _HeatLayer
from .movable import _MovablePoint
from .pdes import _Moving, _SolutionCurve, _SolutionHeat, _SolutionSurface, _Solver
from .regions import _RegionLayer
from .saving import _kept, _program, _standalone
from .shapes import _ShapeLayer
from .sliders import _real, Slider
from .slopes import _RiemannLayer, _RULES, _tangent_line, _tangent_plane, _TaylorLayer, _Touching
from .statistics import (
    _AreaLayer, _BoxLayer, _CountLayer, _Distribution, _DistributionLayer, _fit, _GivenBars,
    _HistogramLayer, _joint, _JointLayer)
from .systems import _BifurcationLayer, _FlowLayer, _RestingLayer, _SectionLayer
from .tapes import _TapeLayer

__all__ = ["Plot"]

_SETTINGS = {
    "title": None, "theme": "light", "background": None, "grid": True, "small_grid": True,
    "polar_grid": None,
    "x_axis": True, "y_axis": True, "z_axis": True, "x_label": "x", "y_label": "y", "z_label": "z",
    "numbers": True, "text_size": 13, "legend": True, "box": True, "perspective": True,
    "equal": None, "code_box": True, "click_points": False, "x_ticks": None, "y_ticks": None, "z_ticks": None, "true_numbers": False,
}
_ALONG = {"x": (0.0, 0.0), "y": (-90.0, 0.0), "z": (-90.0, 90.0)}      # the angles for looking along an axis
_THEMES = ("light", "dark")


class _Group:
    """The plots that are shown together. They share their sliders."""

    def __init__(self):
        self.plots, self.sliders, self.calls = [], {}, []     # calls: what was added and how, for save()
        self.lock = threading.RLock()        # one at a time, because they share Num.precision too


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
    Coordinates : The coordinate systems, such as polar ones.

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
        p.points(xs, ys)           data points, also with error bars
        p.text("words", 1, 2)      words at a place
        p.key_points(f)            roots, highest and lowest points, and crossings
        p.fit(xs, ys, 1)           the line, or another curve, that fits points best
        p.histogram(data)          how many numbers are in each interval
        p.bars(names, heights)     bars, and p.box(data) makes a box plot
        p.distribution("normal")   a probability distribution
        p.area(f, x=(0, 1))        the area under a curve, with its integral
        p.pde(F, (0, 1), ...)      a partial differential equation, solved as it moves
        p.polar(f)                 r = f(theta). Also p.cylindrical and p.spherical in 3D
        p.in_coordinates(c, f)     a graph in other coordinates, also your own
        p.grid_lines(c)            the lines of a coordinate system or of a complex function
        p.domain_coloring(f)       a complex function in colors
        p.mandelbrot()             the Mandelbrot set. Also p.julia(c) and p.burning_ship()
        p.newton(f)                which root of f Newton's method finds from each place
        p.fractal(lambda z, c: z**3 - z + c)     a fractal of your own
        p.copies([f, g])           a shape made of smaller copies of itself, such as a fern
        p.region(lambda x, y: x < y)       where an inequality holds, or a solid shape in 3D
        p.point("A", (1, 2))       a point that you can drag, for use in functions
        p.draw(Circle((0, 0), 1))  an object of geometry: a line, triangle, conic, sphere, tiling, ...
        p.tape(machine, "1011")    the tape of a Turing machine, step by step
        p.tangent(f, 1)            the tangent there, or in 3D the plane
        p.taylor(f, 0, degree=5)   a Taylor polynomial
        p.riemann(f, x=(0, 1), n=10)       the bars of a Riemann sum
        p.resting_points(F)        where a system stands still, and whether that is stable
        p.flow(F)                  lines along a vector field that fill the plot
        p.section(F, start, z=27)  a slice through an attractor
        p.bifurcation(f, r=(2, 4)) where x ends up when it becomes f(r, x) again and again

    Each of them returns what it added. .style(color="red") on that changes how it looks, and
    p.remove takes it out again. p.scale(x=log) shows log(x) along the x axis. p.save("plot.html")
    makes a file that works without Python, and p.on("click", f) runs f when you click. p.beside() makes
    a second plot next to this one, with the same sliders.

    Examples
    --------
    >>> p = Plot(title="Waves")
    >>> a = p.slider("a", 1, low=0, high=5)
    >>> p.function(lambda x: sin(a*x), color="red")
    <function sin(a*x)>
    >>> p.points([0, 1, 2], [0, 1, 0])
    <points 3 points>
    >>> p.polar(lambda theta: 1 + cos(theta))
    <curve r = 1 + cos(theta)>
    >>> p
    <2D plot of 3 things>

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
        self._join(_Group())
        self.dimensions, self.layers = dimensions, []
        self._version = self._shape = 0      # they go up when something changes, _shape not for sliders
        self._depth = 0                      # above 0 while one method uses another, for save()
        self._cuts = [None] * dimensions     # from where to where each axis is shown in 3D
        self._events, self._running = {}, False
        self._scales = [None] * dimensions   # an _Axis for each axis that isn't ordinary
        self._base = None                    # what the ranges count from, in a very small view
        self._ranges, self._angle = [None] * dimensions, (-60.0, 25.0)
        self._settings, self._server, self._program = dict(_SETTINGS), None, {}
        self._simulation = self._window = None     # what it shows, and a function for a view that moves with it
        self._paused = self._filming = False       # for what runs in each frame
        self.view(x=x, y=y, z=z)
        self.settings(**settings)

    def __repr__(self):
        n = len(self.layers)
        return f"<{self.dimensions}D plot of {n} thing{'' if n == 1 else 's'}>"

    def _join(self, group):
        self._group, self.sliders = group, group.sliders
        group.plots.append(self)

    def _changed(self):
        self._version += 1
        self._shape += 1

    def _moved(self):
        """A slider has another value. The pages can show that without asking for everything again."""
        for plot in self._group.plots:
            plot._version += 1

    # ---- what is in it ----

    def slider(self, name, value=1, low=None, high=None, step=None, loop=False, speed=1, end=None):
        """A number that you can change in the page. Use it in functions like any other:

            a = p.slider("a", 1, low=0, high=5)
            p.function(lambda x: a*x**2)

        Make the slider before the functions that use it. It also works in ranges, such as
        t=(0, a), and as a coordinate of a point. Don't use it in an if statement if you
        can avoid it: that is slower.

        Its Play button moves it up, which takes 8 seconds from low to high. speed=2 is twice as fast, and
        it can be any number from 0. end says what happens at high:

            "back"      it goes back to low, then up again, and so on
            "loop"      it starts again at low, the same as loop=True
            "stop"      it stops there
            "grow"      it never stops, and the number gets larger and larger

        The page can change both, and show a box to type the number in instead of the slider. So can you:
        a.speed = 3, a.end = "stop" and a.box = True. That works for every slider in p.sliders."""
        return self._new_slider(Slider(name, value, low, high, step, self._moved, loop, speed, end))

    def input_box(self, name, value=1, low=None, high=None, speed=1, end=None):
        """A number that you type into a box in the page, instead of moving a slider.

            a = p.input_box("a", 1)
            p.function(lambda x: a*x**2)

        It works in functions like a slider(). Without low and high it can be any number, and Play makes it
        grow by speed each second. With both, the box can become a slider in the page, and Play and end work as for one."""
        return self._new_slider(Slider(name, value, low, high, None, self._moved, speed=speed, end=end, box=True))

    def _new_slider(self, made):
        name = made.name
        if name in self.sliders:
            raise ValueError(f"there is already a slider {name}")
        self.sliders[name] = made
        for plot in self._group.plots:
            plot._changed()
        return made

    @_kept
    def point(self, name, place, on=None, **style):
        """A point that you can drag in the page. Its coordinates are numbers for your functions.

            A = p.point("A", (1, 2))
            B = p.point("B", (3, 1))
            p.function(lambda x: A.y + (B.y - A.y)/(B.x - A.x)*(x - A.x))       # the line through both
            C = p.point("C", 1, on=sin)                                         # it stays on the graph
            p.tangent(sin, C)

        A.x and A.y (and A.z in 3D) work like sliders, and x, y = A does too. A.value has the place as
        it is now, and A.value = (2, 3) moves the point. With on=f the point stays on the graph of f, so
        its place is only x, or (x, y) in 3D. In 3D a point moves across the screen, so turn the plot to
        move it another way.

        The styles are those of points()."""
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"{name!r} can't be a name, use something like 'A'")
        place = list(place) if isinstance(place, (list, tuple, Vector)) else [place]
        if on is not None:
            on = getattr(on, "f", on) if isinstance(on, Layer) else on
            self._function_check(on)
            if len(_names_of(on)) != self.dimensions - 1:
                raise ValueError(f"on must be a function of {'x' if self.dimensions == 2 else 'x and y'}")
        need = self.dimensions - (on is not None)
        if len(place) != need:
            raise ValueError(f"this point needs {need} coordinate{'' if need == 1 else 's'}, not {len(place)}")
        layer = _MovablePoint(name, place, on, self.sliders, self._changed, self._moved, style)
        taken = [s.name for s in layer.numbers_of if s.name in self.sliders]
        if taken:
            raise ValueError(f"there is already a point or a slider with the name {taken[0]}")
        for slider in layer.numbers_of:
            self.sliders[slider.name] = slider
        for plot in self._group.plots:
            plot._changed()
        return self._add(layer)

    def beside(self, dimensions=2, x=None, y=None, z=None, **settings):
        """A new plot that is shown next to this one, and has the same sliders and points.

            p = Plot(dimensions=3)
            r = p.slider("r", 28, low=0, high=60)
            lorenz = lambda x, y, z: [10*(y - x), x*(r - z) - y, x*y - 8*z/3]
            p.trajectory(lorenz, (1, 1, 1))
            q = p.beside()
            q.section(lorenz, (1, 1, 1), z=27)
            p.show()                                   # shows both

        It takes what Plot() does. You can put several beside each other. p.save("both.py") has all of
        them, and an .html file has one."""
        made = Plot(dimensions, x, y, z, **settings)
        made._join(self._group)
        return made

    @_kept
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
        label, visible. For a surface: color, colors ("viridis", "plasma", "turbo", "coolwarm",
        "gray", "water", "glow", "hot" or "soft", which ends as it begins), limits (the values for the first and last color), opacity, mesh (how many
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

    @_kept
    def parametric(self, f, t=None, u=None, v=None, color_by=None, coordinates=None, **style):
        """The points f(t), or the surface f(u, v) in 3D. Or the complex numbers f(t).

            p.parametric(lambda t: [cos(t), sin(2*t)], t=(0, 2*pi()))
            p.parametric(Vector(cos, sin, lambda t: t/5), t=(0, 30))            # in 3D
            p.parametric(lambda u, v: [cos(u)*sin(v), sin(u)*sin(v), cos(v)],
                         u=(0, 2*pi()), v=(0, pi()))                            # a ball
            p.parametric(lambda t: exp(I*t) + exp(3*I*t)/2)                     # complex

        f returns a list or a Vector. A Curve or a Surface works too. t, u and v go from 0
        to 2*pi if you don't say. The styles are those of function(), and color_by=g colors a
        surface by g(u, v).

        If f(t) is one complex number, its real part is x and its imaginary part is y. In 3D, t
        is the height. A path for contour_integral, such as circle(0, 1), works too.

        With coordinates="polar", "spherical" or another system, f returns those coordinates.
        Coordinates() lists them."""
        path = f if isinstance(f, Path) else None
        if path is not None:
            f, t = _along(f), t or (0, len(f.pieces))
        self._function_check(f)
        n, system = len(_names_of(f)), None
        given = f
        if coordinates is not None:
            system = _coordinates(coordinates, self.dimensions)

            def f(*x):
                return _parts(system.place(*_parts(given(*x))))
            f._names = _names_of(given)
        is_complex = False
        if n == 1 and system is None:
            a, b = _ends(self._turn(t, "t"))
            is_complex = _is_complex_path(f, [a + (b - a) * part for part in (0.37, 0.61, 0.83)])
        if is_complex:
            flat = self.dimensions == 2

            def f(t):
                return _two(given(t)) + ([] if flat else [t])
            f._names = _names_of(given)
        if n == 1:
            if u is not None or v is not None:
                raise ValueError("this function has one variable, so give its range as t=(0, 1)")
            if color_by is not None:
                raise ValueError("color_by is only for surfaces")
            layer = _CurveLayer(f, self.dimensions, self._turn(t, "t"), False, self.sliders,
                                self._changed, style)
            if is_complex:
                layer._written = path.label if path else _Function(given, 1, 1, self.sliders).text()
                layer.complex = True
            return self._add(self._in(system, layer, given, self.dimensions))
        if n != 2 or self.dimensions == 2:
            raise ValueError(f"parametric needs a function of 1 variable"
                             f"{' or 2' if self.dimensions == 3 else ''} here, not {n}. "
                             f"Give constants their values first")
        if t is not None:
            raise ValueError("this function has two variables, so give their ranges as u= and v=")
        layer = _SurfaceLayer(f, (self._turn(u, "u"), self._turn(v, "v")), False,
                              self._colorer(color_by), self.sliders, self._changed, style)
        return self._add(self._in(system, layer, given, 3))

    # ---- in other coordinates ----

    def _in(self, system, layer, f, outputs, before="", after=""):
        """The layer, with f as the user wrote it in its label, if it's in other coordinates."""
        if system is not None:
            layer.system = system.name
            layer._written = before + _Function(f, len(_names_of(f)), outputs, self.sliders).text() + after
        return layer

    def _find_in(self, coordinates, f, what="f"):
        """(system, f as a function of x, y (and z)), both for these coordinates of f."""
        if coordinates is None:
            return None, f
        if not callable(f):
            raise ValueError(f"with coordinates, {what} must be a function")
        n = len(_names_of(f))
        system = _coordinates(coordinates, n)
        return system, system._of_places(f)

    @_kept
    def in_coordinates(self, coordinates, f, gives=None, color_by=None, **ranges_and_style):
        """The graph of a function in other coordinates, where one coordinate depends on the others.

            p.in_coordinates("elliptic", lambda v: 1 + sin(5*v)/9)             # u = f(v), in 2D
            p.in_coordinates("toroidal", lambda sigma, phi: 1 + sin(3*phi)/5, gives="tau")   # 3D
            p.in_coordinates(lambda u, v: [u + v, v], sin, v=(0, 10))          # your own system

        coordinates is one of the names that help(Coordinates) lists, a Coordinates, or a function.
        gives is the name of the coordinate that f gives, which is the first one if you don't say. f
        gets the others, in their order. Say from where to where they go by their names, like
        v=(0, 1). The styles and color_by are those of function()."""
        self._function_check(f)
        system = _coordinates(coordinates, self.dimensions)
        names = list(system.names)
        gives = names[0] if gives is None else gives
        if gives not in names:
            raise ValueError(f"gives must be one of {', '.join(names)}")
        free = [name for name in names if name != gives]
        ranges = {k: v for k, v in ranges_and_style.items() if k in names and v is not None}
        style = {k: v for k, v in ranges_and_style.items() if k not in names}
        if gives in ranges:
            raise ValueError(f"f gives {gives}, so it can't have a range")
        if len(_names_of(f)) != len(free):
            raise ValueError(f"here f must be a function of {' and '.join(free)}")
        ranges = [_pair(ranges.get(name, system.ranges[name]), name) for name in free]
        k = names.index(gives)

        def whole(*x):
            return _parts(system.place(*x[:k], f(*x), *x[k:]))
        whole._names = _names_of(f)
        if self.dimensions == 2:
            if color_by is not None:
                raise ValueError("color_by is only for surfaces")
            layer = _CurveLayer(whole, 2, ranges[0], False, self.sliders, self._changed, style)
        else:
            layer = _SurfaceLayer(whole, ranges, False, self._colorer(color_by), self.sliders,
                                  self._changed, style)
        return self._add(self._in(system, layer, f, 1, f"{gives} = "))

    @_kept
    def polar(self, f, theta=None, r=None, **style):
        """The curve r = f(theta) in polar coordinates. In 3D, the surface z = f(r, theta).

            p.polar(lambda theta: 1 + cos(theta))
            p.polar(lambda theta: theta/3, theta=(0, 6*pi()), color="green")     # a spiral
            p.polar(lambda r, theta: r*cos(3*theta), r=(0, 2))                   # in 3D

        theta goes from 0 to 2*pi if you don't say, and r from 0 to 5. Where r is below 0, the point
        is on the other side of the origin. The styles are those of function(). For equations, heat
        maps and vector fields, use implicit() and the others with coordinates="polar"."""
        if self.dimensions == 2:
            return self.in_coordinates("polar", f, r=r, theta=theta, **style)
        return self.in_coordinates("cylindrical", f, gives="z", r=r, theta=theta, **style)

    @_kept
    def cylindrical(self, f, theta=None, z=None, r=None, gives="r", **style):
        """The surface r = f(theta, z) in cylindrical coordinates, in 3D.

            p.cylindrical(lambda theta, z: 2 + sin(z), z=(-6, 6))
            p.cylindrical(lambda r, theta: r**2, gives="z", r=(0, 2))           # z = f(r, theta)

        theta goes from 0 to 2*pi if you don't say, z from -5 to 5 and r from 0 to 5. The styles and
        color_by are those of function(). For a curve, use parametric(..., coordinates="cylindrical")."""
        return self.in_coordinates("cylindrical", f, gives=gives, theta=theta, z=z, r=r, **style)

    @_kept
    def spherical(self, f, theta=None, phi=None, r=None, gives="r", swap=False, **style):
        """The surface r = f(theta, phi) in spherical coordinates, in 3D.

            p.spherical(lambda theta, phi: 2)                                    # a ball
            p.spherical(lambda theta, phi: abs(cos(theta)))
            p.spherical(lambda theta, phi: 1 + sin(3*theta)/5, swap=True)

        theta is the angle from the z axis, from 0 to pi, and phi goes around it from 0 to 2*pi, as in
        physics and in spherical_harmonic. With swap=True it's as in most calculus books: theta goes
        around and phi is the angle from the z axis. f always gets theta first. The styles and
        color_by are those of function()."""
        return self.in_coordinates("spherical-math" if swap else "spherical", f, gives=gives,
                                   theta=theta, phi=phi, r=r, **style)

    @_kept
    def grid_lines(self, coordinates, **ranges_and_style):
        """The lines of a coordinate system, where all coordinates but one stay the same.

            p.grid_lines("elliptic")
            p.grid_lines(lambda z: z**2, x=(0, 2), y=(0, 2))       # where z**2 takes a square grid
            p.grid_lines("spherical", r=(0, 2), lines=6)           # in 3D

        coordinates is as for in_coordinates(). A function of one number is a complex function, and
        this shows what it does to the lines of a grid. Give the ranges by the names of the
        coordinates. Styles: lines (how many each way), color, width, opacity, dash, label, visible."""
        system = _coordinates(coordinates, self.dimensions)
        ranges = {k: v for k, v in ranges_and_style.items() if k in system.names}
        style = {k: v for k, v in ranges_and_style.items() if k not in system.names}
        return self._add(_LinesLayer(system, ranges, self.dimensions, self.sliders, self._changed, style))

    # ---- complex functions ----

    @_kept
    def domain_coloring(self, f, x=None, y=None, **style):
        """A complex function f(z): each place z = x + i*y has a color for the angle of f(z).

            p.domain_coloring(lambda z: (z**2 - 1)/(z**2 + 1))
            p.domain_coloring(gamma, coloring="tiles", x=(-5, 5))
            p.domain_coloring(zeta, surface="log")                               # in 3D
            p.domain_coloring(lambda z: z**3 - 1, surface="sphere")

        With the usual colors, red is for positive numbers and cyan for negative ones. All colors
        meet at a zero, and at a pole they do so the other way around. x and y are the intervals to
        color, if not everywhere.

        coloring says what else to show:
            "phase"         only the angle
            "rings"         also rings, from each of which |f| doubles to the next
            "tiles"         also lines of the same angle, so that there are small squares
            "lines"         also where the real and the imaginary part are whole numbers
            "checkerboard"  black and white squares for the whole numbers, without the angle
            "brightness"    dark near zeros, bright near poles
            a function      your own: g(w) gives [red, green, blue] from 0 to 1 for w = f(z)

        In 3D, surface is the height: "size" for |f|, "log" for ln(1 + |f|), "real", "imag" or
        "flat". With "sphere", the colors are on a ball that has all complex numbers: 0 is at the
        bottom, infinity at the top, and 1 where x is 1.

        Other styles: wheel (the colors for the angles: "rainbow", "soft" with equally bright ones,
        or "blue-orange" that is good for color blindness), opacity, detail, label, visible, and in 3D
        mesh and light."""
        return self._add(_DomainLayer(f, self._intervals(x, y, None) + [None] * (self.dimensions - 2),
                                      self.dimensions, self.sliders, self._changed, style))

    def _flat_only(self):
        if self.dimensions != 2:
            raise ValueError("a fractal needs a 2D plot")

    def _fractal(self, name, x, y, power, fixed, number, fold, upright, style):
        self._flat_only()
        return self._add(_FractalLayer(name, self._intervals(x, y, None), power, fixed, number, fold, upright,
                                       self._changed, style))

    @_kept
    def mandelbrot(self, power=2, start=0, x=None, y=None, **style):
        """The Mandelbrot set, or the same for another power. In 2D.

            p.mandelbrot()
            p.mandelbrot(power=3, colors="ice")
            p.mandelbrot(coloring="distance")

        Each place is a number c. z begins at start and becomes z**power + c again and again. If it
        never gets large, c is in the set, which is black. The other colors say how many steps it
        takes until z is further than 2 from 0. Zoom in to see more: it's worked out again for what
        you see, also far past the digits of ordinary floats if power is a whole number. The mouse
        shows the steps for a place.

        power is a number from 1.1 to 64, and start a number, a pair or a point. Both can be sliders.
        x and y are the intervals to draw it in, if not everywhere. To start further in, give them to
        Plot() instead.

        coloring says what the colors mean:
            "smooth"        the number of steps, without edges between one number and the next
            "bands"         one color for each number of steps
            "distance"      as "smooth", but darker close to the set, so that thin parts show
            "trap"          how close z came to something, inside the set too. trap="point" is for 0,
                            "cross" for the two axes, and "circle" for the circle with radius 1
            a function      your own: g(n, z) gives [red, green, blue] from 0 to 1 for the number of
                            steps and the last z

        Other styles: colors ("fire", "ice", "ember", "rainbow", or a color map of function()), cycle
        (how many steps until the colors begin again, which takes longer each time after that), shift (where they begin, from 0 to 1), inside
        (the color of the set, or None to see through it), max_steps (how many to try before a place
        counts as inside, more when you zoom in if you don't say), orbit_color, opacity, detail, label,
        visible. cycle, shift and max_steps can be sliders too.

        .orbit(c) on the result draws the path of z for one c, which can be a point that you drag:

            m = p.mandelbrot()
            c = p.point("c", (-0.5, 0.5))
            m.orbit(c)"""
        return self._fractal("Mandelbrot set", x, y, power, False, start, False, False, style)

    @_kept
    def julia(self, c, power=2, x=None, y=None, **style):
        """The Julia set of a number c. In 2D.

            p.julia(-0.8 + 0.156*I)
            p.julia((-0.4, 0.6), coloring="trap")

        Each place is the first z, which becomes z**power + c again and again. The places where it
        never gets large are black. c is a number, a pair of numbers or sliders, or a point. To see
        how the Julia sets belong to the Mandelbrot set, drag c over it:

            p = Plot()
            p.mandelbrot()
            c = p.point("c", (-0.8, 0.156))
            q = p.beside()
            q.julia(c)
            p.show()

        The power, the styles and .orbit(z) are those of mandelbrot()."""
        return self._fractal("Julia set", x, y, power, True, c, False, False, style)

    @_kept
    def burning_ship(self, power=2, c=None, start=0, upright=True, x=None, y=None, **style):
        """The Burning Ship, a fractal like the Mandelbrot set with sharp corners. In 2D.

            p.burning_ship()
            p = Plot(x=(-1.81, -1.69), y=(-0.01, 0.08))      # the ship that it's named after
            p.burning_ship(colors="ember")

        z = x + i*y becomes (abs(x) - i*abs(y))**power + c again and again. The usual formula has a
        plus there, which draws the ship upside down when y goes up. upright=False uses that one.
        With a number, a pair or a point for c, you get its Julia set instead.

        The power, start, the styles and .orbit(c) are those of mandelbrot()."""
        return self._fractal("Burning Ship", x, y, power, c is not None, start if c is None else c, True,
                             bool(upright), style)

    @_kept
    def newton(self, f, relax=1, derivative=None, tolerance=1e-6, x=None, y=None, **style):
        """Newton's fractal: which root of f Newton's method finds from each place. In 2D.

            p.newton(lambda z: z**3 - 1)
            p.newton(lambda z: z**4 + 5*z**2 + 4, relax=1.5)
            p.newton(sin, colors="ice")

        Each place is the first z, which becomes z - relax*f(z)/f'(z) again and again, until a step is
        shorter than tolerance. Each root has a color, which is darker where it takes more steps.
        Places that never settle are black. The mouse shows the root and the steps.

        relax is a number, a pair, a slider or a point to drag. Between 0 and 1 the steps are shorter, and
        above 1 longer, which gives wilder edges. derivative is a function for f', if ashmath can't work it
        out.

        coloring is "smooth", "bands" or a function g(n, z) as for mandelbrot(). colors is "roots" or
        one of the color maps there. cycle says how fast the colors get dark: lower is faster. max_steps,
        inside and the other styles, and .orbit(z), are those of mandelbrot()."""
        self._function_check(f)
        if derivative is not None:
            self._function_check(derivative)
        self._flat_only()
        return self._add(_newton(f, relax, derivative, tolerance, self._intervals(x, y, None), self.sliders,
                                 self._changed, style))

    @_kept
    def fractal(self, step, start=0, stop=None, settle=False, tolerance=1e-6, x=None, y=None, **style):
        """A fractal of your own: what happens when z becomes step(z, c) again and again. In 2D.

            p.fractal(lambda z, c: conjugate(z)**2 + c)
            p.fractal(lambda z, c: z**3 - z + c, start=0.5)
            p.fractal(lambda z: (1 + 0.3*I)*sin(z), stop=lambda z: abs(imag(z)) > 50)
            p.fractal(lambda z: z - (z**3 - 1)/(3*z**2), settle=True)
            p.fractal(lambda z: cos(z), settle=True)

        With a function of z and c, each place is a number c, as in the Mandelbrot set. start is the first
        z: a number, a pair, a point, or a function of c. With a function of z alone, each place is the
        first z, as in a Julia set.

        The colors say how many steps it takes until z has left, which is when abs(z) is above 100. stop is
        another condition for that, for z or for z and c. With settle=True, z has to come to rest instead,
        with a step shorter than tolerance. With z alone, each number where it does so then has a color, as
        in newton().

        The styles and .orbit() are those of mandelbrot(), or of newton() if the colors are for the numbers
        where z settles. A function with an if is much slower, so the picture is coarser. Sliders and
        points work in all of these functions."""
        self._function_check(step)
        self._flat_only()
        return self._add(_FormulaLayer(step, start, stop, settle, tolerance, self._intervals(x, y, None),
                                       self.sliders, self._changed, style))

    @_kept
    def copies(self, functions, weights=None, x=None, y=None, **style):
        """A shape made of smaller copies of itself. Each function says where one copy goes. In 2D.

            p.copies([lambda x, y: [x/2, y/2],                      # the Sierpinski triangle
                      lambda x, y: [x/2 + 1/2, y/2],
                      lambda x, y: [x/2 + 1/4, y/2 + 1/2]])
            p.copies([lambda z: (1 + I)*z/2, lambda z: 1 - (1 - I)*z/2], colors="copies")    # a dragon

        A function takes x and y and returns two numbers, or it takes a complex number z and returns one.
        It must bring places closer to each other, at least most of the time. Curved ones such as
        lambda x, y: [sin(x), y/2] work too, and so do sliders and points to drag.

        The picture is made of dots that go through these functions in a random order. weights has a
        number for each function that says how often it is used, such as [85, 7, 7, 1]. If you don't say,
        the dots are about evenly apart. x and y are intervals to draw it in.

        Styles: color, colors ("copies" for a color for each copy, or a color map for how many dots
        there are), points (how many dots, usually about 5 for each pixel), opacity, detail, label,
        visible. When you zoom in, all the dots go where you look. The mouse shows which copy a place
        is in."""
        self._flat_only()
        return self._add(_CopiesLayer(functions, weights, self._intervals(x, y, None), self.sliders,
                                      self._changed, style))

    @staticmethod
    def _colorer(f):
        if f is not None and (not callable(f) or len(_names_of(f)) != 2):
            raise ValueError("color_by must be a function of the surface's two variables")
        return f

    @_kept
    def implicit(self, f, equals=0, x=None, y=None, z=None, coordinates=None, **style):
        """The points where f(x, y) = equals: a curve, or in 3D a surface where f(x, y, z) = equals.

            p.implicit(lambda x, y: x**2 + y**2, 9)                    # x**2 + y**2 = 9
            p.implicit(lambda x, y: sin(x*y), lambda x, y: cos(x))     # sin(x*y) = cos(x)
            p.implicit(lambda x, y, z: x**2 + y**2 - z**2, 1)          # in 3D
            p.implicit(lambda r, theta: r**2 - cos(2*theta), coordinates="polar")

        x, y and z are the intervals to draw it in, if not everywhere. It's found on a fine
        grid, so parts that are smaller than a few pixels, such as a single point, can be
        missed. To use a slider, put it in the function, or give the slider itself as equals.
        With coordinates, f is a function of those, like "polar", and so is equals. The styles are
        those of function(), without mesh."""
        self._function_check(f)
        system, whole = self._find_in(coordinates, f)
        right = self._find_in(coordinates, equals)[1] if callable(equals) else equals
        layer = _EquationLayer(whole, self._intervals(x, y, z), right, self.dimensions, self.sliders,
                               self._changed, style)
        text = ""
        if system is not None:
            text = _Function(equals, len(_names_of(equals)), 1, self.sliders).text() if callable(equals) \
                else getattr(equals, "name", None) or str(equals)
        return self._add(self._in(system, layer, f, 1, after=f" = {text}"))

    @_kept
    def contours(self, f, levels=None, x=None, y=None, z=None, coordinates=None, **style):
        """Lines where f(x, y) has the same value, like heights on a map.

            p.contours(lambda x, y: x**2 - y**2)
            p.contours(lambda x, y: x*y, levels=[-1, 0, 1], filled=True)
            p.contours(lambda x, y, z: x**2 + y**2 + z**2, levels=[1, 4])     # in 3D: surfaces

        levels is about how many to show, or a list of them. In 3D the lines of a function of
        x and y are at their heights. f can also be rows of data, as in heatmap(). With
        coordinates="polar" or another system, it's a function of those coordinates.

        Styles: color (one for all), colors, limits (the values for the first and last
        color), width, opacity, filled (color between the lines), labels (their values),
        light, detail, label, visible."""
        system, whole = self._find_in(coordinates, f)
        layer = _ContourLayer(whole, self._intervals(x, y, z), levels, self.dimensions, self.sliders,
                              self._changed, style)
        return self._add(self._in(system, layer, f, 1))

    @_kept
    def heatmap(self, f, x=None, y=None, z=None, at=None, coordinates=None, **style):
        """Colors for the values of a function, or of data.

            p.heatmap(lambda x, y: sin(x)*cos(y), colors="turbo")
            p.heatmap([[1, 2, 3], [4, 5, 6]], x=(0, 3), y=(0, 2))      # rows, the lowest y first

        In 3D, f(x, y, z) is shown on cuts through the box, which at=(1, None, 2) puts at
        x = 1 and z = 2. A slider works there too. show="cloud" gives a see-through cloud,
        with more color where the values are high. A function of x and y, or data, is shown
        flat at the height `at`. With coordinates="polar" or another system, f is a function of
        those coordinates.

        Styles: colors ("viridis", "plasma", "turbo", "coolwarm", "gray", "water", "glow", "hot" or "soft"), limits (the
        values for the first and last color, or else the plot chooses), scale ("normal" or
        "log"), opacity, smooth (blend between data?), detail, label, visible."""
        system, whole = self._find_in(coordinates, f)
        layer = _HeatLayer(whole, self._intervals(x, y, z), at, self.dimensions, self.sliders,
                           self._changed, style)
        return self._add(self._in(system, layer, f, 1))

    @_kept
    def field(self, f, x=None, y=None, z=None, coordinates=None, **style):
        """Arrows for a vector field: a VectorField, or a function that returns a list.

            p.field(lambda x, y: [-y, x])
            p.field(VectorField(lambda x, y, z: y, lambda x, y, z: -x, lambda x, y, z: 1/5))
            p.field(gradient(f), colors="plasma", density=30)
            p.field(lambda r, theta: [0, 1/r], coordinates="polar")

        An arrow starts at the place that it belongs to. In 2D, double-click in the page to
        draw the path of something that moves along the arrows, or use .add(x, y) on what this
        returns. x, y and z are the intervals to fill, if not everywhere. With coordinates, f gives
        how far each arrow goes along each coordinate, such as outward and around for "polar".

        Styles: density (how many arrows across), length (1 fills the space between them),
        normalize (make them all equally long), width, head (its size), colors (by magnitude),
        color (one for all), limits (the magnitudes for the first and last color), opacity,
        label, visible. The longest 2% are drawn equally long, so that one place where the field
        is huge doesn't make the others too small to see."""
        self._function_check(f)
        system = whole = None
        if coordinates is not None:
            system = _coordinates(coordinates, self.dimensions)
            whole = system._field(f)
        layer = _ArrowLayer(whole or f, self._intervals(x, y, z), False, self.dimensions, self.sliders,
                            self._changed, self._follow, style)
        return self._add(self._in(system, layer, f, self.dimensions))

    @_kept
    def slopes(self, f, x=None, y=None, z=None, **style):
        """The slope field of y' = f(x, y): short lines that the solutions follow.

            p.slopes(lambda x, y: x - y)

        Double-click in the page to draw the solution through a place, or use .add(x, y) on
        what this returns. In 3D, f(t, y, z) returns both slopes: y' and z'. The styles are
        those of field()."""
        self._function_check(f)
        return self._add(_ArrowLayer(f, self._intervals(x, y, z), True, self.dimensions, self.sliders,
                                     self._changed, self._follow, style))

    @_kept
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

    @_kept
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

    @_kept
    def points(self, *numbers, coordinates=None, error=None, x_error=None, y_error=None, **style):
        """Data points: a list for each coordinate, or one list of points.

            p.points([1, 2, 3], [2, 4, 8])
            p.points([(1, 2), (2, 4), (3, 8)], shape="cross", line=True)
            p.points([1, 2, 3], [0, pi()/2, pi()], coordinates="polar")
            p.points([1, 2, 3], [2, 4, 8], error=0.5)                 # error bars
            p.points([1, 2, 3], [2, 4, 8], error=[0.5, (0.2, 1), 1], x_error=0.1)

        error draws error bars for the last coordinate, y in 2D and z in 3D. It's one number for
        all points, or a list with one for each, where (down, up) has two different ones. x_error
        and y_error do the same for the other coordinates.

        Styles: color, size, opacity, shape ("circle", "square" or "cross"), line (join
        them?), width (of that line and of error bars), label, visible."""
        if len(numbers) == 1:
            points = [tuple(p) for p in numbers[0]]
            if any(len(p) != self.dimensions for p in points):
                raise ValueError(f"each point needs {self.dimensions} coordinates")
            numbers = list(zip(*points)) or [()] * self.dimensions
        if len(numbers) != self.dimensions:
            raise ValueError(f"a {self.dimensions}D plot needs {self.dimensions} coordinates, "
                             f"not {len(numbers)}")
        system = None if coordinates is None else _coordinates(coordinates, self.dimensions)
        errors = [x_error, y_error, None][:self.dimensions]
        if error is not None:
            if errors[-1] is not None:
                raise ValueError("give error or y_error, not both")
            errors[-1] = error
        if system is not None and any(e is not None for e in errors):
            raise ValueError("error bars need ordinary coordinates")
        layer = _PointsLayer(numbers, self._changed, style, system, errors)
        layer.system = system and system.name
        return self._add(layer)

    @_kept
    def text(self, words, *place, **style):
        """Words at a place in the plot.

            p.text("highest point", 0, 1)
            p.text("here", a, sin(a), dot=False)        # with a slider a

        In the page, a click on something in the plot pins its values there, and "Copy as code" gives
        a line like this for them.

        Styles: color, size (of the letters), dot (show the place?), opacity, visible."""
        if not isinstance(words, str):
            raise TypeError("the words must be text")
        if len(place) != self.dimensions:
            raise ValueError(f"a {self.dimensions}D plot needs {self.dimensions} coordinates, not {len(place)}")
        return self._add(_TextLayer(words, place, self._changed, style))

    @_kept
    def key_points(self, *functions, show=("roots", "extremes", "crossings"), x=None, y=None, **style):
        """Marks for the roots, the highest and lowest points, and the crossings of functions.

            p.key_points(lambda x: x**3 - 3*x)
            p.key_points(sin, lambda x: x/2)                       # also where they cross
            p.key_points(p.function(cos), show="extremes")         # adds cos and marks it
            p.key_points(lambda x, y: x**3 - 3*x + y**2)           # in 3D: peaks, pits and saddles

        A function can be one that was added to the plot. This only adds the marks, for the part
        that you see, or for the intervals x and y.

        In 2D proven_roots finds them. A filled mark is proven to be there. A hollow one isn't, for
        example where the graph touches 0 without crossing it. The legend says "all proven" if it's
        also sure that none is missing in what you see. In 3D ordinary floats look for places where the
        surface is level, so that nothing is proven.

        .found on the result has the points in the part that was drawn last. show is one or more of
        "roots", "extremes" and "crossings". In 3D only "extremes" counts. The styles are those of
        points()."""
        show = (show,) if isinstance(show, str) else tuple(show)
        if not show or any(s not in _WHAT for s in show):
            raise ValueError(f"show must be one or more of {', '.join(_WHAT)}")
        if not functions:
            raise ValueError("key_points needs a function")
        made = []
        for f in functions:
            f = getattr(f, "f", f) if isinstance(f, Layer) else f
            self._function_check(f)
            if len(_names_of(f)) != self.dimensions - 1:
                raise ValueError(f"in a {self.dimensions}D plot, key_points needs functions of "
                                 f"{'x' if self.dimensions == 2 else 'x and y'}")
            made.append(_Function(f, self.dimensions - 1, self.dimensions, self.sliders, self.dimensions - 1))
        if self.dimensions == 3:
            show = ("extremes",)
        else:
            show = tuple(s for s in _WHAT if s in show and (s != "crossings" or len(functions) > 1))
        return self._add(_KeyLayer(made, show, self._intervals(x, y, None)[:self.dimensions - 1],
                                   self.dimensions, self.sliders, self._changed, style))

    # ---- geometry ----

    @_kept
    def draw(self, *things, **style):
        """Objects of geometry: lines, circles, triangles, conics, planes, spheres and so on.

            p.draw(Circle((0, 0), 2), Line((0, 0), (1, 1)))
            p.draw(HyperbolicPlane(), color="gray")
            p.draw(HyperbolicPlane().tiling(7, 3))                 # a list is one layer

        For something that moves, give a function. Its inputs are the names of sliders, and of points
        from point():

            A, B, C = p.point("A", (0, 0)), p.point("B", (4, 0)), p.point("C", (1, 3))
            p.draw(lambda A, B, C: Triangle(A, B, C))
            p.draw(lambda A, B, C: Triangle(A, B, C).circumcircle(), color="red")

        These can be drawn: a point (x, y), and

            Euclidean        Line, Segment, Ray, Circle, Polygon, Triangle, Conic, and in 3D also Plane,
                             Sphere and Quadric
            affine           AffineSubspace, and an AffineMap, which shows what it does to a grid from -5 to 5
                             and to the square between 0 and 1, or in 3D to the cube
            projective       ProjectiveMap, also as a grid, and the ProjectivePlane of a finite field. A
                             ProjectivePoint or ProjectiveLine is an ordinary one in 2D. In 3D it is the line or
                             the plane through the origin that it stands for
            non-Euclidean    HyperbolicPlane, SphericalPlane, and their lines, segments, polygons, circles and
                             tilings. A sphere and the model "hyperboloid" need a 3D plot, the others a 2D one
            metric           MetricBall, and a FiniteMetricSpace, with lines between points that have no other
                             one on the way. Points that aren't coordinates are placed as well as
                             the distances allow
            meshes           a TriangleMesh, with all its triangles
            order            a Poset, as its Hasse diagram: what is higher up is above, along the lines
            graphs           a Graph, without crossings if that is possible, and a DirectedGraph, with arrows. Several
                             edges between two vertices are bent, and loops are round. Weights
                             that aren't all 1 are at the edges. A part of a graph, such as
                             G.minimum_spanning_tree() or G.subgraph(some), has the same places as G, so you
                             can draw it on top in another color. In 3D there are no names and weights
            machines         a FiniteAutomaton, PushdownAutomaton or any Turing machine, with what is read at the arrows.
                             A state that accepts has a ring around it, and an arrow from nowhere leads to the start
            logic            a KripkeModel: its worlds, with what is true in each. Arrows from every world to itself are left out
            trees            a Hydra, what Grammar.parse gives, and a proof from LinearSequent or ParaconsistentLogic. Several in a list stand
                             next to each other

        Each thing is a layer of its own, and you get the layer, or a list of them. A list of things is one
        layer. In 3D it can't mix surfaces with lines and points.

        Styles: color, width, dash, opacity, label, visible, fill (how solid the inside is, from 0 to 1)
        and size (of dots). For surfaces: color, opacity, light, mesh (0 for no lines on it), label, visible.
        Points have the styles of points(), a MetricBall those of region(), and a Quadric those of implicit()."""
        if not things:
            raise ValueError("draw needs something to draw")
        # All of them are made before the first one is added, so that a mistake adds nothing.
        made = [_ShapeLayer(thing, self.dimensions, self, self._changed, style) for thing in things]
        for layer in made:
            self._add(layer)
        return made[0] if len(made) == 1 else made

    @_kept
    def tape(self, machine, tape="", steps=None, at=None, states=True, **style):
        """The tape of a Turing machine: a row of cells for each step, and time goes down.

            p.tape(TuringMachine("1RB1LB_1LA1RZ"))
            p.tape(busy_beaver(5))                         # zoom out or move down for more and more steps
            p.tape(busy_beaver(5), steps=50_000_000)       # all of it, and it halts after 47176870
            p.tape(add_one, "1011")                        # with an input

        The head is orange. Large cells show their signs, and beside each row is the number of the step and the state. The
        cells are drawn as shapes and not as an image, so they stay sharp when you zoom in.

        There is no limit to the steps. A machine that halts within 1000 is shown whole. Of others you see the first 100, and the
        plot works out more when you move down or zoom out. With steps=2000 the picture ends there and shows all of it. Millions
        of steps take less than a second. If the rows get lower than a pixel, some are left out until you zoom in. It only has to stop if the head has been
        in 100 million cells.

        With at=3 you see only the tape after 3 steps, below the states and the rule that comes next. at can be a slider.
        TuringMachine.animate makes one, so that the machine runs, also further than steps says. states=False leaves out the states
        there. A tape with more than 19 cells then moves along, with the head in the middle. With cells=51 you see 51 of them, and with
        full=True all that were used so far, in cells that get smaller as the tape gets longer. The page can change both.

        If the plot is empty, this turns off its axes and grid. The cell x has its middle at x, the first sign of the input is
        at 0, and the row for step n is at y = -n.

        Styles: color (of the first sign that isn't blank), opacity, label, visible, and with at also full and cells."""
        if self.dimensions != 2:
            raise ValueError("a tape needs a 2D plot")
        layer = _TapeLayer(machine, tape, steps, at, states, self._changed, style)
        if not self.layers:
            self.settings(axes=False, grid=False)
        return self._add(layer)

    # ---- inequalities and calculus ----

    @_kept
    def region(self, condition, x=None, y=None, z=None, **style):
        """The places where a condition holds: a shaded region, or in 3D a solid shape.

            p.region(lambda x, y: x**2 + y**2 < 4)
            p.region(lambda x, y: (y >= x**2) & (y < 4))           # both
            p.region(lambda x, y: (x < 0) | (y < 0))               # at least one of them
            p.region(lambda x, y, z: x**2 + y**2 + z**2 <= 9)      # in 3D

        Join conditions with & and |, and turn one around with ~. Each needs brackets, because & comes
        before < in Python. "and", "or" and a < x < b work too, but then Python is called for every
        place, which is slow. x, y and z are the intervals to look in, if not everywhere.

        In 2D the edge has dashes if it doesn't belong to the region, as for <. With several
        conditions that's only so if none of them has its edge.

        Styles: color, fill (how solid the inside is, from 0 to 1), width and dash (of the edge),
        opacity, detail, label, visible. In 3D: color, colors, opacity, light, detail, label, visible."""
        self._function_check(condition)
        return self._add(_RegionLayer(condition, self._intervals(x, y, z), self.dimensions, self.sliders,
                                      self._changed, style))

    @_kept
    def tangent(self, f, at, x=None, y=None, **style):
        """The tangent of y = f(x) at a place. In 3D, the plane that touches z = f(x, y).

            a = p.slider("a", 1, low=-3, high=3)
            p.function(sin)
            p.tangent(sin, a)                                      # it moves with the slider
            p.tangent(lambda x, y: x*y, (1, 2), x=(0, 2), y=(1, 3))      # in 3D

        at can also be a point from point(). The legend has the slope as it is now. x and y are the
        intervals to draw it on, if not everywhere. The styles are those of function()."""
        f = getattr(f, "f", f) if isinstance(f, Layer) else f
        self._function_check(f)
        n = self.dimensions - 1
        if len(_names_of(f)) != n:
            raise ValueError(f"a {self.dimensions}D plot needs a function of {'x' if n == 1 else 'x and y'}")
        place = list(at)[:n] if isinstance(at, _MovablePoint) else \
            list(at) if isinstance(at, (tuple, list, Vector)) else [at]
        if len(place) != n:
            raise ValueError(f"at must be {'one number' if n == 1 else 'two numbers, like (1, 2)'}")
        place = [v if isinstance(v, Slider) else Num(v) for v in place]
        if n == 1:
            if y is not None:
                raise ValueError("y is only for 3D plots")
            return self._add(_tangent_line(f, place, None if x is None else _pair(x, "x"), self.sliders,
                                           self._changed, style))
        return self._add(_tangent_plane(f, place, tuple(self._intervals(x, y, None)[:2]), self.sliders,
                                        self._changed, dict({"opacity": 0.7}, **style)))

    @_kept
    def taylor(self, f, at=0, degree=3, x=None, **style):
        """The Taylor polynomial of f around a place, in 2D.

            n = p.slider("n", 3, low=0, high=15, step=1)
            p.function(sin)
            p.taylor(sin, 0, n)                                    # it gets better as n goes up

        at and degree can be sliders, or at a point from point(). x is the interval to draw it on, if
        not everywhere. The styles are those of function(). taylor(f, at, degree) without a plot gives
        the polynomial itself."""
        f = getattr(f, "f", f) if isinstance(f, Layer) else f
        self._function_check(f)
        if self.dimensions != 2 or len(_names_of(f)) != 1:
            raise ValueError("taylor needs a 2D plot and a function of x")
        at = at.x if isinstance(at, _MovablePoint) else at
        for end in (degree.low, degree.high) if isinstance(degree, Slider) else (degree,):
            if not 0 <= _real(end, "degree") <= 40:
                raise ValueError("degree must be from 0 to 40")
        return self._add(_TaylorLayer(f, at, degree, None if x is None else _pair(x, "x"), self.sliders,
                                      self._changed, style))

    @_kept
    def riemann(self, f, x, y=None, n=10, rule="left", **style):
        """The bars of a Riemann sum, which come close to the integral.

            n = p.slider("n", 5, low=1, high=100, step=1)
            p.riemann(sin, x=(0, pi()), n=n)
            p.riemann(sin, x=(0, pi()), n=n, rule="trapezoid")
            p.riemann(lambda x, y: x*y, x=(0, 1), y=(0, 1), n=8)         # in 3D: boxes, 8 each way

        rule says where a bar gets its height: at its "left" side, its "right" side or in the
        "middle". "trapezoid" has slanted tops, only in 2D. The legend has the sum. .sum() gives it, and
        area() shows the integral. The styles are those of bars()."""
        f = getattr(f, "f", f) if isinstance(f, Layer) else f
        self._function_check(f)
        if len(_names_of(f)) != self.dimensions - 1:
            raise ValueError(f"a {self.dimensions}D plot needs a function of {'x' if self.dimensions == 2 else 'x and y'}")
        if (y is None) != (self.dimensions == 2):
            raise ValueError("y is only for 3D plots" if y is not None else "in 3D this also needs the range of y")
        if rule not in _RULES or rule == "trapezoid" and self.dimensions == 3:
            raise ValueError(f"rule must be one of {', '.join(_RULES[:6 - self.dimensions])}")
        ranges = [_pair(x, "x")] + ([] if y is None else [_pair(y, "y")])
        return self._add(_RiemannLayer(f, ranges, n, rule, self.sliders, self._changed, style))

    # ---- systems in the long run ----

    @_kept
    def resting_points(self, f, x=None, y=None, z=None, **style):
        """The places where a system of differential equations stands still, in what you see.

            rabbits = lambda x, y: [x - x*y, x*y - y]
            p.flow(rabbits)
            p.resting_points(rabbits)

        f is written as for trajectory(), without a time. A filled mark is stable: what starts
        close to it comes closer. A hollow one isn't. The label at the mouse says which kind it is: a
        node, a spiral, a saddle or a center. That comes from the derivatives there, and is "undecided"
        where they don't tell. The search uses ordinary floats and starts from many places, so it can miss
        some. .found has the points that were drawn last. x, y and z are the intervals to look in.
        The styles are those of points()."""
        self._function_check(f)
        self._system_check(f)
        return self._add(_RestingLayer(f, self._intervals(x, y, z), self.dimensions, self.sliders,
                                       self._changed, style))

    def _system_check(self, f):
        if len(_names(f)) != self.dimensions:
            raise ValueError(f"this needs a function of {self.dimensions} variables, not {len(_names(f))}")

    @_kept
    def flow(self, f, x=None, y=None, z=None, **style):
        """Lines along a vector field that fill the plot evenly, with arrows on them.

            p.flow(lambda x, y: [y, -sin(x)])
            p.flow(VectorField(lambda x, y, z: y, lambda x, y, z: -x, lambda x, y, z: 1/5))

        field() has arrows for how strong the field is, and this shows only where it goes. x, y and z
        are the intervals to fill, if not everywhere.

        Styles: density (how many lines across), head (the size of the arrows), color, width, opacity,
        dash, label, visible."""
        self._function_check(f)
        self._system_check(f)
        return self._add(_FlowLayer(f, self._intervals(x, y, z), self.dimensions, self.sliders,
                                    self._changed, style))

    @_kept
    def section(self, f, start, t=(0, 500), up=True, **at_and_style):
        """A slice through an attractor: where a path in space goes through a plane.

            lorenz = lambda x, y, z: [10*(y - x), x*(28 - z) - y, x*y - 8*z/3]
            p.section(lorenz, (1, 1, 1), z=27)

        f and start are those of trajectory(), for three unknowns. Say where to cut with the name of
        one of them. In 2D the plot shows the other two, and in 3D the points are in their places. Only
        the times when it goes up through the plane count, or with up=False down. t has the times. Give
        it a later start to leave out how the path gets to the attractor. Sliders work in all of them.

        The styles are those of points()."""
        self._function_check(f)
        names = _names(f)
        given = [name for name in names if name in at_and_style]
        if len(names) != 3 or len(given) != 1:
            raise ValueError("section needs a function of three variables, and where to cut one of them, like z=27")
        start = list(start)
        if len(start) != 3:
            raise ValueError("start needs three numbers")
        style = {k: v for k, v in at_and_style.items() if k not in given}
        times = _pair(t, "t")
        if _ends(times)[0] < 0:
            raise ValueError("t must start at 0 or later")
        return self._add(_SectionLayer(f, start, names.index(given[0]), at_and_style[given[0]], times, bool(up),
                                       self.dimensions, self.sliders, self._changed, style))

    @_kept
    def bifurcation(self, f, r, start=0.5, skip=500, **style):
        """Where x ends up for each r, when x becomes f(r, x) again and again. In 2D.

            p.bifurcation(lambda r, x: r*x*(1 - x), r=(2.5, 4))

        r has the numbers to go through, and start is the first x. The first `skip` steps aren't
        shown, because x may still be on its way. Places that x comes back to often are darker. Zoom in
        to see more: it's worked out again for what you see.

        Styles: color, opacity, detail, label, visible."""
        self._function_check(f)
        if self.dimensions != 2 or len(_names_of(f)) != 2:
            raise ValueError("bifurcation needs a 2D plot and a function of r and x")
        if not isinstance(skip, int) or not 0 <= skip <= 100000:
            raise ValueError("skip must be a whole number from 0 to 100000")
        return self._add(_BifurcationLayer(f, _pair(r, "r"), start, skip, self.sliders, self._changed, style))

    # ---- statistics ----

    @_kept
    def fit(self, *numbers, start=None, x=None, y=None, **style):
        """The curve that fits points best, by least squares. In 3D, the surface.

            p.points(xs, ys)
            p.fit(xs, ys, 1)                                             # a line
            p.fit(xs, ys, 3, dash="dashed")                              # a polynomial of degree 3
            p.fit(xs, ys, lambda x, a, b: a*exp(b*x), start=[1, 1])      # any curve
            p.fit(xs, ys, zs, 2)                                         # in 3D: a polynomial in x and y

        After the points comes the degree of a polynomial, or a function of x (and y in 3D) and
        then its parameters. start is a guess for those, or 1 for each if you leave it out. The
        legend shows R², the part of the variance that the curve explains. What found the curve is
        in .found: a Polynomial, a LinearRegression in 3D, or a CurveFit with its .parameters.

        This draws only the curve. x and y are the intervals to draw it on, if not everywhere. The
        styles are those of function()."""
        if len(numbers) != self.dimensions + 1:
            raise ValueError(f"fit needs {self.dimensions} lists of numbers, and then the degree of a "
                             "polynomial or a function")
        *numbers, by = numbers
        f, found, good = _fit([list(c) for c in numbers], by, start)
        layer = self.function(f, x, y, **style) if self.dimensions == 3 else self.function(f, x, **style)
        layer._written, layer.found, layer.uneven = layer._usual_text() + good, found, True
        return layer

    @_kept
    def distribution(self, name, *parameters, show="density", area=None, correlation=None, **style):
        """A probability distribution.

            p.distribution("normal")                          # mean 0 and standard deviation 1
            p.distribution("normal", 100, 15, area=(85, 115))      # with the chance of that
            p.distribution("binomial", 10, 0.3)                    # bars, because it's for counts
            p.distribution("gamma", 2, 1, show="cumulative")       # the chance to be at most x
            p.distribution("normal", (0, 1), (1, 2), correlation=0.7)      # in 3D

        The names and parameters are those of normal_pdf and so on: "normal" (mean, sd), "gamma"
        (shape, scale), "beta" (a, b), "t" (df), "chi_square" (df), "f" (df1, df2), "exponential"
        (scale), "uniform" (from, to), "binomial" (n, p) and "poisson" (mean). Sliders work as
        parameters. For something like a slider divided by 2, use function() with
        lambda x: normal_pdf(x, a/2).

        area=(a, b) also shades the part from a to b, and the legend says how likely that is. Then
        you get a list of two things, the curve and the area.

        In 3D this is the density of two variables x and y that both have the distribution. A pair
        as a parameter has the one for x and the one for y. They are independent, except that
        "normal" can have a correlation.

        The styles are those of function(), and for counts those of bars()."""
        if show not in ("density", "cumulative"):
            raise ValueError('show must be "density" or "cumulative"')
        if self.dimensions == 2:
            if correlation is not None:
                raise ValueError("correlation is only for 3D plots")
            given = _Distribution(name, parameters)
            if given.counts and show == "density":
                made = _CountLayer([given], self._changed, style, given.text())
            else:
                made = _DistributionLayer(given, show, self.sliders, self._changed, style)
            self._know(given)
            if area is None:
                return self._add(made)
            if given.counts:
                raise ValueError("area is only for distributions that have a density")
            if show != "density":
                raise ValueError('area needs show="density"')

            def chance(ends):
                a, b = ends
                return f"P({a:.4g} < x < {b:.4g}) = {given.chance(a, b):.4g}"
            shaded = _AreaLayer(given.density, [_pair(area, "area")], 0, 2, self.sliders, self._changed,
                                {"color": style["color"]} if style.get("color") else {}, chance)
            return [self._add(made), self._add(shaded)]
        if area is not None:
            raise ValueError("area is only for 2D plots. In 3D, area() works for any function")
        pairs = [q if isinstance(q, (tuple, list)) else (q, q) for q in parameters]
        if any(len(q) != 2 for q in pairs):
            raise ValueError("a pair has the parameter for x and the one for y")
        given = [_Distribution(name, [q[side] for q in pairs]) for side in (0, 1)]
        for one in given:
            self._know(one)
        text = given[0].text() if given[0].text() == given[1].text() else " and ".join(d.text() for d in given)
        if correlation is not None:
            text += f", correlation {getattr(correlation, 'name', None) or f'{_real(correlation):g}'}"
        f = _joint(*given, show, correlation)
        if given[0].counts and show == "density":
            return self._add(_CountLayer(given, self._changed, style, text))
        return self._add(_JointLayer(f, given, text, self.sliders, self._changed, style))

    def _know(self, given):
        """The sliders of a distribution must be those of this plot."""
        for p in given.parameters:
            if isinstance(p, Slider) and self.sliders.get(p.name) is not p:
                raise ValueError(f"the slider {p.name} belongs to another plot")

    @_kept
    def area(self, f, x, y=None, to=0, **style):
        """The area between a curve and the x axis, with its integral. In 3D, the volume.

            p.area(lambda x: x**2, x=(0, 2))
            p.area(sin, x=(0, pi()), to=cos)                          # between two curves
            p.area(lambda x, y: 4 - x**2 - y**2, x=(-1, 1), y=(-1, 1))      # in 3D: below a surface

        to is the other side, a number or a function. The legend shows the integral of f - to, so
        parts where f is lower count as negative. Sliders work in the functions and in the ranges.
        This draws only the area, so use function() for the curve.

        Styles: color, fill (how solid the inside is, from 0 to 1), width (of the two ends), opacity,
        label, visible. In 3D: color, colors, opacity, mesh, light, label, visible."""
        self._function_check(f)
        if len(_names_of(f)) != self.dimensions - 1:
            raise ValueError(f"a {self.dimensions}D plot needs a function of {'x' if self.dimensions == 2 else 'x and y'}")
        if (y is None) != (self.dimensions == 2):
            raise ValueError("y is only for 3D plots" if y is not None else "in 3D this also needs the range of y")
        ranges = [_pair(x, "x")] + ([] if y is None else [_pair(y, "y")])
        return self._add(_AreaLayer(f, ranges, to, self.dimensions, self.sliders, self._changed, style))

    @_kept
    def histogram(self, *data, bins=None, density=False, cumulative=False, **style):
        """How many of the numbers are in each interval.

            p.histogram(normal_sample(1000))
            p.histogram(data, bins=20, density=True)
            p.histogram(data, bins=[0, 1, 2, 5, 10])
            p.histogram(xs, ys)                                    # in 3D

        bins is how many intervals, or a list of their ends. Without it the plot chooses. A number at
        the end of an interval counts for the next one. In 3D, bins can be a pair with one for x and one
        for y.

        With density=True all bars together have the area 1 (or the volume 1), so that a distribution
        fits on top. With cumulative=True each bar also counts all numbers before it. The styles are
        those of bars()."""
        if len(data) != self.dimensions - 1:
            raise ValueError(f"a {self.dimensions}D histogram needs "
                             f"{'one list of numbers' if self.dimensions == 2 else 'a list of x and one of y'}")
        return self._add(_HistogramLayer([list(c) for c in data], bins, bool(density), bool(cumulative),
                                         self._changed, style))

    @_kept
    def bars(self, *places_and_heights, thick=0.8, **style):
        """Bars with the heights that you give.

            p.bars(["red", "green", "blue"], [3, 5, 2])
            p.bars([1, 2, 3], [3, 5, 2], color="green")
            p.bars([1, 1, 2, 2], [1, 2, 1, 2], [3, 5, 2, 4])           # in 3D: x, y and the height

        In 2D, names in place of numbers put the bars at 1, 2, 3, ... with the names below them. thick
        is the part of the room between two places that a bar fills. A slider works as a height.

        Styles: color, fill (how solid the inside is, from 0 to 1), width (of the edges), opacity,
        label, visible. In 3D: color, colors (by height), limits, opacity, light, label, visible."""
        if len(places_and_heights) != self.dimensions:
            raise ValueError(f"a {self.dimensions}D plot needs {'the places' if self.dimensions == 2 else 'x, y'}"
                             " and the heights of the bars")
        *places, heights = [list(c) for c in places_and_heights]
        return self._add(_GivenBars(places, heights, thick, self._changed, style))

    @_kept
    def box(self, data, names=None, **style):
        """A box plot of a list of numbers, or of several lists. Only in 2D.

            p.box([2, 3, 3, 4, 5, 9])
            p.box([first, second], names=["first", "second"])

        The box is the middle half of the numbers, and the line in it is the median. The whiskers
        go to the last numbers that are at most 1.5 times the height of the box away from it. Dots
        are the ones further out. The quartiles are those of quantile().

        Styles: color, fill (how solid the box is, from 0 to 1), width, size (of the dots), opacity,
        label, visible."""
        if self.dimensions != 2:
            raise ValueError("a box plot needs a 2D plot")
        data = list(data)
        groups = data if data and isinstance(data[0], (list, tuple, Vector)) else [data]
        return self._add(_BoxLayer(groups, names, self._changed, style))

    # ---- partial differential equations ----

    @_kept
    def pde(self, equation, domain=None, boundary=None, initial=None, t=(0, 1), show=None, **style):
        """The solution of a partial differential equation, with a slider for the time.

            heat = lambda t, x, u, D: D("x", "x")
            p.pde(heat, (0, 1), {"all": 0}, lambda x: sin(pi()*x), t=(0, 0.3))
            p.pde(heat, (0, 1), {"all": 0}, lambda x: sin(pi()*x), show="curve")
            p.pde(lambda t, x, y, u, D: D("x", "x") + D("y", "y"), [(0, 1), (0, 1)],
                  {"all": 0}, [lambda x, y: x*y*(1 - x)*(1 - y), 0])           # a wave
            p.pde(solve_pde(...))

        The equation, domain, boundary and initial are written as for solve_pde, and what solve_pde
        returns works too. t has the times from the start to the end. Sliders work in all of them
        but the domain.

        With x alone, 2D shows u(x, t) as a heat map, or with show="curve" as a curve that moves,
        and 3D shows it as a surface. With x and y, 2D shows a heat map and 3D a surface, which both
        move. A slider with the name of the time appears for what moves, and Play in the page shows
        it from start to end. Several solutions share it. .time on the result is that slider. An
        equation without a time gives a curve, a heat map or a surface that stays.

        This solves the equation in ordinary floats, on a grid of 200 places for x, or 80 by 80 for
        x and y. That is right to about 3 digits where the solution is smooth. detail=2 takes twice as
        many places each way. It says so if the solution gets infinite. solve_pde gives values with
        digits that are checked.

        Styles: those of heatmap(), function() or a surface, and detail."""
        solver = _Solver(equation, domain, boundary, initial, self.sliders)
        flat, one = self.dimensions == 2, solver.dims == 1
        if show not in (None, "heat", "curve"):
            raise ValueError('show must be "heat" or "curve"')
        if show == "curve" and not (flat and one):
            raise ValueError('show="curve" needs a 2D plot and an equation with one space variable')
        if show == "heat" and not (flat and (solver.timed or not one)):
            raise ValueError('show="heat" needs a 2D plot, and x and y or x and a time')
        if one and not solver.timed and not flat:
            raise ValueError("this solution is a curve, so it needs a 2D plot")
        times = _pair(t, "t") if solver.timed else None
        way = "plane" if not one else "line" if show == "curve" or not solver.timed else "history"
        time = None
        if solver.timed and way != "history":
            name = _names_of(solver.F)[0]
            time = self.sliders.get(name)
            if time is None:
                time = self.slider(name, _ends(times)[0], *_ends(times), loop=True)
                time.how = None                  # p.pde makes it
            else:
                time.low, time.high = min(time.low, _ends(times)[0]), max(time.high, _ends(times)[1])
        solver.time = time
        curve = flat and way == "line"
        kind = _SolutionCurve if curve else _SolutionHeat if flat else _SolutionSurface
        detail = [1.0]
        if curve:
            detail[0] = _real(style.pop("detail", 1), "detail")
            if not 0.1 <= detail[0] <= 4:
                raise ValueError("detail must be from 0.1 to 4")
        moving = _Moving(solver, way, times, time, not flat or curve, lambda: detail[0])
        places = list(solver.domain) + ([times] if way == "history" else [])
        layer = kind(moving, places, self._changed, style)
        if not curve:
            moving.detail = lambda: layer._style["detail"]
        frames = moving.frames()                 # to see mistakes now
        if not frames.count:
            raise ArithmeticError(frames.problem())
        return self._add(layer)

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
        polar_grid          circles and angles as the grid, only in 2D. The plot does that by
                            itself if everything in it is in polar coordinates
        x_axis, y_axis, z_axis      each axis, with its numbers and its label
        axes                all of them at once
        x_label, y_label, z_label   their names
        numbers             the numbers along the axes
        text_size           in pixels
        legend              the list of what is shown
        equal               is 1 as long on each axis? Without it the plot chooses
        box, perspective    only in 3D: the edges around it, and whether far away is smaller
        code_box            may the page run Python? See show()
        click_points        does a click on a curve or a surface leave a point there, with its values? A
                            click on that point takes it away. It's off unless you switch it on
        x_ticks, y_ticks, z_ticks   "pi" for numbers like pi/2 along that axis, or None
        true_numbers        on an axis with a scale(), show the numbers themselves: 100 and not 2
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
            elif name.endswith("_ticks"):
                if value not in (None, "pi"):
                    raise ValueError(f'{name} must be "pi" or None')
            elif name != "theme" and not (name in ("equal", "polar_grid") and value is None):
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
        if self._base is not None and (x, y, z) != (None, None, None):
            raise ValueError("a view this small needs ordinary axes")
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
        from, in degrees: angle=(around, up). angle="z" looks along the z axis, and so on. The
        page's reset button goes back to this.

        A 2D view can be too small for floats. Then give x and y as text or Num, so that no digits are
        lost: x=("0.73908513321516064165", "0.73908513321516064166")."""
        deep = self._deep_view(x, y) if self.dimensions == 2 and x is not None and y is not None else None
        self._base = None
        if deep is not None:
            self._base, self._ranges = deep
            self._changed()
            return self
        for d, given in enumerate((x, y, z)):
            if given is None:
                continue
            if d == self.dimensions:
                raise ValueError("a 2D plot has no z")
            self._ranges[d] = _ends(_pair(given, "xyz"[d]))
        if angle is not None:
            around, up = _ALONG[angle] if angle in list(_ALONG) else (_real(a, "angle") for a in angle)
            if not -90 <= up <= 90:
                raise ValueError("the second angle must be from -90 to 90")
            self._angle = around, up
        self._changed()
        return self

    def cut(self, x=None, y=None, z=None):
        """Cut a part of a 3D plot away, to look inside.

            p.cut(z=1)                   # only what is below z = 1
            p.cut(x=(-1, 1), z=a)        # between two planes, and below a slider a
            p.cut()                      # everything again

        What it cuts through is hollow, also the shapes of region(). To see the inside of one of those,
        put the plane into its condition, like (x**2 + y**2 + z**2 < 4) & (z < 1).

        Like the ranges in view(), these are the numbers along the axes. The page has sliders for
        this too, in its settings."""
        if self.dimensions != 3:
            raise ValueError("cut needs a 3D plot")
        for d, given in enumerate((x, y, z)):
            pair = isinstance(given, (tuple, list))
            self._cuts[d] = None if given is None else _pair(given, "xyz"[d]) if pair else (None, given)
            if given is not None:
                _real(self._cuts[d][1], "xyz"[d])
        self._changed()
        return self

    def _cuts_now(self):
        """The places where each axis is cut, with None where it isn't."""
        return [None if c is None else [None if v is None else _real(v) for v in c] for c in self._cuts]

    @staticmethod
    def _deep_view(x, y):
        """(base, ranges) for a view that floats can't tell apart, where the ranges count from the
        base, and the base is text. None for an ordinary view."""
        base, ranges, small = [], [], False
        for given in (x, y):
            try:
                a, b = (v if isinstance(v, Num) else Num(v) for v in given)
            except (TypeError, ValueError):
                return None                      # view() explains what is wrong
            if not (a.is_real() and b.is_real() and a < b):
                return None
            size, middle = float(b - a), (a + b) / 2
            far = size < 1e-9 * abs(float(middle))
            small = small or far
            # A round number close to the middle, so that the numbers on the axes are short.
            middle = round(middle, 1 - floor(log10(size))) if far else Num(0)
            base.append(str(middle))
            ranges.append((float(a - middle), float(b - middle)))
        return (base, ranges) if small else None

    # ---- for the page ----

    def _axes_now(self):
        return _Axes(self._scales)

    def _start(self, usual=None):
        """(ranges, equal): the view that the page starts with. In 2D the range of y may be
        None, for as much as fits in the window. usual has ranges for where nothing says more."""
        axes, ranges = self._axes_now(), list(self._ranges)
        near = 8 if self.dimensions == 2 else 4       # a point that can be dragged is seen anyway
        shown = [l for l in self.layers if l._style["visible"] and not l.follows]
        dragged = [l for l in shown if isinstance(l, _MovablePoint) and all(abs(v) <= near for v in l.value)]
        shown = [l for l in shown if l not in dragged]
        # A polynomial or a line that gets far away doesn't choose the view.
        shown = [l for l in shown if not isinstance(l, (_TaylorLayer, _Touching))] or shown
        graphs, others = [l for l in shown if l.graph], [l for l in shown if not l.graph]
        filled = [l for l in shown if isinstance(l, (_HeatLayer, _ContourLayer, _DomainLayer, _FractalLayer, _CopiesLayer))]
        equal = self._settings["equal"]
        if equal is None:
            equal = not any(l.kind == "points" for l in shown) and (self.dimensions == 2 or not graphs)
            equal = equal and (self._ranges.count(None) > 0 or any(l.kind in ("fractal", "copies") for l in shown))
            equal = equal and not any(l.kind == "solution" and not l.graph for l in shown)
            equal = equal and not any(l.kind in ("field", "slopes") and l.ranges.count(None) == 0
                                      for l in shown)
            equal = equal and not any(r is not None for l in filled if not l.complex and not l.even
                                      for r in l.ranges)
            equal = equal and not any(l.uneven for l in shown)
            equal = equal or any(l.true_shape for l in shown) and not any(l.uneven for l in shown)
            equal = equal and not any(self.dimensions == 3 and l.complex
                                      and l._style.get("surface") != "sphere" for l in shown)
        if None not in ranges:
            return ranges, equal
        found = [l.some_points(ranges, axes) for l in others]
        inputs = self.dimensions - 1
        wanted = [[axes.sight(d, *r) for d, r in enumerate(l.wanted())] for l in graphs if l.wanted()]
        if found or wanted:
            found += [l.some_points(ranges, axes) for l in dragged]
        for d in range(inputs):
            if ranges[d] is None:
                values = [v for points in found + wanted for v in points[d]]
                size = 10.0 if self.dimensions == 2 else 5.0
                if values:                    # a heat map alone fills the whole plot
                    exact = len(filled) == len(shown) or not found and len(wanted) == len(graphs)
                    ranges[d] = (min(values), max(values)) if exact else _spread(values, False)
                else:
                    ranges[d] = usual[d] if usual else axes.usual(d, -size, size)
        if ranges[inputs] is None and (any(points[inputs] for points in found) or usual
                                       or self.dimensions == 3 or any(l.uneven for l in graphs)):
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
            if any(l.uneven for l in shown) and self.dimensions == 2:     # room for the text
                low, high = low - (high - low) * 0.05, high + (high - low) * 0.05
            ranges[inputs] = low, high
        return ranges, equal

    def _fitted(self, ranges):
        """(ranges, equal), so that everything can be seen. Functions keep the x (and y) that are given."""
        saved, self._ranges = (self._ranges, self._base), [None] * self.dimensions
        self._base = None
        try:
            others = [l for l in self.layers if l._style["visible"] and not l.graph and not l.follows]
            graphs = [l for l in self.layers if l._style["visible"] and l.graph]
            if graphs and not others:
                self._ranges[:-1] = ranges[:-1]
            fitted, equal = self._start(ranges)
            if fitted[-1] is None:
                axes = self._axes_now()
                values = [v for l in graphs for v in l.some_points(fitted, axes)[-1]]
                fitted[-1] = _spread(values, True)
            return fitted, equal
        finally:
            self._ranges, self._base = saved

    # ---- things that happen ----

    def on(self, event, f=None):
        """Run a function when something happens in the page.

            p.on("click", lambda x, y: p.points([x], [y]))      # in 3D it gets x, y and z
            p.on("slider", lambda name, value: print(name, value))

            @p.on("frame")                                      # again and again, while it's shown
            def move(seconds):
                a.value = sin(seconds)

        "click" gets the place, in the numbers of the plot. In 3D it only counts on something that is
        drawn. "slider" gets the slider's name and its new value,
        or the name of a point from point() and its place. "frame" gets how long it has been running in
        seconds, and the page has a button to pause it. What f does to the plot shows up right away.
        Changing sliders is quicker than adding things. Each event has one function, and None takes
        it away.

        Without f this is a decorator."""
        if event not in ("click", "slider", "frame"):
            raise ValueError('event must be "click", "slider" or "frame"')
        if f is None:
            def use(f):
                return self.on(event, f)
            self._events.pop(event, None)
            self._changed()
            return use
        self._function_check(f)
        self._events[event] = f
        self._changed()
        return f

    # ---- saving ----

    def save(self, path, steps=20):
        """Save the plot, as Python or as a web page.

            p.save("waves.py")
            p.save("waves.html")

        A .py file is a program that makes this plot again, with its settings, styles, sliders and
        view. Run it to see the plot, or get it back with p = Plot.open("waves.py"). It has functions
        as formulas. Those that can't be one, because they have an if statement, must be made with
        def and use only their inputs and ashmath. What on() runs isn't saved.

        A .html file is the plot by itself, to send to someone. It opens in any browser, without
        Python. It can be moved, turned and zoomed, but gets no finer when you zoom in, and beyond
        the part that's in the file there is nothing. For each slider it has the plot at as many places as
        steps says, while the other sliders stay as they are now. steps=0 leaves the sliders out."""
        path = str(path)
        if path.endswith(".py"):
            text = self._written()
        elif path.endswith((".html", ".htm")):
            text = self._page(steps)
        else:
            raise ValueError("the name must end in .py or .html. The page has buttons for pictures and videos")
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)

    def _written(self):
        if any(plot._simulation for plot in self._group.plots) or any(getattr(layer, "simulated", False) for layer in self.layers):
            raise ValueError("a simulation can't be saved as Python. Save a web page of what its record() gives")
        return _program(self._group, _SETTINGS) + '\nif __name__ == "__main__":\n    p.show()\n'

    @staticmethod
    def open(path):
        """The plot that save() wrote to a .py file. This runs the file, so only open your own."""
        made = runpy.run_path(str(path)).get("p")
        if not isinstance(made, Plot):
            raise ValueError("this file doesn't make a plot called p")
        return made

    def _page(self, steps, asked=None):
        """The plot as one HTML file. asked has the view and more from an open page."""
        from .server import _Asked
        if not isinstance(steps, int) or not 0 <= steps <= 200:
            raise ValueError("steps must be a whole number from 0 to 200")
        answers = _Asked(self)
        about = json.loads(answers.about({})[1])
        view = {"size": [1000, 700], "layers": list(range(len(self.layers))), "styles": {},
                "sliders": {s.name: s.value for s in self.sliders.values()}, "ranges": about["ranges"]}
        if asked is not None:
            about.update({k: asked[k] for k in ("settings", "equal", "angle", "pins", "cuts") if k in asked})
            for layer, style in zip(about["layers"], asked["styles"]):
                layer["style"] = style
            view.update({k: asked[k] for k in ("size", "ranges", "sliders") if k in asked})
            view["styles"] = {str(k): style for k, style in enumerate(asked["styles"])}
            for slider in about["sliders"]:
                slider["value"] = view["sliders"].get(slider["name"], slider["value"])
        if about["base"]:
            raise ValueError("this view is too small for a web page without Python")
        if view["ranges"][-1] is None:               # as the page chooses it
            a, b = view["ranges"][0]
            view["ranges"][1] = [-(b - a) * 0.35, (b - a) * 0.35]
        about["ranges"], about["events"] = view["ranges"], []
        saved = {s.name: s.value for s in self.sliders.values()}
        try:
            return _standalone(about, lambda view: answers.points(view)[1], view, steps)
        finally:
            for name, value in saved.items():
                self.sliders[name]._value = value

    # ---- showing it ----

    def show(self, wait=True, browser=True):
        """Open the plot in your browser.

        Your program waits until you close the page, or press Ctrl-C. With wait=False it goes
        on, and changes you make to the plot show up in the page. The page stops working when
        Python does. If a function can't run in C++, don't use ashmath for anything else
        meanwhile, because both would share Num.precision.

        The page has a box for Python code. It knows what your program made, all of ashmath, the
        sliders by their names, and this plot as p. Only your own computer can open the page, and only with
        the secret key in its address, because such code can do anything. p.settings(code_box=False)
        takes the box out.

        browser=False only prints the address, for you to open."""
        from .server import _Server
        if self._running:
            raise RuntimeError("the plot is already shown, and code in its page can't show it again")
        plots = self._group.plots
        caller = sys._getframe(1)
        while caller.f_back and caller.f_globals.get("__name__", "").startswith("ashmath."):
            caller = caller.f_back             # a simulation shows its plot too
        for plot in plots:
            plot._program = caller.f_globals
            if plot._server is None:
                plot._server = _Server(plot)
        plots[0]._server.open(browser)
        if wait:
            plots[0]._server.wait([plot._server for plot in plots])
            self.close()

    def _repr_html_(self):
        """The plot in a notebook, as a page by itself that needs no Python."""
        if not self.layers or self._running:
            return None
        try:
            page = self._page(10)
        except ValueError:
            return None
        from html import escape
        return f'<iframe srcdoc="{escape(page)}" style="width:100%;height:480px;border:0" sandbox="allow-scripts allow-downloads"></iframe>'

    def close(self):
        """Stop a plot that was shown with wait=False, and those beside it."""
        for plot in self._group.plots:
            if plot._server is not None:
                plot._server.stop()
                plot._server = None


def _along(path):
    """A Path of a contour integral as one function of t, which goes up by 1 on each piece."""
    pieces = path.pieces
    if len(pieces) == 1:
        z, a, b = pieces[0]
        return lambda t: z(a + (b - a) * t)

    def whole(t):
        k = max(0, min(len(pieces) - 1, int(functions.floor(t))))
        z, a, b = pieces[k]
        return z(a + (b - a) * (t - k))
    return whole
