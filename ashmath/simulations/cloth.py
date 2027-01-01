"""Cloth that hangs, falls, waves in the wind and tears."""

from array import array

from ..core import float_functions as floats
from ..plotting.plot import Plot
from . import kernels
from .breaking import _true
from .engine import _number, _place, Simulation
from .showing import _BodiesLayer, _MeshLayer, _SolidLayer

__all__ = ["ClothSimulation"]

_HELD = {
    "top": lambda u, v, w, h: v == h, "corners": lambda u, v, w, h: v == h and u in (0, w),
    "all corners": lambda u, v, w, h: v in (0, h) and u in (0, w),
    "side": lambda u, v, w, h: u == 0, "edges": lambda u, v, w, h: v in (0, h) or u in (0, w), "nothing": lambda u, v, w, h: False,
}


class ClothSimulation(Simulation):
    """A piece of cloth in space. Pull at it with the mouse, or let the wind blow.

    Parameters
    ----------
    size : list, optional
        How wide and how high it is, in m.
    points : int, optional
        How many points the longer side gets. More of them give finer folds, and are slower.
    fixed : str or function, optional
        Where it's held: "top", "corners" for those at the top, "all corners", "side" for the left one, "edges", "nothing", or a function
        that is True there, like lambda u, v: u < 0.1. There u goes from 0 to the width, and v from 0 to the height.
    lying : bool, optional
        Start flat like on a table, and not hanging.
    folds : int, optional
        Start with this many folds beside each other, like a curtain. Then it is about 0.7 times as wide.
    height : number, optional
        How high its lowest part is at the start, in m.
    mass : number or str, optional
        Of each square meter, in kg. A shirt has about 0.15 and jeans 0.4.
    bending : number, optional
        How hard it is to fold, in N/m. Silk has little and paper much.
    tears : number, optional
        How far the threads stretch until they tear: 0.1 is ten percent. Without this it can't tear.
    wind : list, optional
        How fast the air moves, in m/s: (5, 0, 0). A slider changes how strong it is.
    balls : list, optional
        What it can fall on, each with a center and a radius: [((0, 0, 0.5), 0.3)]. With a third entry, such as (0, 1, 0), a ball flies with
        this velocity, and nothing stops it. They can be dragged too.
    floor : number, optional
        The height of a floor.
    friction : number, optional
        With the balls and the floor.
    air : number, optional
        The density of the air, in kg/m^3. With 0 there is no wind.
    drag : number, optional
        The part of the speed that is lost in a second by rubbing inside of it.
    gravity : number, str or Quantity, optional
        In m/s^2. It has a slider.
    pace : number or str, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If fixed is another word, or something isn't above 0 that has to be.

    See Also
    --------
    SpringSimulation : Bodies joined by springs of your own, such as a rope.
    SolidSimulation : Solids that bend and break.
    FlowSimulation : The wind itself.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    The cloth is a net of points. Threads along both sides hardly stretch, those across give way a little, and weak ones to the points
    after the next resist folding. Each step moves all points on, and then puts them back to where the threads have the right length. This
    is the method that many games and films use (extended position based dynamics). It looks right and never blows up, but the numbers are
    less exact than those of the other simulations: hanging shapes are right to about 1%, and small ripples lose energy too soon.

    The air pushes at each triangle, with its density times the square of how fast it comes, times the area, over 2. The cloth doesn't
    change the wind, and doesn't bump into itself.

    ``chart`` knows "energy", "kinetic energy", "stretch", which is how much the longest thread is stretched, "lowest" and "torn".

    ClothSimulation.flag, tablecloth, curtain and tearing make some to start with.

    Examples
    --------
    >>> s = ClothSimulation((1, 1), points=10, fixed="corners")
    >>> s.run(3)
    <ClothSimulation: 100 points, 0 torn threads at t = 3>
    >>> [round(v, 6) for v in s.positions[-1]]       # a corner that is held
    [0.5, 0.0, 1.0]
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "stretch": "stretch", "lowest": "_lowest", "torn": "torn"}
    _kept = ("_state", "_links", "_balls")

    def __init__(self, size=(1, 1), points=30, fixed="top", lying=False, folds=0, height=0, mass=0.2, bending=0.05, tears=None, wind=(0, 0, 0),
                 balls=(), floor=None, friction=0.3, air=1.2, drag=0.2, gravity="9.80665 m/s^2", pace=1):
        w, h = self._size = _place(size, "m", "the size", 2)
        if not (w > 0 and h > 0):
            raise ValueError("the width and the height must be above 0")
        if not isinstance(points, int) or not 3 <= points <= 200:
            raise ValueError("points must be a whole number from 3 to 200")
        if not callable(fixed) and fixed not in _HELD:
            raise ValueError(f"fixed must be a function or one of {', '.join(_HELD)}, not {fixed!r}")
        step = max(w, h) / (points - 1)
        nx, ny = self._columns, self._rows = [max(2, round(a / step) + 1) for a in (w, h)]
        low = _number(height, "m", "the height")
        self._state, self._fixed = array("d"), array("d")
        if not isinstance(folds, int) or not 0 <= folds <= nx / 6:
            raise ValueError(f"folds must be a whole number from 0 to {nx // 6} with so many points")
        along = [(0.0, 0.0)]                    # one row from above: equally long steps that turn left and right
        for i in range(nx - 1):
            turn = 1.1 * floats.cos(2 * floats.pi * folds * (i + 0.5) / (nx - 1)) if folds else 0.0
            along.append((along[-1][0] + w / (nx - 1) * floats.cos(turn), along[-1][1] + w / (nx - 1) * floats.sin(turn)))
        middle = along[-1][0] / 2
        for j in range(ny):
            for i in range(nx):
                u, v = w * i / (nx - 1), h * j / (ny - 1)
                x, y = along[i][0] - middle, along[i][1]
                self._state.extend((x, v - h / 2, low + y) if lying else (x, y, low + v))
                self._fixed.append(float(_true(fixed, (u, v)) if callable(fixed) else _HELD[fixed](u, v, w, h)))
        n = nx * ny
        self._state.extend([0.0] * (3 * n))
        whole = _number(mass, "kg/m^2", "the mass", above=0) * w * h / ((nx - 1) * (ny - 1))
        self._masses = array("d", [whole / (1 + (i in (0, nx - 1))) / (1 + (j in (0, ny - 1))) for j in range(ny) for i in range(nx)])
        soft, self._tears = 1 / _number(bending, "N/m", "bending", above=0), 0.0 if tears is None else _number(tears, "", "tears", above=0)
        a, b, self._links = w / (nx - 1), h / (ny - 1), array("d")
        for right, up, softness in ((1, 0, 0), (0, 1, 0), (1, 1, 0.002), (-1, 1, 0.002), (2, 0, soft), (0, 2, soft)):
            for j in range(ny - up):
                for i in range(max(0, -right), nx - max(0, right)):
                    k = j * nx + i
                    self._links.extend((k, k + up * nx + right, floats.hypot(right * a, up * b), softness, float(tears is not None)))
        self._threads = nx * (ny - 1) + ny * (nx - 1)                  # those along the sides are the first ones
        self._step = max(a, b)
        self._balls, self._flying = array("d"), []
        for ball in balls:
            center, radius, *more = ball
            if len(more) > 1:
                raise ValueError("a ball has a center, a radius and perhaps a velocity")
            self._flying.append(_place(more[0] if more else (0, 0, 0), "m/s", "the velocity of a ball", 3))
            self._balls.extend(_place(center, "m", "the center of a ball", 3) + [_number(radius, "m", "the radius of a ball", above=0)])
        self._floor = None if floor is None else _number(floor, "m", "the floor")
        self._friction, self._air = _number(friction, "", "friction", low=0), _number(air, "kg/m^3", "the air", low=0)
        self._loss, g = _number(drag, "1/s", "drag", low=0), _number(gravity, "m/s^2", "gravity")
        wind = _place(wind, "m/s", "the wind", 3)
        strong = round(floats.hypot(*wind), 12)
        self._way = [v / strong for v in wind] if strong else [0.0, 1.0, 0.0]
        self._slider("wind", strong, 0, max(15, 2 * strong))
        self._slider("gravity", g, min(0, 2 * g), max(20, 2 * g))
        self._begin(pace)

    # ---- the motion ----

    def _advance(self, duration, budget=0):
        n, fixed = len(self._masses), self._fixed
        for k in range(n):                       # what is fixed stands still, unless it is dragged
            if fixed[k]:
                self._state[3 * (n + k):3 * (n + k) + 3] = array("d", [0.0] * 3)
        speeds = [list(v) for v in self._flying]
        if self._held is not None:
            which, place = self._held
            now = self._balls[4 * (which - n):4 * (which - n) + 3] if which >= n else self._state[3 * which:3 * which + 3]
            way = [a - b for a, b in zip(place, now)]
            slower = min(1.0, (2 if which >= n else 10) * max(self._size) * duration / (floats.hypot(*way) or 1.0))
            if which >= n:
                speeds[which - n] = [slower * a / duration for a in way]
            else:
                fixed = array("d", fixed)
                for k in self._near(which):
                    fixed[k] = 1.0
                    self._state[3 * (n + k):3 * (n + k) + 3] = array("d", [slower * a / duration for a in way])
        done, state, links = kernels.run_cloth(
            self._state.tobytes(), self._masses.tobytes(), fixed.tobytes(), self._links.tobytes(), self._faces().tobytes(),
            tuple(self.wind * a for a in self._way),
            (self._air, self._loss, float(self.gravity), -1e300 if self._floor is None else self._floor, self._tears, self._friction),
            array("d", [v for k, own in enumerate(speeds) for v in [*self._balls[4 * k:4 * k + 4], *own]]).tobytes(), duration, 1 / 2000, budget)
        for k, own in enumerate(speeds):
            for d in range(3):
                self._balls[4 * k + d] += done * own[d]
        self._state = kernels._numbers(state)
        if self._tears:
            self._links, self._whole = kernels._numbers(links), None
        return done

    def _near(self, k):
        """The points beside this one, which the hand takes too."""
        i, j = k % self._columns, k // self._columns
        return [b * self._columns + a for b in range(max(0, j - 1), min(self._rows, j + 2)) for a in range(max(0, i - 1), min(self._columns, i + 2))]

    def _throw(self, which, speed):
        n = len(self._masses)
        for k in self._near(which) if which < n else ():
            if not self._fixed[k]:
                self._state[3 * (n + k):3 * (n + k) + 3] = array("d", speed)

    _whole = None

    def _faces(self):
        """The triangles whose sides aren't torn, as three corners each."""
        if self._whole is None or self._whole[0] is not self._links:
            nx, torn = self._columns, {(int(self._links[k]), int(self._links[k + 1])) for k in range(0, len(self._links), 5) if self._links[k + 2] < 0}
            faces = array("d")
            for j in range(self._rows - 1):
                for i in range(nx - 1):
                    k = j * nx + i
                    for a, b, c, sides in ((k, k + 1, k + nx + 1, ((k, k + 1), (k + 1, k + nx + 1), (k, k + nx + 1))),
                                           (k, k + nx + 1, k + nx, ((k, k + nx + 1), (k + nx, k + nx + 1), (k, k + nx)))):
                        if not torn or not any(side in torn for side in sides):
                            faces.extend((a, b, c))
            self._whole = self._links, faces
        return self._whole[1]

    # ---- how it is now ----

    @property
    def positions(self):
        """The places of all points now, as a list of tuples of floats in m: row by row from below, each from left to right."""
        return [tuple(self._state[k:k + 3]) for k in range(0, len(self._state) // 2, 3)]

    @property
    def velocities(self):
        """The velocities of all points now, in m/s."""
        return [tuple(self._state[k:k + 3]) for k in range(len(self._state) // 2, len(self._state), 3)]

    @property
    def balls(self):
        """Where the balls are now, each as a center and a radius."""
        return [(tuple(self._balls[k:k + 3]), self._balls[k + 3]) for k in range(0, len(self._balls), 4)]

    def kinetic_energy(self):
        """The energy of the motion now, in J."""
        return sum(m * (a * a + b * b + c * c) for m, f, (a, b, c) in zip(self._masses, self._fixed, self.velocities) if not f) / 2

    def energy(self):
        """That and the energy of the height, in J. The threads have almost none, because they hardly stretch."""
        return self.kinetic_energy() + self.gravity * sum(m * z for m, z in zip(self._masses, self._state[2:len(self._state) // 2:3]))

    def stretch(self):
        """How much the longest thread is stretched now: 0.01 is one percent."""
        x, links, most = self.positions, self._links, 0.0
        for k in range(0, 5 * self._threads, 5):
            if links[k + 2] > 0:
                p, q = x[int(links[k])], x[int(links[k + 1])]
                most = max(most, floats.sqrt(sum((a - b) ** 2 for a, b in zip(p, q))) / links[k + 2] - 1)
        return most

    def torn(self):
        """How many of the threads along the sides are torn now."""
        return sum(1 for v in self._links[2:5 * self._threads:5] if v < 0)

    def _lowest(self):
        return min(self._state[2:len(self._state) // 2:3])

    # ---- showing ----

    def _text(self):
        torn = self.torn()
        return f"{len(self._masses)} points, {torn} torn thread{'' if torn == 1 else 's'}"

    _view = None

    def _new_plot(self):
        reach, ends = 0.6 * max(self._size), []
        for d in range(3):
            values = list(self._state[d:len(self._state) // 2:3]) + [b[0][d] for b in self.balls]
            middle = (min(values) + max(values)) / 2
            ends.append((min(min(values) - 0.1 * reach, middle - reach), max(max(values) + 0.1 * reach, middle + reach)))
        if self._floor is not None:
            ends[2] = (self._floor, max(ends[2][1], self._floor + 2 * reach))
        return Plot(3, *(self._view or ends), equal=True, grid=False)

    def _woven(self):
        links, out = self._links, array("I")
        for k in range(0, 5 * self._threads, 5):
            i, j = int(links[k]), int(links[k + 1])
            line = i // self._columns if j == i + 1 else i % self._columns
            if links[k + 2] > 0 and line % max(1, (self._rows if j == i + 1 else self._columns) // 10) == 0:
                out.extend((i, j))
        return out

    def _layers(self, plot):
        n = len(self._masses)
        if self._floor is not None:
            r, z = 1.5 * max(self._size), self._floor
            plot._add(_SolidLayer(lambda: {"faces": [[(-r, -r, z), (r, -r, z), (r, r, z), (-r, r, z)]]}, 3, plot._changed,
                                  {"color": "#bbbbbb", "opacity": 0.6, "mesh": 0}, "the floor"))
        plot._add(_MeshLayer(lambda: {"places": self._state[:3 * n], "faces": self._faces(), "lines": self._woven()}, 3, plot._changed,
                             {"color": "#d55e00"}, lambda: f"{self._text()} at {self._time_text()}"))
        plot._add(_BodiesLayer(lambda: {"places": self._state[:3 * n]}, 3, plot._changed, {"color": "#7a3300", "size": 5, "opacity": 0.05},
                               "where to pull", self._hold))
        if self._balls:
            plot._add(_BodiesLayer(lambda: {"places": array("d", [v for c, _ in self.balls for v in c]), "radii": [0.97 * r for _, r in self.balls]},
                                   3, plot._changed, {"color": "#0072b2"}, "balls", lambda k, place: self._hold(n + k, place)))

    # ---- some to start with ----

    @classmethod
    def flag(cls, wind=6, points=40):
        """A flag on a pole. It waves as soon as the wind is strong enough.

        Parameters
        ----------
        wind : number, optional
            In m/s.
        points : int, optional
            As for ClothSimulation.
        """
        wind = _number(wind, "m/s", "the wind", low=0)
        made = cls((1.5, 1), points, "side", mass=0.1, wind=(wind * floats.cos(0.15), wind * floats.sin(0.15), 0), height=1)
        made._view = [(-1, 1), (-1, 1), (0, 2.2)]
        return made

    @classmethod
    def tablecloth(cls, points=45):
        """A cloth that falls over a ball.

        Parameters
        ----------
        points : int, optional
            As for ClothSimulation.
        """
        made = cls((2, 2), points, "nothing", lying=True, height=1.4, balls=[((0, 0, 0.7), 0.5)], floor=0, friction=0.5)
        made._view = [(-1.2, 1.2), (-1.2, 1.2), (0, 2)]
        return made

    @classmethod
    def curtain(cls, points=60):
        """A curtain with a ball in front of it. Drag the ball through.

        Parameters
        ----------
        points : int, optional
            As for ClothSimulation.
        """
        made = cls((2.6, 1.6), points, "top", folds=min(6, points // 6), height=0.2, balls=[((0, -0.6, 0.7), 0.25)])
        made._view = [(-1.2, 1.2), (-1.2, 1.2), (0, 2)]
        return made

    @classmethod
    def tearing(cls, speed=1.5, points=40):
        """A sheet in a frame, and a ball that flies through it.

        Parameters
        ----------
        speed : number, optional
            Of the ball, in m/s.
        points : int, optional
            As for ClothSimulation.
        """
        made = cls((1.6, 1.6), points, "edges", height=0.2, tears=0.12, balls=[((0.1, -1, 1.1), 0.2, (0, _number(speed, "m/s", "the speed"), 0))])
        made._view = [(-1.2, 1.2), (-1.2, 1.2), (0, 2)]
        return made
