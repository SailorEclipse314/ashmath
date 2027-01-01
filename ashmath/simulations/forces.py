"""Rates and forces that you choose: how numbers change with them, and bodies under any force."""

from array import array

from ..core import float_functions as floats
from ..core.num import Num
from ..core.vector import Vector
from ..plotting.drawing import _Function, _names_of, _parts, Drawer
from ..plotting.plot import Plot
from .engine import _each, _number, _places, Simulation
from .showing import _BodiesLayer, _LinesLayer, _trails

__all__ = ["ForceSimulation"]

_ACCURACY = 1e-9


class _Rates:
    """y' = f(t, *y), or with more numbers than f gives, an equation for the highest derivatives. It runs in C++
    if f can be written as a formula, and otherwise in Python."""

    def __init__(self, f, outputs, sliders, inputs=None):
        if not callable(f):
            raise TypeError("this needs a function, like lambda t, x: -x")
        self.size, self.outputs = inputs or outputs, outputs
        self.names = _names_of(f)
        given = [n for n in self.names if n not in sliders]
        if len(given) != self.size + 1:
            raise ValueError(f"the function needs {self.size + 1} inputs, the time first"
                             + (", and then " + ", ".join(sliders) if sliders else "") + f", not {len(self.names)}")
        self.names = given

        def whole(*x):
            return f(*x, **sliders)
        whole._names = given
        self.f, self.function = whole, None
        if Drawer is not None:
            self.function = _Function(whole, self.size + 1, outputs, sliders)

    def _slopes(self, t, y):
        """In Python: how fast all numbers change."""
        found = _parts(self.f(*[Num(v) for v in [t] + y]))
        if len(found) != self.outputs:
            raise ValueError(f"the function must give {self.outputs} numbers, not {len(found)}")
        return y[self.outputs:] + [float(Num(v)) for v in found]

    def after(self, t, y, duration):
        """The numbers y at the time t, some time later."""
        if not duration > 0:
            return list(y)
        old, Num.precision = Num.precision, 20
        try:
            if self.function is None:
                return self._python(t, list(y), duration)
            steps, _, reached, tired = self.function.drawer.solve(
                True, list(y), t, t, t + duration, _ACCURACY, 200000, self.function.slider_values())
            if tired or reached < t + duration * (1 - 1e-9):
                self._slopes(t, list(y))          # that may say why
                raise ArithmeticError(f"the simulation can't go on after t = {reached:.6g}. Something gets infinite "
                                      "there, or changes too fast")
            out = array("d")
            out.frombytes(self.function.drawer.states(steps, len(y), t, reached, list(range(len(y))),
                                                      array("d", [reached]).tobytes()))
            return list(out)
        finally:
            Num.precision = old

    def _python(self, t, y, duration):
        """Runge and Kutta's method, where one step is compared with two half ones."""
        def step(t, y, h):
            k1 = self._slopes(t, y)
            k2 = self._slopes(t + h / 2, [a + h / 2 * b for a, b in zip(y, k1)])
            k3 = self._slopes(t + h / 2, [a + h / 2 * b for a, b in zip(y, k2)])
            k4 = self._slopes(t + h, [a + h * b for a, b in zip(y, k3)])
            return [a + h / 6 * (p + 2 * (q + r) + s) for a, p, q, r, s in zip(y, k1, k2, k3, k4)]
        end, h = t + duration, duration
        while end - t > 1e-12 * duration:
            h = min(h, end - t)
            whole = step(t, y, h)
            halves = step(t + h / 2, step(t, y, h / 2), h / 2)
            wrong = max(abs(a - b) / (_ACCURACY * max(1e-3, abs(a), abs(c))) for a, b, c in zip(whole, halves, y)) / 15
            if wrong <= 1:
                t, y = t + h, [b + (b - a) / 15 for a, b in zip(whole, halves)]
            if not wrong < floats.inf or h < 1e-12 * duration:
                raise ArithmeticError(f"the simulation can't go on after t = {t:.6g}")
            h *= min(4, max(0.1, 0.9 * (wrong + 1e-12) ** -0.2))
        return y


class ForceSimulation(Simulation):
    """Bodies under a force of your choice, by Newton's second law.

    Parameters
    ----------
    force : function
        The force in N on a body: force(t, x, y, vx, vy) gives [Fx, Fy]. In space it is
        force(t, x, y, z, vx, vy, vz). It must take all of these.
    positions, velocities : list
        A place and a velocity for each body, in m and m/s.
    masses : number or list, optional
        In kg, one for all or one for each.
    floor : number, optional
        The lowest height. Bodies that get there bounce.
    bounce : number, optional
        The part of the speed that is left after that, from 0 to 1.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.
    trail : bool, optional
        Show where they have been?
    **sliders : optional
        More inputs of force, which get sliders: k=2, or k=(2, 0, 10) for a slider from 0 to 10.

    Raises
    ------
    ValueError
        If the lists don't fit together, or force takes or gives the wrong count of numbers.

    See Also
    --------
    Simulation : Any rules. It explains what all simulations can do.
    GravitySimulation, SpringSimulation, CollisionSimulation : When the bodies act on each other.

    Notes
    -----
    The force has the time first, and all inputs are plain numbers in SI units. ``positions``, ``velocities``, ``masses`` and
    ``time`` have the state as it is now. ``chart`` knows "speed", "height" and "kinetic energy".

    ForceSimulation.projectile throws something, with air that slows it down.

    Examples
    --------
    A charge in a magnetic field goes around in a circle:

    >>> s = ForceSimulation(lambda t, x, y, vx, vy, B: [B*vy, -B*vx], [(0, 0)], [(1, 0)], B=(2, 0, 5))
    >>> s.run(pi()/2)
    <ForceSimulation: 1 body at t = 1.571>
    >>> [round(v, 6) + 0 for v in s.positions[0]]
    [0.0, -1.0]
    """

    _measures = {"speed": "_speed_now", "height": "_height", "kinetic energy": "kinetic_energy"}
    _kept = ("_places", "_speeds_now")

    def __init__(self, force, positions, velocities, masses=1, floor=None, bounce=0.7, pace=1, trail=True, **sliders):
        for name, given in sliders.items():
            self._slider(name, *(given if isinstance(given, (tuple, list)) else (given,)))
        positions = list(positions)
        self._places, dims = _places(positions, "m", "positions")
        self._speeds_now, _ = _places(velocities, "m/s", "velocities", len(positions), dims)
        self._dimensions, n = dims, len(positions)
        self.masses = list(_each(masses, n, "kg", "masses", above=0))
        self.floor = None if floor is None else _number(floor, "m", "the floor")
        self.bounce = _number(bounce, "", "bounce", low=0)
        self._force, self.trail, made = force, bool(trail), {}
        for m in self.masses:
            if m not in made:
                made[m] = self._law(force, m)
        self._laws = [made[m] for m in self.masses]
        old, Num.precision = Num.precision, 20
        try:
            for law, y in zip(self._laws, self._bodies_now()):
                law._slopes(0.0, y)               # to see mistakes now
        finally:
            Num.precision = old
        self._begin(pace)

    def _law(self, force, mass):
        def acceleration(*x, **more):
            return [Num(F) / mass if isinstance(F, (int, float)) else F / mass for F in _parts(force(*x, **more))]
        acceleration._names = _names_of(force)
        return _Rates(acceleration, self._dimensions, self._all_sliders(), 2 * self._dimensions)

    def _bodies_now(self):
        d = self._dimensions
        return [list(self._places[k:k + d]) + list(self._speeds_now[k:k + d]) for k in range(0, len(self._places), d)]

    @property
    def positions(self):
        """The places now, as a list of tuples of floats in m."""
        d = self._dimensions
        return [tuple(self._places[k:k + d]) for k in range(0, len(self._places), d)]

    @property
    def velocities(self):
        """The velocities now, in m/s."""
        d = self._dimensions
        return [tuple(self._speeds_now[k:k + d]) for k in range(0, len(self._speeds_now), d)]

    def _advance(self, duration, budget=0):
        d, places, speeds = self._dimensions, array("d"), array("d")
        for k, (law, y) in enumerate(zip(self._laws, self._bodies_now())):
            if self._held is not None and self._held[0] == k:
                y = self._held[1] + [(b - a) / duration for a, b in zip(y, self._held[1])]
            else:
                y = self._moved(law, y, duration)
            places.extend(y[:d])
            speeds.extend(y[d:])
        self._places, self._speeds_now = places, speeds
        return duration

    def _moved(self, law, y, duration):
        """One body some time later. It may bounce."""
        d, t = self._dimensions, self.time
        for _ in range(50):
            if self.floor is not None and y[d - 1] <= self.floor and y[-1] <= 0:
                y[d - 1] = self.floor
                back = -self.bounce * y[-1]
                if back < 1e-3 or self.bounce == 0:       # it lies still
                    return y[:d] + [0.0] * d
                y[-1] = back
            after = law.after(t, y, duration)
            if self.floor is None or after[d - 1] >= self.floor:
                return after
            low, high = 0.0, duration                     # when does it get there?
            for _ in range(60):
                middle = (low + high) / 2
                if law.after(t, y, middle)[d - 1] >= self.floor:
                    low = middle
                else:
                    high = middle
            y = law.after(t, y, high)
            t, duration = t + high, duration - high
            if not duration > 0:
                return y
        return y[:d - 1] + [self.floor] + [0.0] * d       # it bounced again and again

    def _throw(self, which, speed):
        d = self._dimensions
        self._speeds_now[which * d:which * d + d] = array("d", speed)

    def _bodies(self):
        return self._places

    def _text(self):
        n = len(self.masses)
        return f"{n} bod{'y' if n == 1 else 'ies'}"

    def _speed_now(self):
        return floats.hypot(*self.velocities[0])

    def _height(self):
        return self.positions[0][-1]

    def kinetic_energy(self):
        """The energy of the motion, in J."""
        return sum(m * sum(v * v for v in speed) for m, speed in zip(self.masses, self.velocities)) / 2

    def _layers(self, plot):
        d, n = self._dimensions, len(self.masses)
        if self.trail and n <= 200:
            plot._add(_LinesLayer(lambda: {"places": _trails(self._shots, n, d)}, d, plot._changed,
                                  {"width": 1.5, "opacity": 0.6}, "where they were" if n > 1 else "where it was"))
        if self.floor is not None:
            ends = [(-1e9, self.floor), (1e9, self.floor)]
            if d == 2:
                plot._add(_LinesLayer(lambda: {"places": array("d", [v for p in ends for v in p])}, d, plot._changed,
                                      {"color": "gray", "width": 2}, "the floor"))
        plot._add(_BodiesLayer(lambda: {"places": self._places}, d, plot._changed, {"size": 12},
                               lambda: f"{self._text()} at {self._time_text()}", self._hold))

    def _new_plot(self):
        """With room for the next few seconds."""
        found, saved, d = [], (self._copy(), self.time, self._shots.copy(), self._charts), self._dimensions
        self._charts = []
        try:
            for _ in range(80):
                found += [self._places[k:k + d] for k in range(0, len(self._places), d)]
                self._go(self._pace / 10)
        except ArithmeticError:
            pass
        now, self.time, self._shots, self._charts = saved
        for name, value in now.items():
            object.__setattr__(self, name, value)
        ends = [(min(p[k] for p in found), max(p[k] for p in found)) for k in range(d)]
        widest = max(b - a for a, b in ends) or 2.0
        ends = [(a, b) if b - a > widest / 10 else ((a + b - widest / 2) / 2, (a + b + widest / 2) / 2) for a, b in ends]
        return Plot(d, *[(a - (b - a) * 0.08, b + (b - a) * 0.08) for a, b in ends], equal=True)

    @classmethod
    def projectile(cls, speed, angle, drag=0, wind=0, mass=1, height=0, gravity="9.80665 m/s^2", bounce=0.5):
        """Something that is thrown, maybe several at several angles.

        Parameters
        ----------
        speed : number, str or Quantity
            How fast it starts, in m/s.
        angle : number or list
            How far up it is thrown, in degrees. A list throws one for each.
        drag : number, optional
            The force of the air for each (m/s)**2, in kg/m: half of its density times the drag coefficient times the
            area. It has a slider.
        wind : number, optional
            How fast the air moves to the right, in m/s. It has a slider.
        mass, height, gravity : number, str or Quantity, optional
            In kg, m and m/s^2.
        bounce : number, optional
            The part of the speed that is left when it hits the ground.

        Returns
        -------
        ForceSimulation
            Not started yet.

        Examples
        --------
        >>> ball = ForceSimulation.projectile("20 m/s", 45, gravity=10)
        >>> ball.run(2)
        <ForceSimulation: 1 body at t = 2>
        >>> [round(v, 4) for v in ball.positions[0]]
        [28.2843, 8.2843]
        """
        angles = list(angle) if isinstance(angle, (list, tuple, Vector)) else [angle]
        turns = [floats.radians(_number(a, "deg", "the angle")) for a in angles]
        speed, m = _number(speed, "m/s", "the speed", low=0), _number(mass, "kg", "the mass", above=0)
        up = _number(height, "m", "the height")
        b, g = _number(drag, "kg/m", "drag", low=0), _number(gravity, "m/s^2", "gravity")
        w = _number(wind, "m/s", "the wind")

        def force(t, x, y, vx, vy, drag, wind, gravity):
            size = drag * ((vx - wind)**2 + vy**2 + Num("1e-30"))**Num("0.5")
            return [-size * (vx - wind), -m * gravity - size * vy]
        n = len(turns)
        return cls(force, [(0, up)] * n, [(speed * floats.cos(a), speed * floats.sin(a)) for a in turns], m, floor=min(up, 0),
                   bounce=bounce, pace=max(0.2, speed / max(abs(g), 1e-9) / 3) if g and speed else 1,
                   drag=(b, 0, max(4 * b, 0.02 * m)), wind=(w, min(-20, 2 * w), max(20, 2 * w)), gravity=(g, min(0, 2 * g), max(20, 2 * g)))
