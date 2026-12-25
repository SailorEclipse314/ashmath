"""Beams on supports under loads: forces, moments, and how far they bend."""

from ..calculus.roots import polyroots
from ..core.integers import _binomial
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from .given_exactly import exact, in_unit, positive
from .quantities import Quantity
from .stresses import ElasticMaterial

__all__ = ["Beam"]

_KINDS = {"pin": "pin", "roller": "pin", "hinge": "pin", "support": "pin", "fixed": "fixed", "clamped": "fixed"}
_UNITS = {"shear": "N", "moment": "N m", "slope": "rad", "deflection": "m"}


def _value(terms, x):
    """The sum of c*(x - a)**n over the terms (c, a, n) that have started before x or at x."""
    return sum((c*(x - a)**n if n else c for c, a, n in terms if x >= a), Num(0))


def _integrated(terms):
    return [(c/(n + 1), a, n + 1) for c, a, n in terms]


class Beam:
    """A straight beam on supports, with loads on it.

    Parameters
    ----------
    length : str, Quantity or number
        How long it is. A plain number is in m.
    supports : dict or list
        Where it is held, and how: {0: "pin", "6 m": "roller"}. "fixed" also keeps it from turning, and a
        "pin" and a "roller" are the same here, as nothing pulls along the beam.
    E : str, Quantity, number or ElasticMaterial, optional
        Young's modulus or the material, a plain number in Pa. Only slopes and deflections need it.
    I : str, Quantity or number, optional
        The second moment of area, a plain number in m^4. Only slopes, deflections and stresses need it.

    Raises
    ------
    ValueError
        If a support isn't on the beam, or if the beam could move or tip over.

    See Also
    --------
    physics_equation : Has I for many shapes, like "second moment of a rectangle", and buckling.
    elastic_material : Steel and other materials.
    Stress : The stress at a point in all directions.

    Notes
    -----
    A Beam doesn't change: load, distributed_load and moment_load return a new one. Loads count as
    positive downward, reactions and deflections upward, and a bending moment is positive if it bends the
    beam like a smile. x is the distance from the left end.

    It can have more supports than it needs, and stick out over them. All answers are exact apart from
    rounding, for beams that are the same all along and bend only a little.

    Examples
    --------
    >>> beam = Beam("6 m", {0: "pin", "6 m": "roller"}, E="200 GPa", I="8e-5 m^4")
    >>> beam = beam.load("12 kN", at="2 m").distributed_load("3 kN/m")
    >>> [str(force.to("kN")) for force, moment in beam.reactions.values()]
    ['17 kN', '13 kN']
    >>> beam.moment("2 m").to("kN m")
    Quantity('28 kN m')
    >>> place, size = beam.max_deflection
    >>> f"{size.to('mm'):.4} at {place:.4}"
    '-6.053 mm at 2.871 m'

    Held at both ends, which has more unknowns than balances of forces:

    >>> Beam(4, {0: "fixed", 4: "fixed"}).load("8 kN", at=2).moment(0).to("kN m")
    Quantity('-4 kN m')

    A plot of the bending moment, in N m::

        p = Plot(x=(0, 6))
        p.function(beam.curve("moment"))
        p.show()
    """

    def __init__(self, length, supports, E=None, I=None):
        self._length = positive(length, "m", "the length")
        if isinstance(E, ElasticMaterial):
            E = E.E
        self._E = None if E is None else positive(E, "Pa", "E")
        self._I = None if I is None else positive(I, "m^4", "I")
        self._supports = {}
        for at, kind in dict(supports).items():
            if kind not in _KINDS:
                raise ValueError(f'a support is "pin", "roller" or "fixed", not {kind!r}')
            at = self._place(at)
            if at in self._supports:
                raise ValueError(f"there are two supports at {at} m")
            self._supports[at] = _KINDS[kind]
        self._supports = dict(sorted(self._supports.items()))
        if not self._supports or len(self._supports) == 1 and "fixed" not in self._supports.values():
            raise ValueError("this beam could tip over. It needs two supports or a fixed one")
        self._loads = []          # (kind, sizes and places)
        self._shown = []
        self._solved = None

    def _place(self, x, what="a place"):
        x = in_unit(x, "m", what)
        if not 0 <= x <= self._length:
            raise ValueError(f"{x} m isn't on the beam, which goes from 0 to {self._length} m")
        return x

    def __repr__(self):
        held = ", ".join(f"{kind} at {at} m" for at, kind in self._supports.items())
        return f"<Beam of {self._length} m: {'; '.join([held] + self._shown)}>"

    # ---- loads ----

    def _with(self, load, shown):
        new = object.__new__(Beam)
        new.__dict__.update(self.__dict__, _loads=self._loads + [load], _shown=self._shown + [shown], _solved=None)
        return new

    def load(self, force, at):
        """The beam with a force at one place.

        Parameters
        ----------
        force : str, Quantity or number
            The force downward. A plain number is in N.
        at : str, Quantity or number
            Where it is, from the left end.

        Returns
        -------
        Beam
            A new beam.

        Examples
        --------
        >>> Beam(2, {0: "fixed"}).load(100, at=2).moment(0)
        Quantity('-200 N m')
        """
        force, at = in_unit(force, "N", "the force"), self._place(at)
        return self._with(("force", force, at), f"{force} N at {at} m")

    def distributed_load(self, load, start=0, end=None, end_load=None):
        """The beam with a load that is spread out, such as its own weight or snow.

        Parameters
        ----------
        load : str, Quantity or number
            The force downward for each length. A plain number is in N/m.
        start, end : str, Quantity or number, optional
            From where to where. It is the whole beam if they are left out.
        end_load : str, Quantity or number, optional
            The load at the end, if it isn't the same all along. It grows steadily between the two.

        Returns
        -------
        Beam
            A new beam.

        Raises
        ------
        ValueError
            If the end isn't after the start.

        Examples
        --------
        A load that grows from 0 to 6 kN/m, like water against a wall:

        >>> wall = Beam(3, {0: "fixed"}).distributed_load("6 kN/m", end_load=0)
        >>> wall.moment(0).to("kN m")
        Quantity('-9 kN m')
        """
        first = in_unit(load, "N/m", "the load")
        last = first if end_load is None else in_unit(end_load, "N/m", "the load")
        a, b = self._place(start), self._length if end is None else self._place(end)
        if not a < b:
            raise ValueError("the end of the load must be after its start")
        size = f"{first} N/m" if first == last else f"{first} to {last} N/m"
        return self._with(("spread", first, last, a, b), f"{size} from {a} m to {b} m")

    def moment_load(self, moment, at):
        """The beam with something that turns it at one place.

        Parameters
        ----------
        moment : str, Quantity or number
            The moment, positive if it turns counterclockwise. A plain number is in N m.
        at : str, Quantity or number
            Where it is.

        Returns
        -------
        Beam
            A new beam.

        Examples
        --------
        >>> beam = Beam(2, {0: "pin", 2: "pin"}).moment_load(100, at=2)
        >>> [str(force) for force, moment in beam.reactions.values()]
        ['50 N', '-50 N']
        """
        moment, at = in_unit(moment, "N m", "the moment"), self._place(at)
        return self._with(("moment", moment, at), f"{moment} N m at {at} m")

    # ---- solving ----

    def _load_terms(self):
        """The bending moment of the loads alone, as terms (c, a, n)."""
        terms = []
        for kind, *size in self._loads:
            if kind == "spread":
                first, last, a, b = size
                slope = (last - first)/(b - a)
                terms += [(-first/2, a, 2), (-slope/6, a, 3), (last/2, b, 2), (slope/6, b, 3)]
            else:
                terms.append((-size[0], size[1], 1 if kind == "force" else 0))
        return [t for t in terms if t[0]]

    def _solve(self):
        """The reactions, and the terms of E*I times the slope and the deflection."""
        if self._solved is not None and self._solved[0] >= Num.precision:
            return self._solved[1:]
        loads = self._load_terms()
        L = self._length
        unknown = []                               # the term of the bending moment for each
        for at, kind in self._supports.items():
            unknown.append((Num(1), at, 1))
            if kind == "fixed":
                unknown.append((Num(-1), at, 0))
        n = len(unknown)
        rows, right = [], []

        def balance(per_term, constants):
            """The sum over all terms, those of the loads on the right side."""
            rows.append([per_term(*t) for t in unknown] + constants)
            right.append(-sum((per_term(*t) for t in loads), Num(0)))
        balance(lambda c, a, p: c*p*(L - a)**(p - 1) if p else Num(0), [Num(0), Num(0)])
        balance(lambda c, a, p: c*(L - a)**p if p else c, [Num(0), Num(0)])
        for at, kind in self._supports.items():
            balance(lambda c, a, p: c*(at - a)**(p + 2)/((p + 1)*(p + 2)) if at > a else Num(0),
                    [at, Num(1)])
            if kind == "fixed":
                balance(lambda c, a, p: c*(at - a)**(p + 1)/(p + 1) if at > a else Num(0),
                        [Num(1), Num(0)])
        *found, turn, shift = solve(Matrix(rows), Vector(right))
        moment = loads + [(c*x, a, p) for (c, a, p), x in zip(unknown, found)]
        slope = _integrated(moment) + [(turn, Num(0), 0)]
        deflection = _integrated(slope) + [(shift, Num(0), 0)]
        shear = [(c*p, a, p - 1) for c, a, p in moment if p]
        size = max(map(abs, found), default=0)
        found = [x if abs(x) > size*Num(10)**(5 - Num.precision) else Num(0) for x in found]
        self._solved = Num.precision, found[:n], {"shear": shear, "moment": moment, "slope": slope,
                                                  "deflection": deflection}
        return self._solved[1:]

    def _stiffness(self):
        if self._E is None or self._I is None:
            raise ValueError('how far it bends depends on E and I: Beam(..., E="200 GPa", I="8e-5 m^4")')
        return self._E*self._I

    def _terms(self, what):
        """The terms of one of _UNITS, in SI units."""
        terms = self._solve()[1][what]
        if what in ("slope", "deflection"):
            stiffness = self._stiffness()
            terms = [(c/stiffness, a, n) for c, a, n in terms]
        return terms

    @exact
    def _at(self, what, x):
        x = self._place(x)
        terms = self._terms(what)
        value = _value(terms, x)
        size = sum((abs(c)*(x - a)**n if n else abs(c) for c, a, n in terms if x >= a), Num(0))
        if abs(value) < size*Num(10)**(5 - Num.precision):       # only rounding is left
            value = Num(0)
        return Quantity(value, _UNITS[what])

    @property
    @exact
    def reactions(self):
        """What each support does, as {place in m: (force, moment)}: the force upward and the moment
        counterclockwise, which is 0 for a pin."""
        found = iter(self._solve()[0])
        return {at: (Quantity(next(found), "N"), Quantity(next(found) if kind == "fixed" else 0, "N m"))
                for at, kind in self._supports.items()}

    def shear(self, x):
        """The shear force.

        Parameters
        ----------
        x : str, Quantity or number
            The place, from the left end.

        Returns
        -------
        Quantity
            All forces upward to the left of x, in N. At a load or a support it is the value just to the
            right, which is 0 at the right end.

        Examples
        --------
        >>> Beam(4, {0: "pin", 4: "pin"}).load(100, at=1).shear(2)
        Quantity('-25 N')
        """
        return self._at("shear", x)

    @exact
    def moment(self, x):
        """The bending moment.

        Parameters
        ----------
        x : str, Quantity or number
            The place, from the left end.

        Returns
        -------
        Quantity
            In N m, positive where the beam bends like a smile.

        Examples
        --------
        >>> Beam(4, {0: "pin", 4: "pin"}).load(100, at=2).moment(2)
        Quantity('100 N m')
        """
        x = self._place(x)
        if x == self._length:                      # just before a fixed end lets go
            return Quantity(self._before(x), "N m")
        return self._at("moment", x)

    def _before(self, x):
        """The bending moment just to the left of x."""
        terms = [t for t in self._terms("moment") if t[1] < x]
        value = _value(terms, x)
        size = sum((abs(c)*(x - a)**n for c, a, n in terms), Num(0))
        return value if abs(value) > size*Num(10)**(5 - Num.precision) else Num(0)

    def slope(self, x):
        """The angle of the bent beam. It needs E and I.

        Parameters
        ----------
        x : str, Quantity or number
            The place, from the left end.

        Returns
        -------
        Quantity
            In radians, positive where it goes up to the right.

        Examples
        --------
        >>> Beam(1, {0: "fixed"}, E="200 GPa", I="1e-8 m^4").load(100, at=1).slope(1)
        Quantity('-0.025 rad')
        """
        return self._at("slope", x)

    def deflection(self, x):
        """How far the beam bends. It needs E and I.

        Parameters
        ----------
        x : str, Quantity or number
            The place, from the left end.

        Returns
        -------
        Quantity
            In m, negative if it goes down.

        Examples
        --------
        >>> Beam(1, {0: "fixed"}, E="200 GPa", I="1e-8 m^4").load(60, at=1).deflection(1).to("mm")
        Quantity('-10 mm')
        """
        return self._at("deflection", x)

    @exact
    def bending_stress(self, x, y):
        """The stress along the beam from bending. It needs I.

        Parameters
        ----------
        x : str, Quantity or number
            The place, from the left end.
        y : str, Quantity or number
            The height above the middle line. A plain number is in m.

        Returns
        -------
        Quantity
            In Pa, positive for a pull.

        Examples
        --------
        >>> beam = Beam(4, {0: "pin", 4: "pin"}, I="8e-6 m^4").load("8 kN", at=2)
        >>> beam.bending_stress(2, "-5 cm").to("MPa")           # it is pulled at the bottom
        Quantity('50 MPa')
        """
        if self._I is None:
            raise ValueError('the stress depends on I: Beam(..., I="8e-5 m^4")')
        return Quantity(-self.moment(x).value*in_unit(y, "m", "y")/self._I, "Pa")

    @exact
    def _largest(self, what, slopes):
        """Where the size of something is largest. slopes are the terms of its derivative."""
        terms = self._terms(what)
        ends = sorted({Num(0), self._length, *(a for c, a, n in terms)})
        best = (Num(0), Num(0))

        def look(x, value):
            nonlocal best
            if abs(value) > abs(best[1])*(1 + Num(10)**(8 - Num.precision)):
                best = x, value
        for low, high in zip(ends, ends[1:]):
            here = [t for t in terms if t[1] <= low]
            places = [low, high] + [low + z.real for z in self._zeros([t for t in slopes if t[1] <= low], low)
                                    if z.is_real() and 0 < z.real < high - low]
            for x in places:
                look(x, sum((c*(x - a)**n if n else c for c, a, n in here), Num(0)))
        return Quantity(best[0], "m"), Quantity(best[1], _UNITS[what])

    @staticmethod
    def _zeros(terms, start):
        """Where the sum of the terms is 0, from start, if it isn't constant."""
        most = max((n for c, a, n in terms), default=0)
        p = [Num(0)]*(most + 1)
        for c, a, n in terms:
            for k in range(n + 1):
                p[k] += c*_binomial(n, k)*((start - a)**(n - k) if n > k else 1)
        size = [abs(c) for c in p]
        while len(p) > 1 and size[len(p) - 1] <= max(size)*Num(10)**(8 - Num.precision):
            p.pop()
        return polyroots(p[::-1]) if len(p) > 1 else []

    @property
    def max_moment(self):
        """The largest bending moment in size, as (place, moment)."""
        return self._largest("moment", self._terms("shear"))

    @property
    def max_shear(self):
        """The largest shear force in size, as (place, force)."""
        load = [(c*n, a, n - 1) for c, a, n in self._terms("shear") if n]
        return self._largest("shear", load)

    @property
    def max_deflection(self):
        """The farthest that the beam bends, as (place, deflection). It needs E and I."""
        return self._largest("deflection", self._terms("slope"))

    def curve(self, what):
        """One of the diagrams as a function of plain numbers, for plots and integrals.

        Parameters
        ----------
        what : str
            "shear", "moment", "slope" or "deflection".

        Returns
        -------
        function
            From the place in m to the value in N, N m, radians or m.

        Raises
        ------
        ValueError
            If there is no such diagram.

        Examples
        --------
        >>> shear = Beam(4, {0: "pin", 4: "pin"}).load(100, at=1).curve("shear")
        >>> shear(0.5), shear(3)
        (Num('75'), Num('-25'))
        """
        if what not in _UNITS:
            raise ValueError(f"there are {', '.join(_UNITS)}, not {what!r}")
        terms = self._terms(what)

        def f(x):
            return _value(terms, x)
        f.__name__ = what
        return f
