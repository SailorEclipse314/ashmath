"""Four-vectors: events, velocities and momenta, with collisions and decays."""

from ..core.functions import cos, pi, sin, sqrt
from ..core.num import Num
from ..core.vector import Vector
from ..constants.physical import PhysicalConstant, speed_of_light
from ..physics.given_exactly import exact
from ..physics.quantities import Quantity
from ..physics.unit_table import dimension, read
from .geometric_units import _has_unit, _velocity

__all__ = ["FourVector", "center_of_mass", "invariant_mass", "mandelstam", "threshold_energy",
           "two_body_decay"]

_LENGTH, _TIME, _ENERGY, _MOMENTUM, _MASS = (dimension(read(u)) for u in ("m", "s", "J", "kg m/s", "kg"))


def _same_kind(given):
    """These parts as (numbers, the unit of all). Times become lengths, and momenta and masses energies."""
    given = [Quantity(x) if _has_unit(x) else Num(x) for x in given]
    units = [x for x in given if isinstance(x, Quantity)]
    if not units:
        return given, ""
    c = Quantity(speed_of_light)
    kinds = [dimension(x._units) for x in units]
    if set(kinds) <= {_LENGTH, _TIME}:
        lengths = [x for x, kind in zip(units, kinds) if kind == _LENGTH]
        unit, factors = lengths[0].unit if lengths else "m", {_TIME: c}
    elif set(kinds) <= {_ENERGY, _MOMENTUM, _MASS}:
        energies = [x for x, kind in zip(units, kinds) if kind == _ENERGY]
        unit = energies[0].unit if energies else next((u for u in map(_energy_unit, units) if u != "J"), "J")
        factors = {_MOMENTUM: c, _MASS: c**2}
    else:
        unit, factors = units[0].unit, {}
    out = []
    for x in given:
        if isinstance(x, Quantity):
            factor = factors.get(dimension(x._units))
            x = (x if factor is None else x * factor).to(unit).value
        out.append(x)
    return out, unit


def _energy_unit(q):
    """The energy in units like GeV/c or MeV/c^2. Otherwise J."""
    first = q.unit.split("/")[0].strip()
    try:
        if dimension(read(first)) == _ENERGY:
            return first
    except ValueError:
        pass
    return "J"


class FourVector:
    """A vector in spacetime: a time and three places, or an energy and a momentum.

    Parameters
    ----------
    t, x, y, z : number, str or Quantity
        The four parts. With units, times are multiplied by c, so that all parts are lengths, and momenta and
        masses by c or c**2, so that all are energies.

    Raises
    ------
    ValueError
        If the units don't belong together.

    See Also
    --------
    lorentz_boost : What someone sees who moves.
    invariant_mass, two_body_decay : Particles that meet or fall apart.
    minkowski_spacetime : The spacetime they are in.

    Notes
    -----
    dot has the signs -, +, +, +, like all metrics in ashmath. So v.dot(v) is below 0 for something that is
    slower than light. Plain numbers are in units where c = 1.

    .t, .x, .y and .z are the parts, and v[0] to v[3] too. You can add four-vectors and multiply them by
    numbers.

    Examples
    --------
    >>> event = FourVector(5, 3, 0, 0)
    >>> event.interval, event.kind
    (Num('-16'), 'timelike')
    >>> electron = FourVector.particle(electron_mass, momentum=["1 MeV/c", 0, 0])
    >>> f"{electron.energy.to('MeV'):.5}, {electron.velocity[0]:.4}"
    '1.123 MeV, 0.8905 c'
    """

    @exact
    def _read_parts(self, parts):
        return _same_kind(parts)

    def __init__(self, t, x=0, y=0, z=0):
        self._parts, self._unit = self._read_parts([t, x, y, z])

    @staticmethod
    def _make(parts, unit):
        v = object.__new__(FourVector)
        v._parts, v._unit = list(parts), unit
        return v

    def _rounded(self):
        return self._make([part + 0 for part in self._parts], self._unit)

    @staticmethod
    def particle(mass, velocity=None, momentum=None):
        """The energy and momentum of a particle, from its velocity or its momentum.

        A plain number for the velocity is a part of c, along x. With neither, the particle is at rest.

            FourVector.particle("938.27 MeV/c^2", velocity="0.6")
            FourVector.particle(0, momentum=[1, 0, 0])               # light
        """
        if velocity is not None and momentum is not None:
            raise TypeError("give the velocity or the momentum, not both")
        return _particle(mass, velocity, momentum)

    @staticmethod
    def from_velocity(velocity):
        """The four-velocity of something with this velocity, in units of c.

            FourVector.from_velocity([0.6, 0, 0])        # FourVector(1.25, 0.75, 0, 0)
        """
        return _four_velocity(velocity)

    # ---- its parts ----

    def _out(self, value, unit=None):
        unit = self._unit if unit is None else unit
        return Quantity(value, unit) if self._unit else value

    @property
    def t(self):
        """The first part, the time or the energy."""
        return self[0]

    @property
    def x(self):
        """The second part."""
        return self[1]

    @property
    def y(self):
        """The third part."""
        return self[2]

    @property
    def z(self):
        """The last part."""
        return self[3]

    @property
    def space(self):
        """The last three parts, as a Vector or a Quantity."""
        return self._out(Vector(self._parts[1:]))

    def __getitem__(self, i):
        return self._out(self._parts[i])

    def __len__(self):
        return 4

    def __iter__(self):
        return (self._out(part) for part in self._parts)

    def __repr__(self):
        parts = ", ".join(f"{part}" for part in self._parts)
        return f"FourVector({parts})" + (f" {self._unit}" if self._unit else "")

    # ---- what everybody agrees on ----

    @exact
    def _dot(self, other):
        a, b = self._parts, other._in(self._unit)
        return a[1] * b[1] + a[2] * b[2] + a[3] * b[3] - a[0] * b[0]

    def _in(self, unit):
        """The parts in this unit."""
        if self._unit == unit:
            return self._parts
        if not self._unit or not unit:
            if any(self._parts) and unit:
                raise ValueError("one of these four-vectors has units and the other has none")
            return self._parts
        return [Quantity(part, self._unit).to(unit).value for part in self._parts]

    def dot(self, other):
        """The product of two four-vectors, with the signs -, +, +, +. Everybody gets the same one."""
        other = _four_vector(other)
        if other._unit and self._unit and dimension(read(other._unit)) != dimension(read(self._unit)):
            product = self._make(self._parts, "")._dot(self._make(other._parts, ""))
            return Quantity(product, "") * Quantity(1, self._unit) * Quantity(1, other._unit)
        if bool(other._unit) != bool(self._unit):
            unit = self._unit or other._unit
            return Quantity(self._make(self._parts, "")._dot(self._make(other._parts, "")), unit)
        product = self._dot(other)
        return Quantity(product, "") * Quantity(1, self._unit)**2 if self._unit else product

    @property
    def interval(self):
        """The product with itself: below 0 if it is slower than light, and 0 for light."""
        return self.dot(self)

    @property
    def kind(self):
        """"timelike", "lightlike" or "spacelike": slower than light, as fast, or faster."""
        size = max(abs(part) for part in self._parts)
        square = self._dot(self)
        if abs(square) <= size**2 * Num(10)**(5 - Num.precision):
            return "lightlike"
        return "timelike" if square < 0 else "spacelike"

    @exact
    def _length(self):
        square = -self._dot(self)
        if square < 0:
            if self.kind == "lightlike":
                return Num(0)
            raise ValueError("this is spacelike: nothing can move along it")
        return sqrt(square)

    @property
    def proper_time(self):
        """The time that passes on a clock that moves along it."""
        if not self._unit:
            return self._length()
        return (Quantity(self._length(), self._unit) / Quantity(speed_of_light)).to("s")

    @property
    def mass(self):
        """The mass that belongs to this energy and momentum."""
        return self._out(self._length(), f"{self._unit}/c^2")

    # ---- energy and motion ----

    @property
    def energy(self):
        """The energy, the first part."""
        return self[0]

    @property
    def kinetic_energy(self):
        """The energy without the one of the mass."""
        return self._out(self._parts[0] - self._length())

    @property
    def momentum(self):
        """The momentum in space."""
        return self._out(Vector(self._parts[1:]), f"{self._unit}/c")

    @property
    @exact
    def velocity(self):
        """The velocity of something that moves along it. Without units it is in parts of c."""
        if not self._parts[0]:
            raise ValueError("this has no time in it, so no velocity")
        v = Vector(self._parts[1:]) / self._parts[0]
        return Quantity(v, "c") if self._unit else v

    def seen_from(self, velocity):
        """This four-vector for someone who moves with this velocity, see lorentz_boost."""
        from .lorentz import lorentz_boost
        return lorentz_boost(velocity)(self)

    # ---- arithmetic ----

    def __add__(self, other):
        if not isinstance(other, FourVector):
            return NotImplemented
        unit = self._unit or other._unit
        return self._make([a + b for a, b in zip(self._in(unit), other._in(unit))], unit)

    def __neg__(self):
        return self._make([-part for part in self._parts], self._unit)

    def __sub__(self, other):
        return self + -other if isinstance(other, FourVector) else NotImplemented

    def __mul__(self, k):
        if isinstance(k, FourVector):
            raise TypeError("use a.dot(b) for the product of two four-vectors")
        if isinstance(k, (Quantity, PhysicalConstant)):
            return FourVector(*[part * Quantity(k) for part in self])
        return self._make([part * Num(k) for part in self._parts], self._unit)

    __rmul__ = __mul__

    def __truediv__(self, k):
        if isinstance(k, (Quantity, PhysicalConstant)):
            return FourVector(*[part / Quantity(k) for part in self])
        return self._make([part / Num(k) for part in self._parts], self._unit)

    def __eq__(self, other):
        if not isinstance(other, FourVector):
            return NotImplemented
        if bool(self._unit) != bool(other._unit):
            return False
        return all(a == b for a, b in zip(self._parts, other._in(self._unit)))

    __hash__ = None


def _four_vector(given):
    if isinstance(given, FourVector):
        return given
    if isinstance(given, (list, tuple, Vector)) and len(given) == 4:
        return FourVector(*given)
    raise TypeError("this needs a FourVector, like FourVector(5, 3, 0, 0)")


@exact
def _four_velocity(velocity):
    v = _velocity(velocity)
    gamma = 1 / sqrt(1 - sum(part**2 for part in v))
    return FourVector._make([gamma] + [gamma * part for part in v], "")


@exact
def _particle(mass, velocity, momentum):
    if momentum is not None:
        if isinstance(momentum, Quantity) and isinstance(momentum.value, Vector):
            momentum = [momentum[k] for k in range(len(momentum))]
        parts = list(momentum) if isinstance(momentum, (list, tuple, Vector)) else [momentum]
        (m, *p), unit = _same_kind([mass] + parts + [0] * (3 - len(parts)))
        if m < 0:
            raise ValueError("the mass can't be below 0")
        return FourVector._make([sqrt(m**2 + sum(part**2 for part in p))] + p, unit)
    (m,), unit = _same_kind([mass])
    if not m > 0:
        raise ValueError("the mass must be above 0. For light, give the momentum")
    u = _four_velocity(0 if velocity is None else velocity)
    return FourVector._make([part * m for part in u._parts], unit)


# ---------------------------------------------------------------------------
# Particles that meet and fall apart
# ---------------------------------------------------------------------------

def _total(particles):
    if not particles:
        raise TypeError("give at least one FourVector")
    total = _four_vector(particles[0])
    for p in particles[1:]:
        total = total + _four_vector(p)
    return total


def invariant_mass(*particles):
    """The mass of several particles together, the same for everybody.

    Parameters
    ----------
    *particles : FourVector
        Their energies and momenta.

    Returns
    -------
    Quantity or Num
        The mass. It is the energy, divided by c**2, that a collision can turn into new particles.

    Raises
    ------
    ValueError
        If some have units and others not.

    See Also
    --------
    center_of_mass : The same with a velocity.
    two_body_decay : The other way.

    Examples
    --------
    Two protons that meet with 6.8 TeV each, as at the Large Hadron Collider:

    >>> one = FourVector.particle(proton_mass, momentum=["6.8 TeV/c", 0, 0])
    >>> two = FourVector.particle(proton_mass, momentum=["-6.8 TeV/c", 0, 0])
    >>> f"{invariant_mass(one, two):.4}"
    '13.6 TeV/c^2'
    """
    return _total(particles).mass


def center_of_mass(*particles):
    """The velocity of the frame where the momenta of these particles add up to 0.

    Parameters
    ----------
    *particles : FourVector
        Their energies and momenta.

    Returns
    -------
    Quantity or Vector
        The velocity, for lorentz_boost. Without units it is in parts of c.

    Raises
    ------
    ValueError
        If there is no such frame, as for one ray of light.

    See Also
    --------
    invariant_mass : The energy there, divided by c**2.
    lorentz_boost : Goes to that frame.

    Examples
    --------
    >>> moving, resting = FourVector(5, 3, 0, 0), FourVector(4, 0, 0, 0)
    >>> v = center_of_mass(moving, resting)
    >>> v
    Vector(0.33333333333333333333333333333333333333333333333333, 0, 0)
    >>> f"{(moving + resting).seen_from(v).t:.6}"
    '8.48528'
    """
    total = _total(particles)
    if total.kind != "timelike":
        raise ValueError("these have no frame where their momenta add up to 0")
    return total.velocity


def mandelstam(p1, p2, p3):
    """The numbers s, t and u of a collision where p1 and p2 come in, and p3 and another one go out.

    Parameters
    ----------
    p1, p2 : FourVector
        What comes in.
    p3 : FourVector
        One of the two that go out.

    Returns
    -------
    tuple
        s, t and u, which are squares of energies. s is the square of the energy in the center of mass. All
        three together are the sum of the four squared masses.

    See Also
    --------
    invariant_mass : The square root of s.

    Examples
    --------
    Two photons that turn into two others, by 90 degrees:

    >>> a, b, out = FourVector(1, 1), FourVector(1, -1), FourVector(1, 0, 1)
    >>> mandelstam(a, b, out)
    (Num('4'), Num('-2'), Num('-2'))
    """
    p1, p2, p3 = _four_vector(p1), _four_vector(p2), _four_vector(p3)
    return tuple(-p.interval for p in (p1 + p2, p1 - p3, p2 - p3))


@exact
def threshold_energy(beam, target, products):
    """The least kinetic energy that a particle needs to make new ones, if it hits one at rest.

    Parameters
    ----------
    beam, target : number, str, Quantity or PhysicalConstant
        The masses of the particle that comes and of the one at rest. A photon has mass 0.
    products : list
        The masses of all particles after the collision.

    Returns
    -------
    Quantity or Num
        The kinetic energy. It is 0 if the collision gives off energy anyway.

    Raises
    ------
    ValueError
        If the target has no mass, or a unit doesn't fit.

    See Also
    --------
    invariant_mass : The energy that is there for new particles.

    Examples
    --------
    To make an antiproton, a proton that hits another one needs six times the energy in its mass:

    >>> threshold_energy(1, 1, [1, 1, 1, 1])
    Num('6')
    >>> threshold_energy(proton_mass, proton_mass, [proton_mass]*4).to("GeV").value > 5.6
    True
    """
    (m, target, *made), unit = _same_kind([beam, target, *products])
    if not target > 0:
        raise ValueError("the target needs a mass, or it can't be at rest")
    if m < 0 or not made or min(made) < 0:
        raise ValueError("the masses can't be below 0, and there must be products")
    needed = max(Num(0), (sum(made)**2 - (m + target)**2) / (2 * target))
    return Quantity(needed, unit) if unit else needed


@exact
def _decay(mass, first, second, theta, phi):
    (M, m1, m2), unit = _same_kind([mass, first, second])
    if m1 < 0 or m2 < 0 or not M > 0:
        raise ValueError("the masses can't be below 0")
    if m1 + m2 > M:
        raise ValueError("it can't fall apart into these: together they are heavier")
    p = sqrt((M**2 - (m1 + m2)**2) * (M**2 - (m1 - m2)**2)) / (2 * M)
    theta, phi = theta * pi() / 180, phi * pi() / 180
    way = [p * sin(theta) * cos(phi), p * sin(theta) * sin(phi), p * cos(theta)]
    return [FourVector._make([sqrt(p**2 + m1**2)] + way, unit),
            FourVector._make([sqrt(p**2 + m2**2)] + [-c for c in way], unit)]


def two_body_decay(particle, first, second, theta=0, phi=0):
    """A particle that falls apart into two.

    Parameters
    ----------
    particle : FourVector, number, str or Quantity
        Its energy and momentum. A mass is enough if it is at rest.
    first, second : number, str or Quantity
        The masses of the two that it turns into. 0 is light.
    theta, phi : number, optional
        The direction of the first one, in degrees, as seen by the particle that falls apart. theta is
        counted from the z-axis.

    Returns
    -------
    tuple of FourVector
        The two. Together they have the energy and momentum from before.

    Raises
    ------
    ValueError
        If the two are heavier than the particle.

    See Also
    --------
    invariant_mass : The other way.

    Examples
    --------
    A pion at rest turns into a muon and a neutrino:

    >>> muon, neutrino = two_body_decay("139.57 MeV/c^2", muon_mass, 0)
    >>> f"{muon.kinetic_energy:.3}, {neutrino.energy:.4}"
    '4.12 MeV, 29.79 MeV'
    """
    from .lorentz import lorentz_boost
    whole = particle if isinstance(particle, FourVector) else None
    pair = _decay(whole.mass if whole else particle, first, second, Num(theta), Num(phi))
    if whole and any(whole._parts[1:]):
        back = lorentz_boost([-part for part in Vector(whole._parts[1:]) / whole._parts[0]])
        pair = [back(p) for p in pair]
    return tuple(p._rounded() for p in pair)
