"""The fields of charges, wires, dipoles and light waves."""

from ..calculus.derivatives import derivative
from ..calculus.integrals import _gauss_nodes
from ..core.dual import _primal
from ..core.functions import cos, pi, sin, sqrt
from ..core.num import Num
from ..core.vector import Vector, _vector_function_of, cross, dot
from .electromagnetism import NAMES, ElectromagneticField, _medium, _Rounded, _scalar
from .given import settled, to_si, to_si_vector

__all__ = ["field_of_charges", "field_of_wire", "field_of_dipole", "field_of_moving_charge",
           "plane_wave"]


def _numeric(f):
    """Three parts that are worked out together, without a formula."""
    return _Rounded(f, NAMES)


def _length(r):
    return sqrt(dot(r, r))


def field_of_charges(charges, medium=None):
    """The electric field of charges that don't move, by Coulomb's law.

    Parameters
    ----------
    charges : list of tuple
        Each is (charge, place), such as ``("2 nC", [0, 0, "5 cm"])``. Plain numbers are in C and m.
    medium : Medium, optional
        What the charges are in.

    Returns
    -------
    ElectromagneticField
        The field. .potentials has its voltage, which is 0 far away.

    Raises
    ------
    ValueError
        If a unit doesn't fit, or a place doesn't have 3 parts.

    See Also
    --------
    field_of_wire : Charged and electric wires.
    field_of_moving_charge : A charge that moves.

    Examples
    --------
    >>> pair = field_of_charges([("1 nC", [0, 0, "5 cm"]), ("-1 nC", [0, 0, "-5 cm"])])
    >>> E, B = pair.at(["10 cm", 0, 0])
    >>> f"{E:.4}"
    'Vector(0, 0, -643.1) V/m'
    >>> voltage = pair.potentials[0]
    >>> f"{voltage(0, 0, 0.1, 0):.4} V"
    '119.8 V'
    """
    m = _medium(medium)
    known = [(to_si(q, "C", "the charge") / (4 * pi() * m.epsilon), to_si_vector(at, "m", "the place"))
             for q, at in charges]

    def E(x, y, z):
        total = Vector(0, 0, 0)
        for k, at in known:
            r = Vector(x, y, z) - at
            total = total + r * k / dot(r, r) ** Num("1.5")
        return total

    def V(x, y, z):
        return sum((k / _length(Vector(x, y, z) - at) for k, at in known), Num(0))
    field = ElectromagneticField(E, 0, m)
    field.potentials = _scalar(V, NAMES), field.B
    return field


def field_of_wire(path, current=0, charge=0, start=None, end=None, medium=None, precision=12):
    """The magnetic field of a current in a wire, and the electric field of charge on it.

    Parameters
    ----------
    path : VectorFunction, function or list of points
        The wire, in m: a function of t that gives 3 numbers, or points joined by straight lines.
    current : str, Quantity or number, optional
        The current along it, in A.
    charge : str, Quantity or number, optional
        The charge for each length, in C/m.
    start, end : number, optional
        Where t starts and ends, for a function.
    medium : Medium, optional
        What is around the wire.
    precision : int, optional
        How many digits to work out, for a path that is a function.

    Returns
    -------
    ElectromagneticField
        The field, by the laws of Biot and Savart and of Coulomb.

    Raises
    ------
    ValueError
        If start and end are missing, or the path isn't in space.
    ArithmeticError
        When you call it at a place that is too close to the wire.

    See Also
    --------
    field_of_charges : Single charges.
    ElectromagneticField.current_through : Goes back from the field to the current.

    Notes
    -----
    A steady current needs a closed loop, or a wire that is very long. For a short open wire the
    magnetic field alone doesn't obey Ampere's law, because charge would pile up at the ends.

    Examples
    --------
    A round loop, and a coil with 10 turns at its middle:

    >>> loop = field_of_wire(lambda t: [cos(t), sin(t), 0], "1 A", start=0, end=2*pi())
    >>> E, B = loop.at([0, 0, 0])
    >>> f"{abs(B).to('uT'):.4}"
    '0.6283 uT'
    >>> coil = field_of_wire(lambda t: [cos(t), sin(t), t/20], "1 A", start=-10*pi(), end=10*pi())
    >>> f"{coil.at([0, 0, 0])[1][2].to('uT'):.4}"
    '3.374 uT'
    """
    m = _medium(medium)
    i, q = to_si(current, "A", "the current"), to_si(charge, "C/m", "the charge")
    to_B, to_E = m.mu * i / (4 * pi()), q / (4 * pi() * m.epsilon)
    if isinstance(path, (list, tuple)):
        if len(path) < 2:
            raise ValueError("a wire of points needs at least two of them")
        points = [to_si_vector(p, "m", "a point of the wire") for p in path]
        pieces = [(a, _length(b - a), (b - a) / _length(b - a)) for a, b in zip(points, points[1:]) if a != b]

        def seen(r, long, along):
            """From a place at r from the start of a straight piece: the distances to its ends, and
            the integral of 1/distance**3 along it."""
            z_1 = dot(r, along)
            z_2, away = z_1 - long, r - along * z_1
            near = dot(away, away)
            d_1, d_2 = sqrt(near + z_1 * z_1), sqrt(near + z_2 * z_2)
            if _primal(z_1) > 0 > _primal(z_2):              # beside the piece
                return away, d_1, d_2, (z_1 / d_1 - z_2 / d_2) / near
            return away, d_1, d_2, long * (d_1 + d_2) / (d_1 * d_2 * (d_1 * d_2 + z_1 * z_2 + near))

        def E(x, y, z, t):
            total = Vector(0, 0, 0)
            for a, long, along in pieces:
                away, d_1, d_2, much = seen(Vector(x, y, z) - a, long, along)
                total = total + along * (1 / d_2 - 1 / d_1) + away * much
            return total * to_E

        def B(x, y, z, t):
            total = Vector(0, 0, 0)
            for a, long, along in pieces:
                away, _, _, much = seen(Vector(x, y, z) - a, long, along)
                total = total + cross(along, away) * much
            return total * to_B
    else:
        r = _vector_function_of(path) or _vector_function_of(lambda t: Vector(path(t)))
        if r is None or len(r) != 3:
            raise ValueError("the wire must be a function of t that gives 3 numbers, or a list of points")
        if start is None or end is None:
            raise ValueError("give start and end, the values of t where the wire starts and ends")
        low, high, slope = Num(start), Num(end), derivative(r)
        half, middle, made = (high - low) / 2, (high + low) / 2, {}

        def places(n):
            """Points on the wire, and how much wire each stands for."""
            key = n, Num.precision
            if key not in made:
                ts = [(middle + half * s, w) for u, w in _gauss_nodes(n, precision + 10)
                      for s in ([u, -u] if u else [u])]
                made[key] = [(r(t), slope(t) * (half * w)) for t, w in ts]
            return made[key]

        def added(x, y, z, term):
            def total(n):
                whole = Vector(0, 0, 0)
                for at, piece in places(n):
                    away = Vector(x, y, z) - at
                    whole = whole + term(piece, away) / dot(away, away) ** Num("1.5")
                return list(whole)
            r = Vector([_primal(a) for a in (x, y, z)])
            size = sum(abs(piece) / abs(r - at) ** 2 for at, piece in places(12))
            return Vector(settled(total, precision, 12, 700, size))

        def E(x, y, z, t):
            return added(x, y, z, lambda piece, away: away * abs(piece)) * to_E if q else Vector(0, 0, 0)

        def B(x, y, z, t):
            return added(x, y, z, cross) * to_B if i else Vector(0, 0, 0)
    return ElectromagneticField(_numeric(E) if q else 0, _numeric(B) if i else 0, m)


def field_of_dipole(electric=None, magnetic=None, place=(0, 0, 0), frequency=0, medium=None):
    """The field of a small dipole, which can swing and send out waves.

    Parameters
    ----------
    electric : list or Quantity, optional
        The electric dipole moment as a vector, in C m. Give this or magnetic.
    magnetic : list or Quantity, optional
        The magnetic dipole moment as a vector, in A m^2.
    place : list or Quantity, optional
        Where it is, in m.
    frequency : str, Quantity or number, optional
        How often it swings, in Hz. The moment is then multiplied by cos(2 pi f t).
    medium : Medium, optional
        What it is in.

    Returns
    -------
    ElectromagneticField
        The field, right at every distance: near it, far away, and between.

    Raises
    ------
    ValueError
        If both moments or none are given.

    See Also
    --------
    field_of_charges : Two charges at a distance.
    field_of_wire : A loop of wire, which is a magnetic dipole from far away.

    Examples
    --------
    The Earth's magnetic field at the equator and at the pole. The moment points south:

    >>> earth = field_of_dipole(magnetic=[0, 0, "-7.7e22 A m^2"])
    >>> for place in ([earth_radius.value, 0, 0], [0, 0, earth_radius.value]):
    ...     print(f"{abs(earth.at(place)[1]).to('uT'):.3}")
    29.7 uT
    59.4 uT

    A small antenna. Its waves obey Maxwell's equations:

    >>> antenna = field_of_dipole(electric=[0, 0, 1], frequency="0.1", medium=Medium.natural())
    >>> antenna.obeys_maxwell()
    True
    """
    if (electric is None) == (magnetic is None):
        raise ValueError("give the electric or the magnetic moment, and make two fields for both")
    m, at = _medium(medium), to_si_vector(place, "m", "the place")
    v = m.speed
    if electric is not None:
        p = to_si_vector(electric, "C m", "the electric moment")
    else:
        p = to_si_vector(magnetic, "A m^2", "the magnetic moment") / v
    w = 2 * pi() * to_si(frequency, "Hz", "the frequency", low=0)

    def like_E(x, y, z, t):
        r = Vector(x, y, z) - at
        d = _length(r)
        n = r / d
        a = w * (t - d / v)
        P = p * cos(a) if w else p
        total = (n * (3 * dot(n, P)) - P) / d ** 3
        if w:
            slower, fast = p * (-w * sin(a)), p * (-w * w * cos(a))
            total = total + (n * (3 * dot(n, slower)) - slower) / (v * d ** 2) \
                + (n * dot(n, fast) - fast) / (v ** 2 * d)
        return total / (4 * pi() * m.epsilon)

    def like_B(x, y, z, t):
        if not w:
            return Vector(0, 0, 0)
        r = Vector(x, y, z) - at
        d = _length(r)
        a = w * (t - d / v)
        return (cross(p * (-w * sin(a)), r) / d ** 3
                + cross(p * (-w * w * cos(a)), r) / (v * d ** 2)) * (m.mu / (4 * pi()))
    if electric is not None:
        return ElectromagneticField(like_E, like_B, m)
    return ElectromagneticField(lambda x, y, z, t: like_B(x, y, z, t) * -v,
                                lambda x, y, z, t: like_E(x, y, z, t) / v, m)


def field_of_moving_charge(charge, path, medium=None):
    """The field of a charge that moves in any way, with the light it sends out.

    Parameters
    ----------
    charge : str, Quantity, PhysicalConstant or number
        The charge, in C.
    path : function
        Where it is: a function of the time in s that gives 3 numbers, in m. It must always be
        slower than light.
    medium : Medium, optional
        What it moves in. Without it that is empty space.

    Returns
    -------
    ElectromagneticField
        The field, from the formula of Lienard and Wiechert.

    Raises
    ------
    ValueError
        If the path doesn't give 3 numbers. Also when you call the field, if the charge is as fast as
        light.

    See Also
    --------
    field_of_charges : Charges that stay where they are.
    ElectromagneticField.motion : How a charge moves in a field.

    Notes
    -----
    News from the charge travels with the speed of light, so the field at a place shows where the
    charge was a little earlier.

    Examples
    --------
    A charge that goes around in a circle with half the speed of light, in units where c is 1:

    >>> around = field_of_moving_charge(1, lambda t: [cos(t/2), sin(t/2), 0], Medium.natural())
    >>> around.obeys_maxwell(where=[[3, 1, 2, 0]])
    True
    >>> f"{around.B(10, 0, 0, 0)[2]:.6}"
    '0.000890203'
    """
    m = _medium(medium)
    q, c = to_si(charge, "C", "the charge"), m.speed
    w = _vector_function_of(path) or _vector_function_of(lambda t: Vector(path(t)))
    if w is None or len(w) != 3:
        raise ValueError("the path must be a function of the time that gives 3 numbers")
    speed, change = derivative(w), derivative(w, 2)

    def earlier(x, y, z, t):
        """When the light that arrives now was sent."""
        r, now = Vector([_primal(a) for a in (x, y, z)]), _primal(t)

        def late(s):
            return now - s - _length(r - w(s)) / c
        reach = _length(r - w(now)) / c
        if not reach:
            raise ZeroDivisionError("the field has no value where the charge is")
        high, low = now, now - 2 * reach
        for _ in range(400):
            if late(low) >= 0:
                break
            low = now - 2 * (now - low)
        else:
            raise ValueError("no light arrives here. The charge must be slower than light")
        s = (low + high) / 2
        for _ in range(4 * Num.precision):
            gap = late(s)
            low, high = (s, high) if gap > 0 else (low, s)
            away = r - w(s)
            step = s + gap / (1 - dot(away, speed(s)) / (_length(away) * c))
            before, s = s, step if low < step < high else (low + high) / 2
            if abs(s - before) <= reach * Num(10) ** (3 - Num.precision):
                break
        if any(a is not _primal(a) for a in (x, y, z, t)):   # Newton's steps give the slopes too
            for _ in range(3):
                away = Vector(x, y, z) - w(s)
                d = _length(away)
                s = s + (t - s - d / c) / (1 - dot(away, speed(s)) / (d * c))
        return s

    def both(x, y, z, t):
        s = earlier(x, y, z, t)
        r = Vector(x, y, z) - w(s)
        d = _length(r)
        n, b, turn = r / d, speed(s) / c, change(s) / c
        left = 1 - dot(b, b)
        if _primal(left) <= 0:
            raise ValueError("the charge must be slower than light")
        k = (1 - dot(n, b)) ** 3
        E = ((n - b) * left / (k * d ** 2) + cross(n, cross(n - b, turn)) / (k * d * c)) \
            * (q / (4 * pi() * m.epsilon))
        return n, E
    return ElectromagneticField(_numeric(lambda *x: both(*x)[1]),
                                _numeric(lambda *x: cross(*both(*x)) / c), m)


def plane_wave(direction, polarization, wavelength=None, frequency=None, amplitude=1, phase=0,
               medium=None):
    """A wave of light or radio that goes in one direction.

    Parameters
    ----------
    direction : list
        Where it goes. The length doesn't matter.
    polarization : list
        The direction of the electric field, at a right angle to the first. With complex numbers the
        field turns: ``[1, I, 0]`` for a wave along z.
    wavelength : str, Quantity or number, optional
        The wavelength in the medium, in m. Give this or the frequency.
    frequency : str, Quantity or number, optional
        The frequency, in Hz.
    amplitude : str, Quantity or number, optional
        The largest electric field, in V/m.
    phase : number, optional
        Where in its swing it starts, in radians.
    medium : Medium, optional
        What it goes through, without a conductivity.

    Returns
    -------
    ElectromagneticField
        The wave: amplitude * cos(k . r - omega t + phase) along the polarization.

    Raises
    ------
    ValueError
        If the two directions aren't at a right angle, or not exactly one of wavelength and
        frequency is given.

    See Also
    --------
    GaussianBeam : A beam that isn't endlessly wide, like that of a laser.
    PolarizedLight : Filters and wave plates.

    Examples
    --------
    >>> plane_wave([0, 0, 1], [1, 0, 0], wavelength=2*pi(), medium=Medium.natural())
    <electromagnetic field: E = lambda x, y, z, t: Vector(cos(z - t), 0, 0), B = lambda x, y, z, t: Vector(0, cos(z - t), 0)>

    Sunlight has 1361 W/m^2. This is the wave with that power on average:

    >>> wave = plane_wave([1, 0, 0], [0, 1, 0], wavelength="500 nm", amplitude="1012.7 V/m")
    >>> f"{wave.poynting()(0, 0, 0, 0)[0]/2:.4}"
    '1361'
    """
    m = _medium(medium)
    if m.conductivity:
        raise ValueError("in something that conducts, waves get weaker. See Medium.wave_number")
    n = to_si_vector(direction, "", "the direction")
    p = Vector([Num(a) for a in polarization])
    if len(p) != 3 or not abs(n) or not abs(p):
        raise ValueError("direction and polarization need 3 parts that aren't all 0")
    n, p = n / abs(n), p / abs(p)
    if abs(sum(a * b for a, b in zip(n, p))) > Num("1e-12"):
        raise ValueError("the polarization must be at a right angle to the direction")
    if (wavelength is None) == (frequency is None):
        raise ValueError("give the wavelength or the frequency")
    if frequency is None:
        k = 2 * pi() / to_si(wavelength, "m", "the wavelength", above=0)
    else:
        k = 2 * pi() * to_si(frequency, "Hz", "the frequency", above=0) / m.speed
    a, start = to_si(amplitude, "V/m", "the amplitude"), to_si(phase, "rad", "the phase")
    ahead, beside = Vector([c.real for c in p]) * a, Vector([c.imag for c in p]) * a

    def E(x, y, z, t):
        angle = k * (dot(n, Vector(x, y, z)) - m.speed * t) + start
        return ahead * cos(angle) - beside * sin(angle)
    return ElectromagneticField(E, lambda x, y, z, t: cross(n, E(x, y, z, t)) / m.speed, m)
