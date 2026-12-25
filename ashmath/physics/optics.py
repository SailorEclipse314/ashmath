"""Lenses, mirrors, thin films, polarized light, diffraction and laser beams."""

from ..calculus.series import inf
from ..core.functions import (
    asin, atan, atan2, conjugate, cos, exp, imag, pi, real, sin, sqrt, tan)
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.precision import _round_to
from ..core.vector import Vector, dot
from ..special.bessel import besselj
from ..special.error_functions import fresnelc, fresnels
from .given import read_angle, degrees, to_si, whole
from .quantities import Quantity

__all__ = ["OpticalSystem", "thin_films", "refract", "PolarizedLight", "slit_pattern", "airy_pattern",
           "fresnel_pattern", "GaussianBeam"]


def _index(n, name="the index of refraction"):
    return to_si(n, "", name, above=0)


# ---------------------------------------------------------------------------
# Lenses and mirrors
#
# A ray is its height y and its angle a. For small angles, everything it meets
# multiplies (y, a) by a 2 by 2 matrix.
# ---------------------------------------------------------------------------

class OpticalSystem:
    """Lenses, mirrors and the space between them, in the order in which light meets them.

    Parameters
    ----------
    index : number, optional
        The index of refraction in front of the first part. 1 is air.

    See Also
    --------
    refract : A ray at any angle, without the approximation.
    GaussianBeam : Laser beams, which go through such a system too.
    physics_equation : "thin lens equation" and others.

    Notes
    -----
    Start with ``OpticalSystem()`` and add parts: ``.space(d)``, ``.lens(f)``, ``.mirror(R)`` and
    ``.surface(R, index)`` each give a new system. It is right for rays near the axis, with small
    angles.

    Lengths can be text such as "5 cm". Plain numbers are in m. Heights above the axis are positive, and
    so are angles that go up.

    .matrix is the 2 by 2 matrix [[A, B], [C, D]] that turns the height and the angle of a ray into
    those behind the system.

    Examples
    --------
    An object 30 cm in front of a lens. The image is upside down and half as large:

    >>> lens = OpticalSystem().lens("10 cm")
    >>> place, size = lens.image("30 cm")
    >>> place.to("cm"), size
    (Quantity('15 cm'), Num('-0.5'))

    Two lenses, 5 cm apart:

    >>> two = OpticalSystem().lens("10 cm").space("5 cm").lens("20 cm")
    >>> f"{two.focal_length.to('cm'):.4}", f"{two.back_focal_distance.to('cm'):.3}"
    ('8 cm', '4 cm')

    A glass lens from its two surfaces, 4 mm thick:

    >>> real_lens = OpticalSystem().surface("5 cm", "1.5168").space("4 mm").surface("-5 cm", 1)
    >>> f"{real_lens.focal_length.to('cm'):.5}"
    '4.9043 cm'
    """

    def __init__(self, index=1):
        self._start = self.index = _index(index)
        self._parts = ()                       # (what it is, its matrix, its length)
        self.matrix = Matrix([[1, 0], [0, 1]])

    def __repr__(self):
        return "<optical system: " + (", ".join(name for name, _, _ in self._parts) or "empty") + ">"

    def _with(self, name, matrix, length=0, index=None):
        new = OpticalSystem(self._start)
        new._parts = self._parts + ((name, matrix, Num(length)),)
        new.matrix, new.index = matrix @ self.matrix, self.index if index is None else index
        return new

    def space(self, distance):
        """Add empty space, or glass if the last surface led into it.

        Parameters
        ----------
        distance : str, Quantity or number
            How long it is, in m.

        Returns
        -------
        OpticalSystem
            The system with the space at its end.
        """
        d = to_si(distance, "m", "the distance", low=0)
        return self._with(f"{d:.6} m", Matrix([[1, d], [0, 1]]), d)

    def lens(self, focal_length):
        """Add a thin lens.

        Parameters
        ----------
        focal_length : str, Quantity or number
            Its focal length, in m. It is negative for a lens that spreads light.

        Returns
        -------
        OpticalSystem
            The system with the lens at its end.
        """
        f = _not_zero(to_si(focal_length, "m", "the focal length"), "the focal length")
        return self._with(f"lens f = {f:.6} m", Matrix([[1, 0], [-1 / f, 1]]))

    def mirror(self, radius=inf):
        """Add a mirror. What comes after it is what the light meets on its way back.

        Parameters
        ----------
        radius : str, Quantity, number or inf, optional
            The radius of its curve, in m. It is positive for a hollow mirror, which collects light.
            Without it the mirror is flat.

        Returns
        -------
        OpticalSystem
            The system with the mirror at its end.
        """
        bend = _bend(radius)
        return self._with("mirror" + (f" R = {1 / bend:.6} m" if bend else ""),
                          Matrix([[1, 0], [-2 * bend, 1]]))

    def surface(self, radius, index):
        """Add a surface to another material.

        Parameters
        ----------
        radius : str, Quantity, number or inf
            The radius of its curve, in m: positive if it bulges towards the light that comes, and inf
            if it is flat.
        index : number
            The index of refraction behind it.

        Returns
        -------
        OpticalSystem
            The system with the surface at its end.
        """
        bend, n = _bend(radius), _index(index)
        return self._with(f"surface to n = {n:.6}", Matrix(
            [[1, 0], [(self.index - n) * bend / n, self.index / n]]), index=n)

    def then(self, other):
        """Add all parts of another system.

        Parameters
        ----------
        other : OpticalSystem
            What comes after this one. It must start with the index that this one ends with.

        Returns
        -------
        OpticalSystem
            Both together.

        Examples
        --------
        >>> f"{OpticalSystem().lens(1).then(OpticalSystem().lens(1)).focal_length}"
        '0.5 m'
        """
        if other._start != self.index:
            raise ValueError("the second system starts in something else than the first one ends in")
        new = self
        for name, matrix, length in other._parts:
            new = new._with(name, matrix, length)
        new.index = other.index
        return new

    # ---- what it does ----

    @property
    def focal_length(self):
        """The focal length, from the plane where the system seems to bend the light."""
        return Quantity(-1 / self._power(), "m")

    @property
    def back_focal_distance(self):
        """How far behind the last part light from very far away comes together."""
        return Quantity(-self.matrix[0][0] / self._power(), "m")

    @property
    def front_focal_distance(self):
        """How far in front of the first part a lamp must be, so that its light comes out parallel."""
        return Quantity(-self.matrix[1][1] / self._power(), "m")

    def _power(self):
        if abs(self.matrix[1][0]) < Num("1e-30"):
            raise ValueError("this system has no focal length: parallel light stays parallel")
        return self.matrix[1][0]

    def image(self, distance):
        """Where the image of an object is, and how large.

        Parameters
        ----------
        distance : str, Quantity, number or inf
            How far in front of the first part the object is, in m.

        Returns
        -------
        tuple
            How far behind the last part the image is, as a Quantity, and how many times larger it is,
            as a Num. If the distance is negative the image can only be seen by looking through. If
            the size is negative, it is upside down. For an object at inf the size is 0.

        Raises
        ------
        ValueError
            If the light comes out parallel, so that there is no image.

        Examples
        --------
        A magnifying glass:

        >>> place, size = OpticalSystem().lens("10 cm").image("8 cm")
        >>> place.to("cm"), size
        (Quantity('-40 cm'), Num('5'))
        """
        if distance is inf:
            return self.back_focal_distance, Num(0)
        d = to_si(distance, "m", "the distance")
        (a, b), (c, e) = self.matrix[0], self.matrix[1]
        below = c * d + e
        if abs(below) < Num("1e-30"):
            raise ValueError("there is no image: the light comes out parallel")
        place = -(a * d + b) / below
        return Quantity(place, "m"), a + c * place

    def trace(self, height, angle=0):
        """The way of a ray through the system.

        Parameters
        ----------
        height : str, Quantity or number
            Its height above the axis at the start, in m.
        angle : str, Quantity or number, optional
            Its angle at the start, in degrees. It should be small.

        Returns
        -------
        list of tuple
            (position, height) in m, at the start and behind each part. Plot.points draws it.

        Examples
        --------
        >>> OpticalSystem().space(1).lens(1).space(1).trace("1 cm")
        [(Num('0'), Num('0.01')), (Num('1'), Num('0.01')), (Num('1'), Num('0.01')), (Num('2'), Num('0'))]
        """
        ray = Vector(to_si(height, "m", "the height"), read_angle(angle))
        place, way = Num(0), [(Num(0), ray[0])]
        for _, matrix, length in self._parts:
            ray, place = matrix @ ray, place + length
            way.append((place, ray[0]))
        return way

    @property
    def is_stable(self):
        """Does a ray that goes around in this system again and again stay near the axis?

        For a laser, add everything that light meets on one way there and back."""
        return abs(self.matrix[0][0] + self.matrix[1][1]) / 2 < 1


def _not_zero(x, name):
    if not x:
        raise ValueError(f"{name} can't be 0")
    return x


def _bend(radius):
    """1/R."""
    return Num(0) if radius is inf else 1 / _not_zero(to_si(radius, "m", "the radius"), "the radius")


def refract(direction, normal, index_1, index_2):
    """How a ray goes on behind a surface, by Snell's law in space.

    Parameters
    ----------
    direction : Vector or list
        Where the ray goes, with 2 or 3 parts. The length doesn't matter.
    normal : Vector or list
        The direction at a right angle to the surface, to either side.
    index_1, index_2 : number
        The index of refraction in front of the surface and behind it.

    Returns
    -------
    tuple
        The direction of the ray that goes through, and of the one that is reflected, each with length
        1. The first is None if all light is reflected.

    Raises
    ------
    ValueError
        If a direction has length 0.

    See Also
    --------
    thin_films : How much light is reflected.
    OpticalSystem : Lenses, for small angles.

    Examples
    --------
    >>> through, back = refract([1, -1], [0, 1], 1, sqrt(2))
    >>> through
    Vector(0.5, -0.866025403784438646763723170752936183471402627)
    >>> back
    Vector(0.707106781186547524400844362104849039284835938, 0.707106781186547524400844362104849039284835938)

    From glass at a flat angle nothing gets out:

    >>> refract([1, -1], [0, 1], 1.5, 1)[0] is None
    True
    """
    d, n = Vector(direction), Vector(normal)
    if len(d) != len(n) or not abs(d) or not abs(n):
        raise ValueError("direction and normal need the same number of parts, and a length above 0")
    d, n = d / abs(d), n / abs(n)
    c = -dot(d, n)
    if c < 0:
        n, c = -n, -c
    ratio = _index(index_1) / _index(index_2)
    inside = 1 - ratio ** 2 * (1 - c * c)
    back = d + n * (2 * c)
    through = None if inside < 0 else d * ratio + n * (ratio * c - sqrt(inside))
    return tuple(None if way is None else Vector([_clean(part) for part in way]) for way in (through, back))


# ---------------------------------------------------------------------------
# Thin films
# ---------------------------------------------------------------------------

def stack(first, layers, last):
    """How a wave goes through layers: (r, t) for the field along the layers.

    first and last are how much magnetic field (or motion, for sound) a wave has for its electric
    field (or pressure). A layer is (that number, how much its phase grows)."""
    b, c = Num(1), last
    for size, phase in reversed(layers):
        co, si_ = cos(phase), I * sin(phase)
        b, c = b * co - si_ * c / size, c * co - si_ * size * b
    below = first * b + c
    return (first * b - c) / below, 2 * first / below


class _Films:
    """What thin_films gives."""

    def __init__(self, r, t, through):
        self.r_s, self.r_p = r
        self.t_s, self.t_p = t
        self.R_s, self.R_p = (real(x * conjugate(x)) for x in r)
        self.T_s, self.T_p = (real(x) for x in through)
        self.R, self.T = (self.R_s + self.R_p) / 2, (self.T_s + self.T_p) / 2
        self.A = _clean(1 - self.R - self.T)

    def __repr__(self):
        return f"<{self.R * 100:.4}% reflected, {self.T * 100:.4}% through, {self.A * 100:.4}% absorbed>"


def _clean(x):
    """A number of about size 1 without its last digits, where rounding shows."""
    return _round_to(x, max(abs(x), Num(1)), Num.precision - 5)


def thin_films(before, behind, layers=(), wavelength=None, angle=0):
    """How much light a surface or a stack of thin layers reflects and lets through.

    Parameters
    ----------
    before, behind : number
        The index of refraction in front and behind. The one in front must be real. A metal behind has a
        complex one, n + ik.
    layers : list of tuple, optional
        (index, thickness) for each layer, in the order in which light meets them. Plain numbers are
        thicknesses in m.
    wavelength : str, Quantity or number, optional
        The wavelength in empty space, in m. It is needed only for layers.
    angle : str, Quantity or number, optional
        The angle between the light and the normal, in degrees, from 0 to below 90.

    Returns
    -------
    result
        .R, .T and .A are the parts of ordinary light that are reflected, let through and absorbed.
        .R_s and .T_s are those for light that swings along the surface, .R_p and .T_p those for the
        other polarization, and .r_s, .r_p, .t_s and .t_p the same for the electric field, by
        Fresnel's equations.

    Raises
    ------
    ValueError
        If there are layers but no wavelength, or the angle isn't from 0 to 90 degrees.

    See Also
    --------
    OpticalMaterial : The index of refraction of glasses.
    refract : Where the light goes.
    sound_through_layers : The same for sound.

    Notes
    -----
    The two directions are chosen so that r_s = -r_p at an angle of 0, as in most books. The phase of a
    wave grows with the distance, so that a positive imaginary part of an index means absorption.

    Examples
    --------
    Glass reflects 4%, or a third of that with the usual layer on it:

    >>> thin_films(1, 1.5)
    <4% reflected, 96% through, 0% absorbed>
    >>> thin_films(1, "1.52", [("1.38", "99.6 nm")], "550 nm")
    <1.26% reflected, 98.74% through, 0% absorbed>

    At Brewster's angle only one polarization is reflected:

    >>> glass = thin_films(1, 1.5, angle=Quantity(atan(1.5), "rad"))
    >>> f"{glass.R_s:.4}", f"{glass.R_p:.4f}"
    ('0.1479', '0.0000')
    """
    n0, last = _index(before), Num(behind)
    a = read_angle(angle)
    if not 0 <= a < pi() / 2:
        raise ValueError("the angle must be from 0 to below 90 degrees")
    layers = [(Num(n), to_si(d, "m", "a thickness", low=0)) for n, d in layers]
    if layers and wavelength is None:
        raise ValueError("give the wavelength, because there are layers")
    if not last or any(not n for n, _ in layers):
        raise ValueError("an index of refraction can't be 0")
    k = 2 * pi() / to_si(wavelength, "m", "the wavelength", above=0) if layers else Num(0)
    along = n0 * sin(a)

    def straight(n):
        """n times the cosine of the angle in that layer."""
        root = sqrt(n * n - along * along)
        return -root if imag(root) < 0 or not imag(root) and real(root) < 0 else root
    q0, q = n0 * cos(a), straight(last)
    found = []
    for size in (lambda n, q: q, lambda n, q: n * n / q):
        if any(not straight(n) for n in [last, *(n for n, _ in layers)]):
            raise ValueError("this is exactly the angle where total reflection starts. Change it a little")
        first, end = size(n0, q0), size(last, q)
        r, t = stack(first, [(size(n, straight(n)), k * d * straight(n)) for n, d in layers], end)
        found.append((r, t, real(end) / first * real(t * conjugate(t))))
    (r_s, t_s, T_s), (r_p, t_p, T_p) = found
    # for p these are the parts along the surface; the whole field is longer
    return _Films((r_s, -r_p), (t_s, t_p * cos(a) * last / q), (T_s, T_p))


# ---------------------------------------------------------------------------
# Polarization
# ---------------------------------------------------------------------------

class PolarizedLight:
    """Polarized light, which goes through filters and wave plates.

    Parameters
    ----------
    x, y : number
        The electric field along x and y, complex if one is ahead of the other: its Jones vector. The
        brightness is abs(x)**2 + abs(y)**2.

    See Also
    --------
    thin_films : Reflection polarizes light.
    plane_wave : The whole field of a polarized wave.
    physics_equation : "maluss law" and others.

    Notes
    -----
    ``PolarizedLight.linear(angle)`` and ``PolarizedLight.circular()`` make the usual kinds. Angles are
    from the x axis, in degrees.

    The light comes towards you, and at one place the field is the real part of (x, y) exp(-i omega
    t). In right circular light it then turns clockwise.

    Examples
    --------
    Two crossed filters let nothing through, but with a third one between them some light does:

    >>> light = PolarizedLight.linear(0)
    >>> light.polarizer(90).brightness
    Num('0')
    >>> light.polarizer(45).polarizer(90).brightness
    Num('0.25')

    A quarter wave plate makes circular light:

    >>> PolarizedLight.linear(45).wave_plate(90).ellipse()
    (Quantity('0 deg'), Num('-1'))
    """

    def __init__(self, x, y):
        self.x, self.y = Num(x), Num(y)

    @staticmethod
    def linear(angle=0):
        """Light that swings in one direction, with brightness 1.

        Parameters
        ----------
        angle : str, Quantity or number, optional
            The direction, in degrees from the x axis.

        Returns
        -------
        PolarizedLight
            The light.
        """
        a = read_angle(angle)
        return PolarizedLight(cos(a), sin(a))

    @staticmethod
    def circular(hand="right"):
        """Light whose field turns around, with brightness 1.

        Parameters
        ----------
        hand : {"right", "left"}, optional
            Right turns clockwise if you look towards the lamp.

        Returns
        -------
        PolarizedLight
            The light.
        """
        if hand not in ("right", "left"):
            raise ValueError('the hand is "right" or "left"')
        half = sqrt(Num("0.5"))
        return PolarizedLight(half, -I * half if hand == "right" else I * half)

    def __repr__(self):
        return f"PolarizedLight({self.x}, {self.y})"

    def _through(self, along, across, angle):
        """Multiplies the parts along a direction and across it."""
        a = read_angle(angle)
        c, s = cos(a), sin(a)
        u, v = (self.x * c + self.y * s) * along, (self.y * c - self.x * s) * across
        return PolarizedLight(_clean_parts(u * c - v * s), _clean_parts(u * s + v * c))

    @property
    def brightness(self):
        """abs(x)**2 + abs(y)**2."""
        return _clean(real(self.x * conjugate(self.x) + self.y * conjugate(self.y)))

    def polarizer(self, angle=0):
        """The light behind a polarizing filter.

        Parameters
        ----------
        angle : str, Quantity or number, optional
            The direction that the filter lets through, in degrees.

        Returns
        -------
        PolarizedLight
            What is left.
        """
        return self._through(1, 0, angle)

    def wave_plate(self, delay, angle=0):
        """The light behind a wave plate, which slows one direction down.

        Parameters
        ----------
        delay : str, Quantity or number
            How far the slow direction falls behind, in degrees: 90 for a quarter wave plate and 180
            for a half wave plate.
        angle : str, Quantity or number, optional
            The fast direction, in degrees.

        Returns
        -------
        PolarizedLight
            The light behind it.

        Examples
        --------
        A half wave plate turns the direction to the other side of its own:

        >>> PolarizedLight.linear(0).wave_plate(180, 30).ellipse()[0]
        Quantity('60 deg')
        """
        return self._through(1, exp(I * read_angle(delay)), angle)

    def rotate(self, angle):
        """The light turned by an angle, as sugar water does.

        Parameters
        ----------
        angle : str, Quantity or number
            How far, in degrees and counterclockwise.

        Returns
        -------
        PolarizedLight
            The turned light.
        """
        a = read_angle(angle)
        c, s = cos(a), sin(a)
        return PolarizedLight(self.x * c - self.y * s, self.x * s + self.y * c)

    def stokes(self):
        """The four Stokes parameters.

        Returns
        -------
        Vector
            The brightness; that along x minus that along y; that at 45 degrees minus that at -45
            degrees; and that of right circular light minus that of left.

        Examples
        --------
        >>> PolarizedLight.circular("right").stokes()
        Vector(1, 0, 0, 1)
        """
        cross = conjugate(self.x) * self.y
        x2, y2 = real(self.x * conjugate(self.x)), real(self.y * conjugate(self.y))
        return Vector(*[_clean(p) for p in (x2 + y2, x2 - y2, 2 * real(cross), -2 * imag(cross))])

    def ellipse(self):
        """The ellipse that the tip of the electric field goes around.

        Returns
        -------
        tuple
            The direction of its long axis, as a Quantity from 0 to 180 degrees, and its short axis
            divided by its long one, as a Num: 0 for linear light, 1 for right circular and -1 for
            left circular light.
        """
        s0, s1, s2, s3 = self.stokes()
        if not s0:
            raise ValueError("there is no light")
        turn = atan2(s2, s1) / 2 if s1 or s2 else Num(0)
        shape = tan(asin(max(Num(-1), min(Num(1), s3 / s0))) / 2)
        turn = _clean(degrees(turn + pi() if turn < 0 else turn).value)
        return Quantity(turn, "deg"), _clean(shape)


def _clean_parts(z):
    return Num(_clean(real(z)), _clean(imag(z)))


# ---------------------------------------------------------------------------
# Diffraction
# ---------------------------------------------------------------------------

def _sinc2(x):
    return (sin(x) / x) ** 2 if x else Num(1)


def slit_pattern(wavelength, width, spacing=None, slits=1):
    """The light behind one or more slits, on a screen far away.

    Parameters
    ----------
    wavelength : str, Quantity or number
        The wavelength, in m.
    width : str, Quantity or number
        How wide each slit is, in m. 0 is a very thin one.
    spacing : str, Quantity or number, optional
        From the middle of one slit to that of the next, in m. It is needed for more than one.
    slits : int, optional
        How many slits. A grating has very many.

    Returns
    -------
    function
        The brightness from 0 to 1, a function of the angle in degrees.

    Raises
    ------
    ValueError
        If a length is negative, or the spacing is missing or below the width.

    See Also
    --------
    airy_pattern : A round hole.
    fresnel_pattern : A screen that is near.

    Examples
    --------
    Two slits. The first dark line is where the ways differ by half a wavelength:

    >>> light = slit_pattern("500 nm", "0", "10 um", 2)
    >>> dark = Quantity(asin(Num("0.025")), "rad").to("deg").value
    >>> f"{light(0)} {light(dark):.5f} {light(1):.4f}"
    '1 0.00000 0.2085'
    """
    w, n = to_si(wavelength, "m", "the wavelength", above=0), whole(slits, "slits", 1)
    a = to_si(width, "m", "the width", low=0)
    if n > 1 and spacing is None:
        raise ValueError("give the spacing of the slits")
    d = to_si(spacing, "m", "the spacing", low=a) if n > 1 else Num(0)

    def brightness(angle):
        s = pi() * sin(read_angle(angle)) / w
        one = _sinc2(a * s)
        if n == 1:
            return one
        below = sin(d * s)
        if abs(below) < Num(10) ** (10 - Num.precision):
            return one
        return one * (sin(n * d * s) / (n * below)) ** 2
    return brightness


def airy_pattern(wavelength, diameter):
    """The light behind a round hole or a lens, on a screen far away.

    Parameters
    ----------
    wavelength : str, Quantity or number
        The wavelength, in m.
    diameter : str, Quantity or number
        The diameter of the hole, in m.

    Returns
    -------
    function
        The brightness from 0 to 1, a function of the angle in degrees.

    See Also
    --------
    slit_pattern : Slits.

    Examples
    --------
    >>> star = airy_pattern("550 nm", "10 cm")
    >>> edge = Quantity("1.21967") * Quantity("550 nm") / Quantity("10 cm")     # the first dark ring
    >>> f"{star(0)} {star(Quantity(edge/2, 'rad')):.4f} {star(Quantity(edge, 'rad')):.4f}"
    '1 0.3675 0.0000'
    """
    w, d = to_si(wavelength, "m", "the wavelength", above=0), to_si(diameter, "m", "the diameter", above=0)

    def brightness(angle):
        x = pi() * d * sin(read_angle(angle)) / w
        return (2 * besselj(1, x) / x) ** 2 if x else Num(1)
    return brightness


def fresnel_pattern(wavelength, distance, left=None, right=None):
    """The light behind an edge or a wide slit, on a screen that is near.

    Parameters
    ----------
    wavelength : str, Quantity or number
        The wavelength, in m.
    distance : str, Quantity or number
        How far the screen is behind the edge, in m.
    left, right : str, Quantity or number, optional
        Where the opening starts and ends, in m. Leave one out for a single edge, and light goes past
        everywhere on that side.

    Returns
    -------
    function
        The brightness, a function of the place on the screen in m. It is 1 without any edges.

    Raises
    ------
    ValueError
        If there is no edge, or left isn't below right.

    See Also
    --------
    slit_pattern : A screen far away.
    fresnelc, fresnels : The integrals that this uses.

    Examples
    --------
    Right behind the edge of a wall there is a quarter of the light, and next to it more than without a
    wall:

    >>> light = fresnel_pattern("600 nm", "1 m", left=0)
    >>> [f"{light(x):.4}" for x in (0, "0.67 mm", "-1 mm")]
    ['0.25', '1.37', '0.01465']
    """
    scale = sqrt(2 / (to_si(wavelength, "m", "the wavelength", above=0)
                      * to_si(distance, "m", "the distance", above=0)))
    ends = [None if x is None else to_si(x, "m", "an edge") for x in (left, right)]
    if ends == [None, None]:
        raise ValueError("give at least one edge")
    if None not in ends and ends[0] >= ends[1]:
        raise ValueError("left must be below right")

    def brightness(x):
        x, half = to_si(x, "m", "the place"), Num("0.5")
        (c1, s1), (c2, s2) = (
            (side * half, side * half) if end is None else
            (fresnelc((end - x) * scale), fresnels((end - x) * scale)) for end, side in zip(ends, (-1, 1)))
        return ((c2 - c1) ** 2 + (s2 - s1) ** 2) / 2
    return brightness


# ---------------------------------------------------------------------------
# Laser beams
# ---------------------------------------------------------------------------

class GaussianBeam:
    """The beam of a laser, brightest in the middle.

    Parameters
    ----------
    wavelength : str, Quantity or number
        The wavelength in empty space, in m.
    waist : str, Quantity or number
        The radius where the beam is thinnest, in m. There the light is 1/e**2 as bright as in the
        middle.
    place : str, Quantity or number, optional
        Where along the beam that is, in m.
    index : number, optional
        The index of refraction of what it goes through.

    Raises
    ------
    ValueError
        If the wavelength or the waist isn't more than 0.

    See Also
    --------
    OpticalSystem : Lenses for the beam.
    plane_wave : A wave that is the same everywhere across.

    Notes
    -----
    .waist, .place, .rayleigh_range and .divergence are Quantities. Within the Rayleigh range the beam
    stays thin, and the divergence is half the angle at which it opens far away.

    Examples
    --------
    A laser pointer, and its spot 100 m away:

    >>> laser = GaussianBeam("633 nm", "0.5 mm")
    >>> f"{laser.radius('100 m').to('cm'):.3}"
    '4.03 cm'
    >>> f"{laser.rayleigh_range:.4}", f"{laser.divergence.to('mrad'):.3}"
    ('1.241 m', '0.403 mrad')

    A lens makes a tiny spot from it:

    >>> spot = laser.through(OpticalSystem().lens("5 cm"))
    >>> f"{spot.waist.to('um'):.4}", f"{spot.place.to('cm'):.4}"
    ('20.13 um', '4.992 cm')
    """

    def __init__(self, wavelength, waist, place=0, index=1):
        self._w, self._w0 = to_si(wavelength, "m", "the wavelength", above=0), to_si(waist, "m", "the waist", above=0)
        self._z0, self.index = to_si(place, "m", "the place"), _index(index)
        self._zr = pi() * self._w0 ** 2 * self.index / self._w

    def __repr__(self):
        return f"<laser beam with a waist of {self._w0:.6} m at {self._z0:.6} m>"

    @property
    def waist(self):
        """The radius where the beam is thinnest."""
        return Quantity(self._w0, "m")

    @property
    def place(self):
        """Where the beam is thinnest."""
        return Quantity(self._z0, "m")

    @property
    def rayleigh_range(self):
        """How far from the waist the beam has twice the area."""
        return Quantity(self._zr, "m")

    @property
    def divergence(self):
        """The angle between the axis and the edge of the beam, far away."""
        return degrees(atan(self._w0 / self._zr))

    def radius(self, z):
        """The radius of the beam at a place.

        Parameters
        ----------
        z : str, Quantity or number
            The place along the beam, in m.

        Returns
        -------
        Quantity
            Where the light is 1/e**2 as bright as in the middle, in m.
        """
        z = to_si(z, "m", "the place") - self._z0
        return Quantity(self._w0 * sqrt(1 + (z / self._zr) ** 2), "m")

    def curvature(self, z):
        """The radius of the wavefronts at a place.

        Parameters
        ----------
        z : str, Quantity or number
            The place along the beam, in m.

        Returns
        -------
        Quantity or inf
            The radius, in m: inf at the waist, and negative in front of it.
        """
        z = to_si(z, "m", "the place") - self._z0
        return Quantity(z + self._zr ** 2 / z, "m") if z else inf

    def intensity(self, power=1):
        """How bright the beam is everywhere.

        Parameters
        ----------
        power : str, Quantity or number, optional
            The power of the whole beam, in W.

        Returns
        -------
        function
            The intensity in W/m^2, a function of the distance r from the axis and the place z, in m.

        Examples
        --------
        >>> bright = GaussianBeam("633 nm", "0.5 mm").intensity("1 mW")
        >>> f"{bright(0, 0):.4} {bright(0.0005, 0):.4}"
        '2546 344.6'
        """
        power, w0, z0, zr = to_si(power, "W", "the power"), self._w0, self._z0, self._zr

        def intensity(r, z):
            w2 = w0 ** 2 * (1 + ((z - z0) / zr) ** 2)
            return 2 * power / (pi() * w2) * exp(-2 * r ** 2 / w2)
        return intensity

    def through(self, system):
        """The beam behind lenses and mirrors.

        Parameters
        ----------
        system : OpticalSystem
            What it goes through. It starts at z = 0 of this beam.

        Returns
        -------
        GaussianBeam
            The new beam. Its z = 0 is the end of the system.

        Raises
        ------
        ValueError
            If the system starts in another material than that of the beam.
        """
        if system._start != self.index:
            raise ValueError("the system starts in another material than that of the beam")
        (a, b), (c, d) = system.matrix[0], system.matrix[1]
        q = Num(-self._z0, self._zr)
        q = (a * q + b) / (c * q + d)
        n = system.index
        return GaussianBeam(self._w, sqrt(imag(q) * self._w / (pi() * n)), -real(q), n)
