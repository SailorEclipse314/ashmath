"""Fourier analysis where there is no line to go along: on finite groups and on the sphere."""

from ..calculus.quadrature import gauss_rule
from ..core.functions import acos, pi
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..special.orthogonal import spherharm
from ..transforms.fft import _roots, _transform
from ..transforms.half_line import _digits_wanted, _working

__all__ = ["group_fourier_series", "GroupFourierSeries", "spherical_harmonic_series", "SphericalHarmonicSeries"]


# ---------------------------------------------------------------------------
# On a finite group the irreducible characters take the place of the waves.
# The part of f that belongs to chi is chi(1)/|G| times the convolution of f
# with chi. The parts are orthogonal and add up to f, for every group, and one
# doesn't need the matrices of the representation for them.
# ---------------------------------------------------------------------------

class GroupFourierSeries:
    """A function on a finite group as a sum of one part for each irreducible character.

    This is what group_fourier_series returns.

    See Also
    --------
    group_fourier_series : How to get one.

    Notes
    -----
    .characters are the characters. ``S.part(i)`` is the part of the function for S.characters[i], as a dict.

    Examples
    --------
    >>> G = cyclic_group(4)
    >>> S = group_fourier_series(dict(zip(G, [1, 2, 3, 4])), G)
    >>> S
    <GroupFourierSeries: 4 parts on a group of order 4>
    >>> S.coefficients()
    [Num('2.5'), Num('-0.5 + 0.5i'), Num('-0.5 - 0.5i'), Num('-0.5')]
    >>> S.energies()
    [Num('6.25'), Num('0.5'), Num('0.5'), Num('0.25')]
    """

    def __init__(self, group, numbers):
        self.group, self._numbers = group, numbers
        self.characters = list(group.character_table())
        self._parts = {}

    def coefficients(self):
        """The averages of f(x)*conjugate(chi(x)) for each character chi. On an abelian group f is the
        sum of these numbers times the characters. On others only if f is the same for conjugate elements."""
        out = []
        for chi in self.characters:
            total = sum((v * chi(x).conjugate() for x, v in zip(self.group, self._numbers)), Num(0))
            out.append(self._tidy(total / len(self._numbers)))
        return out

    def _tidy(self, v):
        size = max(abs(x) for x in self._numbers)
        return _round_to(v, size, Num.precision - 2)

    def part(self, i):
        """The part of the function for the character number i: {element: number}."""
        if i not in self._parts:
            G, chi = self.group, self.characters[i]
            n, of = len(self._numbers), G._classes()[1]
            values, inverse = chi.values, [G._inverse(h) for h in range(len(self._numbers))]
            used = [h for h in range(n) if self._numbers[h]]
            self._parts[i] = {x: self._tidy(sum((self._numbers[h] * values[of[G._product(inverse[h], g)]] for h in used),
                                                Num(0)) * chi.degree / n) for g, x in enumerate(G)}
        return dict(self._parts[i])

    def energies(self):
        """The average of abs(part)**2 for each character. Together they are the average of abs(f)**2."""
        return [sum((abs(v) ** 2 for v in self.part(i).values()), Num(0)) / len(self._numbers)
                for i in range(len(self.characters))]

    def __call__(self, x, keep=None):
        """The sum of the parts at the element x, which is f(x). With keep, only of these parts."""
        return self._tidy(sum((self.part(i)[x] for i in (range(len(self.characters)) if keep is None else keep)), Num(0)))

    def __repr__(self):
        return f"<GroupFourierSeries: {len(self.characters)} parts on a group of order {len(self._numbers)}>"


def group_fourier_series(f, G):
    """Splits a function on a finite group into one part for each irreducible character.

    Parameters
    ----------
    f : function or dict
        A number for each element of the group. Elements that a dict doesn't have get 0.
    G : Group
        The group, abelian or not.

    Returns
    -------
    GroupFourierSeries
        With .part(i), .coefficients() and .energies().

    Raises
    ------
    TypeError
        If G isn't a group.
    ValueError
        If f has something that isn't in the group.

    See Also
    --------
    fft : The cyclic group, but faster.
    walsh_hadamard_transform : The group with x*x = 1 for all x, but faster.
    CharacterTable : The characters.

    Notes
    -----
    On a cyclic group the characters are the waves ``e**(2 pi i j k/n)``, and this is the discrete Fourier transform. The
    parts are always orthogonal and add up to f.

    Examples
    --------
    How do people order three things? The part of the first character is the average, the second shows if even
    orders are liked more than odd ones, and the third what each place says about each thing:

    >>> G = symmetric_group(3)
    >>> votes = dict(zip(G, [10, 4, 7, 1, 5, 3]))
    >>> S = group_fourier_series(votes, G)
    >>> [round(v, 6) for v in S.energies()]
    [Num('25'), Num('0'), Num('8.333333')]
    >>> x = G.elements()[2]
    >>> votes[x], round(S(x), 40)
    (7, Num('7'))
    """
    if not hasattr(G, "character_table"):
        raise TypeError("group_fourier_series needs a group")
    if callable(f):
        numbers = [Num(f(x)) for x in G]
    else:
        if any(x not in G for x in f):
            raise ValueError("f has an element that isn't in the group")
        numbers = [Num(f.get(x, 0)) for x in G]
    return GroupFourierSeries(G, numbers)


# ---- The sphere ----

class SphericalHarmonicSeries:
    """A function on the sphere as a sum of spherical harmonics. This is what spherical_harmonic_series returns.

    See Also
    --------
    spherical_harmonic_series : How to get one.

    Notes
    -----
    ``S(theta, phi)`` is the value of the sum, where theta is the angle from the z axis.

    Examples
    --------
    >>> S = spherical_harmonic_series(lambda theta, phi: cos(theta)**2, 2)
    >>> S
    <SphericalHarmonicSeries up to degree 2>
    >>> S.c(0, 0), 2*sqrt(pi())/3
    (Num('1.18163590060368'), Num('1.1816359006036773515321116555607634551983663040816'))
    >>> S(pi()/3, 1)
    Num('0.25')
    """

    def __init__(self, found, degree, precision):
        self._found, self.degree, self._digits = found, degree, precision

    def c(self, l, m):
        """The number in front of spherharm(l, m, theta, phi). It's 0 above the degree of the series."""
        l, m = _whole_number(l, "l"), _whole_number(m, "m")
        if abs(m) > l:
            raise ValueError("m must be from -l to l")
        return self._found.get((l, m), Num(0))

    def power(self, l):
        """The sum of abs(c(l, m))**2 over m. It stays the same when the sphere is turned."""
        return sum((abs(self.c(l, m)) ** 2 for m in range(-l, l + 1)), Num(0))

    def __call__(self, theta, phi, degree=None):
        """The sum at a place, up to this degree."""
        most = self.degree if degree is None else degree
        terms = [c * spherharm(l, m, theta, phi) for (l, m), c in self._found.items() if l <= most and c]
        return _round_to(sum(terms, Num(0)), max([abs(v) for v in terms], default=Num(0)), self._digits - 1)

    def __repr__(self):
        return f"<SphericalHarmonicSeries up to degree {self.degree}>"


def spherical_harmonic_series(f, degree, precision=None):
    """A function on the sphere as a sum of spherical harmonics, the waves of the sphere.

    Parameters
    ----------
    f : function
        A smooth function of theta, the angle from the z axis, and phi, the angle around it.
    degree : int
        The highest degree l. There are (l + 1)**2 numbers up to l.
    precision : int, optional
        How many digits you want. 15 if left out.

    Returns
    -------
    SphericalHarmonicSeries
        Call it, or ask for its numbers c(l, m) and the .power(l) of each degree.

    Raises
    ------
    ValueError
        If degree is negative.
    ArithmeticError
        If f isn't smooth enough to get that many digits.

    See Also
    --------
    spherharm : The functions.
    fourier_series : On a circle.
    gauss_rule : How it's integrated from pole to pole.

    Notes
    -----
    c(l, m) is the integral of f times the conjugate of Y_l^m over the sphere.

    Examples
    --------
    A gravity field, a map of the earth, or here a wind that blows along x:

    >>> S = spherical_harmonic_series(lambda theta, phi: sin(theta)*cos(phi), 3)
    >>> [round(S.power(l), 12) for l in range(4)]
    [Num('0'), Num('4.188790204786'), Num('0'), Num('0')]
    """
    L, digits = _whole_number(degree, "degree"), _digits_wanted(precision)
    if L < 0:
        raise ValueError("degree must be 0 or more")
    before, n = None, L + 6
    with _working(digits // 2 + 3):                        # about digits + 20
        while n <= max(100, 3 * L):
            now, size = _on_grid(f, L, n)
            if before is not None and all(abs(now[k] - before[k]) <= size * Num(10) ** -(digits + 1) for k in now):
                return SphericalHarmonicSeries({k: _round_to(v, size, digits) for k, v in now.items()}, L, digits)
            before, n = now, n * 3 // 2
    raise ArithmeticError(f"couldn't get {digits} digits. Does f jump or have a corner somewhere?")


def _on_grid(f, L, n):
    """({(l, m): number}, size of f) with n places from pole to pole and 2n around."""
    found = {(l, m): Num(0) for l in range(L + 1) for m in range(-l, l + 1)}
    size, roots, step = Num(0), _roots(2 * n), pi() / n
    for x, w in zip(*gauss_rule("legendre", n)):
        theta = acos(x)
        row = [Num(f(theta, k * step)) for k in range(2 * n)]
        size = max([size] + [abs(v) for v in row])
        waves = _transform(row, roots)
        for l, m in found:                                 # Y_l^m = Y_l^m(theta, 0) e**(i m phi)
            if m >= 0:
                y = spherharm(l, m, theta, 0).real * w * step
                found[l, m] += waves[m] * y
                if m:
                    found[l, -m] += waves[-m] * y * (-1) ** m
    return found, size
