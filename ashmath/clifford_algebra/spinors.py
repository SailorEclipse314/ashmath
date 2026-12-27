"""Spinors: the states of particles with spin 1/2, at rest and in motion."""

from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.vector import Vector
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.row_reduction import _guarded
from .gamma_matrices import _from_dirac, _square_signs, chirality_matrix, gamma_matrices, pauli_matrices
from .geometric_numbers import CliffordAlgebra

__all__ = ["spinor_from_direction", "direction_of_spinor", "slash", "dirac_spinor", "spin_matrix", "spinor_bilinears"]


def _numbers(v, n, what):
    v = [Num(c) for c in v]
    if len(v) != n:
        raise ValueError(f"{what} needs {n} numbers")
    return v


@_guarded()
def spinor_from_direction(direction):
    """The state of a spin 1/2 that points in a direction.

    Parameters
    ----------
    direction : Vector or list
        Three real numbers. Their length doesn't matter.

    Returns
    -------
    Vector
        Two numbers a and b, where ``|a|**2`` is the chance to find the spin up along z, and ``|b|**2`` that for down.

    Raises
    ------
    ValueError
        If it isn't three real numbers, or all are 0.

    See Also
    --------
    direction_of_spinor : The opposite.
    rotation_from_su2 : How a matrix that acts on spinors turns space.
    PolarizedLight : Light has two numbers like these too.

    Notes
    -----
    The spinor is only fixed up to a number of size 1. Here the first part is real and not negative.

    Examples
    --------
    >>> spinor_from_direction([0, 0, 1]), spinor_from_direction([0, 0, -1])
    (Vector(1, 0), Vector(0, 1))
    >>> spinor_from_direction([24, 0, -7])
    Vector(0.6, 0.8)
    """
    x, y, z = _numbers(direction, 3, "a direction")
    size = sqrt(x * x + y * y + z * z)
    if not size or not size.is_real() or not all(c.is_real() for c in (x, y, z)):
        raise ValueError("this needs three real numbers that aren't all 0")
    if not x and not y:
        return Vector(1, 0) if z > 0 else Vector(0, 1)
    if z >= 0:
        a = sqrt((size + z) / (2 * size))
        return Vector(a, (x + I * y) / (2 * size * a))
    b = sqrt((size - z) / (2 * size))                         # the same, without losing digits near the south pole
    flat = sqrt(x * x + y * y)
    return Vector(flat / (2 * size * b), b * (x + I * y) / flat)


@_guarded()
def direction_of_spinor(spinor):
    """Where the spin of a two-part spinor points.

    Parameters
    ----------
    spinor : Vector or list
        Two complex numbers a and b.

    Returns
    -------
    Vector
        The three numbers s.H @ sigma @ s with the `pauli_matrices`. Their length is ``|a|**2 + |b|**2``.

    See Also
    --------
    spinor_from_direction : The opposite.

    Notes
    -----
    All spinors c*(a, b) with a number c of size 1 point the same way. They are a circle on the sphere in four dimensions, and any two of these circles are
    linked: this map is Hopf's fibration. See the gallery.

    Examples
    --------
    >>> direction_of_spinor([1, I])
    Vector(0, 2, 0)
    """
    a, b = _numbers(spinor, 2, "a spinor")
    both = a.conjugate() * b
    return Vector(2 * both.real, 2 * both.imag, abs(a) ** 2 - abs(b) ** 2)


def _four(v):
    from ..relativity.four_vectors import FourVector
    if isinstance(v, FourVector):
        if v._unit:
            raise ValueError("this needs plain numbers. Divide by a unit first")
        v = [v[i] for i in range(4)]
    return v


def slash(v, gammas=None):
    """The matrix of a vector: the sum of its parts times gamma matrices.

    Parameters
    ----------
    v : FourVector, Vector or list
        The vector, with an upper index, like t, x, y, z or E, px, py, pz.
    gammas : list of Matrix, optional
        The gamma matrices with an upper index. Without it they are those of spacetime, `gamma_matrices` ().

    Returns
    -------
    Matrix
        v^m g_m, where the index of g goes down with the metric: g_m is g^m times its square. ``slash(v) @ slash(v)`` is the square of the length of v, for spacetime
        t^2 - x^2 - y^2 - z^2.

    Raises
    ------
    ValueError
        If the numbers of parts and matrices are different.

    See Also
    --------
    gamma_matrices : The matrices.
    CliffordAlgebra.vector : The same without matrices.

    Examples
    --------
    >>> p = slash([5, 0, 0, 3])
    >>> p @ p == 16 * Matrix.identity(4)
    True
    """
    gammas, signs = _square_signs(gamma_matrices() if gammas is None else gammas)
    v = _numbers(_four(v), len(gammas), "this vector")
    total = Matrix.zeros(gammas[0].shape[0])
    for c, g, s in zip(v, gammas, signs):
        total = total + g * (c * s)
    return total


@_guarded()
def dirac_spinor(momentum, spin=(0, 0, 1), antiparticle=False, basis="dirac"):
    """The spinor of a free electron, or of another particle with spin 1/2, that moves.

    Parameters
    ----------
    momentum : FourVector or list
        Its energy and momentum E, px, py, pz, in units with c = 1. The mass is the root of E^2 - p^2.
    spin : Vector or list, optional
        Where the spin points for someone who moves along, as three numbers.
    antiparticle : bool, optional
        Is it a positron?
    basis : {"dirac", "weyl", "majorana"}, optional
        Which `gamma_matrices` it is for.

    Returns
    -------
    Vector
        The four numbers u with slash(p) u = m u, or for an antiparticle v with slash(p) v = -m v. Their size is such that u.H g0 u = 2 m and u.H u = 2 E.

    Raises
    ------
    ValueError
        If the energy isn't positive, or too small for this momentum.

    See Also
    --------
    slash : The matrix in the Dirac equation.
    spinor_bilinears : Its current and spin.

    Examples
    --------
    At rest, with mass 1/2:

    >>> dirac_spinor(["0.5", 0, 0, 0])
    Vector(1, 0, 0, 0)
    >>> p = [5, 0, 0, 3]
    >>> u = dirac_spinor(p)
    >>> u
    Vector(3, 0, 1, 0)
    >>> slash(p) @ u == 4*u
    True
    """
    E, x, y, z = _numbers(_four(momentum), 4, "a momentum")
    square = E * E - x * x - y * y - z * z
    if not all(c.is_real() for c in (E, x, y, z)) or E <= 0 or square < -E * E * Num(10) ** (25 - Num.precision):
        raise ValueError("this needs a positive energy that isn't below the size of the momentum")
    if basis not in ("dirac", "weyl", "majorana"):
        raise ValueError("the basis must be 'dirac', 'weyl' or 'majorana'")
    m = sqrt(square) if square > E * E * Num(10) ** (25 - Num.precision) else Num(0)
    # an antiparticle is a hole in the opposite state
    chi = spinor_from_direction([-Num(c) for c in spin] if antiparticle else spin)
    a, b = chi
    along = Vector(z * a + (x - I * y) * b, (x + I * y) * a - z * b)
    big, size = sqrt(E + m), sqrt(E + m)
    first, second = [c * big for c in chi], [c / size for c in along]
    out = Vector(second + first) if antiparticle else Vector(first + second)
    if basis != "dirac":
        out = _from_dirac(basis) @ out / sqrt(Num(2))
    return out


def spin_matrix(L, gammas=None):
    """What a rotation or a Lorentz transformation does to spinors.

    Parameters
    ----------
    L : LorentzTransformation, Matrix or list
        The matrix that takes a vector v to L v, with a row for each gamma matrix.
    gammas : list of Matrix, optional
        The gamma matrices. Without it they are those of spacetime, `gamma_matrices` ().

    Returns
    -------
    Matrix
        The S with ``S @ slash(v) @ inverse(S) == slash(L @ v)``. -S does the same. If L is a mirror, as for swapping left and right, slash(L v) can be minus that.

    Raises
    ------
    ValueError
        If L doesn't keep the squares of vectors.

    See Also
    --------
    CliffordAlgebra.rotor_from_matrix : The same without matrices.
    sl2_from_lorentz : For spinors with two parts.

    Examples
    --------
    A full turn changes the sign of an electron, so half a turn has the square -1:

    >>> S = spin_matrix([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    >>> S @ S == -Matrix.identity(4)
    True

    A boost takes an electron at rest to a moving one:

    >>> S = spin_matrix(lorentz_boost([0, 0, "-0.6"]))
    >>> S @ dirac_spinor([4, 0, 0, 0]) == dirac_spinor([5, 0, 0, 3])
    True
    """
    from ..relativity.lorentz import LorentzTransformation
    gammas, signs = _square_signs(gamma_matrices() if gammas is None else gammas)
    M = L.matrix if isinstance(L, LorentzTransformation) else _matrix_of(L)
    lower = [g * s for g, s in zip(gammas, signs)]

    @_guarded()
    def work():
        R = CliffordAlgebra.with_squares(signs).rotor_from_matrix(M)
        total = Matrix.zeros(gammas[0].shape[0])
        for s, c in R._parts.items():
            term = Matrix.identity(gammas[0].shape[0])
            for i in R.algebra._order(s):
                term = term @ lower[i]
            total = total + term * c
        return total
    return work()


def spinor_bilinears(psi, basis="dirac"):
    """The numbers and vectors that you can make from two copies of a Dirac spinor.

    Parameters
    ----------
    psi : Vector or list
        Its four parts.
    basis : {"dirac", "weyl", "majorana"}, optional
        Which `gamma_matrices` it is for.

    Returns
    -------
    dict
        "scalar" and "pseudoscalar" are numbers, "vector" and "axial vector" have four parts with an upper index, and "tensor" is a 4 x 4 Matrix. They are
        psi.H g0 M psi, where M is 1, i g5, g^m, g^m g5 and i/2 [g^m, g^n].

    See Also
    --------
    dirac_spinor : The spinor of a particle.
    spin_matrix : When it changes the spinor, these change like vectors and tensors.

    Notes
    -----
    The first part of "vector" is the density of the particle, and the others the current. For a spinor from `dirac_spinor` it is two times the momentum, and the axial vector
    2 m times the direction of the spin.

    Examples
    --------
    >>> found = spinor_bilinears(dirac_spinor([5, 0, 0, 3]))
    >>> found["scalar"], found["vector"], found["axial vector"]
    (Num('8'), Vector(10, 0, 0, 6), Vector(6, 0, 0, 10))
    """
    psi = Vector(_numbers(psi, 4, "a Dirac spinor"))
    if basis not in ("dirac", "weyl", "majorana"):
        raise ValueError("the basis must be 'dirac', 'weyl' or 'majorana'")
    g = gamma_matrices(1, 3, basis)
    five = chirality_matrix(g)

    @_guarded()
    def work():
        def between(M):
            image = g[0] @ M @ psi
            return sum((a.conjugate() * b for a, b in zip(psi, image)), Num(0)).real
        one = Matrix.identity(4)
        return [between(one), between(five * I), Vector([between(M) for M in g]), Vector([between(M @ five) for M in g]),
                Matrix([[between(M @ N * I) if i != j else 0 for j, N in enumerate(g)] for i, M in enumerate(g)])]
    return dict(zip(["scalar", "pseudoscalar", "vector", "axial vector", "tensor"], work()))
