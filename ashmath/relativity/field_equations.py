"""Energy and momentum of matter and fields in curved spacetime, and Einstein's field equations."""

from ..core.expressions import _var_names
from ..core.functions import pi
from ..core.vector import _is_function
from ..tensors.fields import TensorField
from ..tensors.metric import Metric
from ..tensors.tensor import einsum
from .spacetime import _as_function, _joined_parts, Spacetime

__all__ = ["einstein_field_equations", "perfect_fluid", "electromagnetic_tensor", "maxwell_residual",
           "electromagnetic_energy_momentum", "scalar_field_energy_momentum"]


def _metric(g):
    if not isinstance(g, Metric):
        raise TypeError("this needs a Spacetime or a Metric first")
    return g


def _parts(values, g, what):
    """A list of functions, numbers and names as a field with one index."""
    if isinstance(values, TensorField):
        if values.rank != 1:
            raise ValueError(f"{what} has one index")
        return values
    if _is_function(values):
        return TensorField(values)
    values = list(values)
    if len(values) != g.dimension:
        raise ValueError(f"{what} needs {g.dimension} parts, one for each of {', '.join(g.coordinates)}")
    return _joined_parts([_as_function(v, g.coordinates) for v in values], g.coordinates)


def _down(field):
    return TensorField._make(field.dimension, field.names, "d", field._ring, field._parts)


def _times(g, f):
    """The metric times a function."""
    return g.tensor() * _as_function(f, g.coordinates)


def einstein_field_equations(metric, energy_momentum=None, cosmological_constant=0):
    """What is left of Einstein's field equations: G + Lambda*g - 8*pi*T, which is 0 if they hold.

    Parameters
    ----------
    metric : Spacetime or Metric
        The spacetime.
    energy_momentum : TensorField, optional
        The energy-momentum tensor T of all that is in it, with both indices down. Without it, there is nothing.
    cosmological_constant : number, str or function, optional
        Lambda. A name keeps it as a constant.

    Returns
    -------
    TensorField
        The equations, one for each pair of coordinates. .is_zero() says if they all hold, and .nonzero() lists
        those that are left, such as equations for an UnknownFunction in the metric.

    Raises
    ------
    ValueError
        If T doesn't have two indices.

    See Also
    --------
    Spacetime.energy_momentum : The matter that a spacetime needs.
    perfect_fluid, electromagnetic_energy_momentum : Energy-momentum tensors.

    Notes
    -----
    Units are geometric ones, where c = G = 1. In ordinary units 8*pi is 8*pi*G/c**4.

    Examples
    --------
    A charged black hole and its electric field:

    >>> hole = reissner_nordstrom_spacetime()
    >>> T = electromagnetic_energy_momentum(hole, [lambda t, r, theta, phi, Q: -Q/r, 0, 0, 0])
    >>> einstein_field_equations(hole, T).is_zero()
    True

    Friedmann's equation, for a flat universe with the density rho:

    >>> U = friedmann_spacetime(k=0)
    >>> rho, p = UnknownFunction("rho", "t"), UnknownFunction("p", "t")
    >>> T = perfect_fluid(U, lambda t, r, theta, phi: rho(t), lambda t, r, theta, phi: p(t))
    >>> einstein_field_equations(U, T)["t", "t"]
    lambda t, r, theta, phi: -(8*pi()*a(t)**2*rho(t) - 3*derivative(a)(t)**2)/a(t)**2
    """
    G = Spacetime._left_side(_metric(metric), cosmological_constant)
    if energy_momentum is None:
        return G
    T = energy_momentum.tensor() if isinstance(energy_momentum, Metric) else energy_momentum
    if not isinstance(T, TensorField) or T.rank != 2:
        raise ValueError("the energy-momentum tensor is a TensorField with two indices")
    for place in (0, 1):
        if T.positions[place] == "u":
            T = metric.lower_index(T, place)
    eight = lambda *x: 8 * pi()
    eight._names = list(metric.coordinates)
    return G - T * eight


def perfect_fluid(metric, density, pressure=0, velocity=None):
    """The energy-momentum tensor of a fluid without friction: (rho + p)*u*u + p*g.

    Parameters
    ----------
    metric : Spacetime or Metric
        The spacetime.
    density : number, str or function
        The energy per volume rho, for someone who moves with the fluid. A function takes all coordinates, then
        maybe constants. A name is a constant.
    pressure : number, str or function, optional
        The pressure p. Without it, the fluid is dust.
    velocity : list, function or TensorField, optional
        The four-velocity u, with the index up. Without it, the fluid is at rest in these coordinates.

    Returns
    -------
    TensorField
        The tensor, with both indices down.

    Raises
    ------
    ValueError
        If the fluid can't be at rest because g[t, t] is 0, or a list has the wrong length.

    See Also
    --------
    einstein_field_equations : What the fluid does to spacetime.
    RelativisticStar : A ball of fluid.

    Notes
    -----
    Its conservation, metric.divergence(T).is_zero(), gives the equations of motion of the fluid. A
    cosmological constant is a fluid with p = -rho.

    Examples
    --------
    >>> T = perfect_fluid(minkowski_spacetime(), "rho", "p")
    >>> T
    lambda t, x, y, z, rho, p: Tensor([[rho, 0, 0, 0], [0, p, 0, 0], [0, 0, p, 0], [0, 0, 0, p]])

    How dust thins out in a universe that expands, rho' = -3*a'/a*rho:

    >>> rho = UnknownFunction("rho", "t")
    >>> U = friedmann_spacetime(0)
    >>> U.divergence(perfect_fluid(U, lambda t, r, theta, phi: rho(t)))[0]
    lambda t, r, theta, phi: -(a(t)*derivative(rho)(t) + 3*rho(t)*derivative(a)(t))/a(t)
    """
    g = _metric(metric)
    if velocity is None:
        first = g._g._parts.get((0, 0))
        if not first:
            raise ValueError("nothing can be at rest in these coordinates, so give the velocity")
        # at rest, u[a]*u[b] is g[a, 0]*g[b, 0]/-g[0, 0], without a root
        row = {a: g._g._parts[a, 0] for a in range(g.dimension) if (a, 0) in g._g._parts}
        uu = TensorField._make(g.dimension, g.names, "dd", g._g._ring,
                               {(a, b): -(p * q / first) for a, p in row.items() for b, q in row.items()})
    else:
        u = _parts(velocity, g, "the velocity")
        u = g.lower_index(u) if u.positions == "u" else u
        uu = einsum("a,b->ab", u, u)
    rho, p = _as_function(density, g.coordinates), _as_function(pressure, g.coordinates)
    return uu * rho + (uu + g.tensor()) * p


def electromagnetic_tensor(metric, potential):
    """The electromagnetic field F from its four-potential A: F[a, b] = dA[b]/dx[a] - dA[a]/dx[b].

    Parameters
    ----------
    metric : Spacetime or Metric
        The spacetime.
    potential : list, function or TensorField
        A with its index down: minus the voltage, and then the vector potential.

    Returns
    -------
    TensorField
        F, with both indices down.

    Raises
    ------
    ValueError
        If a list has the wrong length.

    See Also
    --------
    maxwell_residual : Checks Maxwell's equations.
    electromagnetic_energy_momentum : Its energy.
    ElectromagneticField : Fields in flat space, with units.

    Examples
    --------
    An electric field along x. F[x, t] is the field:

    >>> F = electromagnetic_tensor(minkowski_spacetime(), [lambda t, x, y, z, E: E*x, 0, 0, 0])
    >>> F.nonzero()
    {(0, 1): lambda t, x, y, z, E: -E, (1, 0): lambda t, x, y, z, E: E}
    """
    g = _metric(metric)
    A = _parts(potential, g, "the potential")
    slope = g.covariant_derivative(_down(A))               # [a, b] is the derivative of A[a] by b
    return slope.transpose(1, 0) - slope


def _field(g, F):
    if isinstance(F, TensorField) and F.rank == 2:
        if F.positions != "dd" or not (F + F.transpose(1, 0)).is_zero():
            raise ValueError("the field F needs both indices down, and F[a, b] = -F[b, a]")
        return F
    return electromagnetic_tensor(g, F)


def maxwell_residual(metric, field):
    """What is left of Maxwell's equations without charges: the divergence of F, which is 0 if they hold.

    Parameters
    ----------
    metric : Spacetime or Metric
        The spacetime.
    field : list, function or TensorField
        The four-potential, or the field F with both indices down.

    Returns
    -------
    TensorField
        The divergence of F[a, b] by its second index, with the first one up. It is 4*pi times the current that
        the field needs.

    Raises
    ------
    ValueError
        If the field isn't antisymmetric, or a list has the wrong length.

    See Also
    --------
    electromagnetic_tensor : F from a potential.
    ElectromagneticField.obeys_maxwell : The same in flat space, with units.

    Notes
    -----
    The other two of Maxwell's equations always hold for a field that comes from a potential.

    Examples
    --------
    The magnetic field that a black hole gets from one that was even far away (Wald):

    >>> hole = schwarzschild_spacetime()
    >>> A = [0, 0, 0, lambda t, r, theta, phi, B: B*r**2*sin(theta)**2/2]
    >>> maxwell_residual(hole, A).is_zero()
    True
    """
    g = _metric(metric)
    F = _field(g, field)
    return g.divergence(g.raise_index(F, 0), 1)


def electromagnetic_energy_momentum(metric, field):
    """The energy-momentum tensor of an electromagnetic field.

    Parameters
    ----------
    metric : Spacetime or Metric
        The spacetime.
    field : list, function or TensorField
        The four-potential, or the field F with both indices down.

    Returns
    -------
    TensorField
        (F[a, c]*F[b, c] - g[a, b]*F[c, d]*F[c, d]/4)/(4*pi), with both indices down.

    Raises
    ------
    ValueError
        If the field isn't antisymmetric, or a list has the wrong length.

    See Also
    --------
    einstein_field_equations : What the field does to spacetime.
    electromagnetic_tensor : F from a potential.

    Notes
    -----
    Charges are in Gaussian units with c = G = 1, as to_geometric gives them: the potential of a charge Q is Q/r.

    Examples
    --------
    The energy of an electric field, E**2/(8*pi):

    >>> T = electromagnetic_energy_momentum(minkowski_spacetime(), [lambda t, x, y, z, E: E*x, 0, 0, 0])
    >>> T["t", "t"]
    lambda t, x, y, z, E: E**2/(8*pi())
    """
    g = _metric(metric)
    F = _field(g, field)
    mixed = g.raise_index(F, 1)                            # F[a, c] with c up
    square = einsum("ab,ab->", F, g.raise_index(mixed, 0))
    whole = einsum("ac,bc->ab", mixed, F) - _times(g, square) / 4
    part = lambda *x: 1 / (4 * pi())
    part._names = list(g.coordinates)
    return whole * part


def scalar_field_energy_momentum(metric, phi, potential=None):
    """The energy-momentum tensor of a scalar field, such as the one of inflation.

    Parameters
    ----------
    metric : Spacetime or Metric
        The spacetime.
    phi : function
        The field, a function of all coordinates.
    potential : function, optional
        The potential V(phi). For a field with a mass m it is m**2*phi**2/2. Without it, it is 0.

    Returns
    -------
    TensorField
        dphi[a]*dphi[b] - g[a, b]*(dphi[c]*dphi[c]/2 + V(phi)), with both indices down.

    Raises
    ------
    ValueError
        If phi can't be written as a formula of the coordinates.

    See Also
    --------
    perfect_fluid : Other matter.
    Metric.laplacian : The field obeys metric.laplacian(phi) = V'(phi).

    Examples
    --------
    A field that is the same everywhere has the energy density ``f'**2/2 + V(f)``:

    >>> f, V = UnknownFunction("f", "t"), UnknownFunction("V", "f")
    >>> U = friedmann_spacetime(0)
    >>> T = scalar_field_energy_momentum(U, lambda t, r, theta, phi: f(t), V)
    >>> T["t", "t"]
    lambda t, r, theta, phi: (derivative(f)(t)**2 + 2*V(f(t)))/2
    """
    g = _metric(metric)
    phi = _as_function(phi, g.coordinates)
    slope = g.covariant_derivative(phi)
    size = einsum("a,a->", slope, g.raise_index(slope))

    def inside(*x):
        given = dict(zip(size.vars, x))
        found = size(*x) / 2
        return found if potential is None else found + potential(phi(*x[:n], *[given[c] for c in more]))
    n, more = g.dimension, _var_names(phi)[g.dimension:]
    inside._names = list(size.vars)
    return einsum("a,b->ab", slope, slope) - _times(g, inside)
