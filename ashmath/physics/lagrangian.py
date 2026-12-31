"""Lagrangian mechanics: from the energies of a system to how it moves."""

from ..constants.physical import PhysicalConstant
from ..core.expressions import (
    Expr, _as_expr, _CantWrite, _diff, _evaluate, _Formula, _is_c, _K, _simplify, _text, _unknown_names,
    _var_names)
from ..core.functions import sqrt
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.state import _wanted
from ..core.vector import Vector
from ..differential_equations.ode import solve_ode
from ..linear_algebra.eigen import eigenvectors
from ..tensors.quotients import _Ring
from ..variations.euler_lagrange import _formula_of, _Lagrangian, _multipliers, _renamed, _swapped, _unknowns
from ..variations.symmetries import conserved_quantities
from .quantities import Quantity

__all__ = ["Lagrangian", "Motion"]


# ---------------------------------------------------------------------------
# Numbers and names
# ---------------------------------------------------------------------------

def _si(v):
    """A number, or something with a unit turned into SI units, as a Num (or Vector)."""
    if isinstance(v, str):
        try:
            return Num(v)
        except ValueError:
            v = Quantity(v)
    if isinstance(v, PhysicalConstant):
        v = Quantity(v)
    if isinstance(v, Quantity):
        return Num(0) + v._plain() if not v.dimension else v.si().value
    return v if isinstance(v, (Num, Vector)) else Num(v)


def _in_order(values, names, what, usual=None):
    """The values for these names, from a number, a list or a dict {name: value}."""
    if values is None:
        values = {}
    if isinstance(values, dict):
        for name in values:
            if name not in names:
                raise ValueError(f"there is no {name} in {what}, only {', '.join(names) or 'nothing'}")
        missing = [name for name in names if name not in values]
        if missing and usual is None:
            raise ValueError(f"{what} must also have {', '.join(missing)}")
        return [_si(values.get(name, usual)) for name in names]
    values = list(values) if isinstance(values, (list, tuple, Vector)) else [values]
    if len(values) != len(names):
        raise ValueError(f"{what} needs {len(names)} value{'s' if len(names) != 1 else ''}, "
                         f"for {', '.join(names)}, not {len(values)}")
    return [_si(v) for v in values]


def _constants(values, names):
    """{name: Num} for the constants of a system."""
    if values is not None and not isinstance(values, dict):
        raise TypeError('constants must be a dictionary, like {"m": 1, "g": 9.81}')
    out = dict(zip(names, _in_order(values, names, "constants")))
    for name, v in out.items():
        if not isinstance(v, Num):
            raise TypeError(f"the constant {name} must be a number")
    return out


# ---------------------------------------------------------------------------
# Linear equations between formulas
# ---------------------------------------------------------------------------

def _opaque(t, found):
    """Formula t with a variable of its own for each function in it, like cos(a(t) - b(t))."""
    def find(s):
        if s.op in ("u", "f", "of", "root", "pi", "e", "euler_gamma") \
                or s.op == "**" and not (_is_c(s.args[1]) and s.args[1].args[0].is_integer()):
            s = _simplify(s)
            if s.op in ("c", "x"):
                return s
            return found.setdefault(s.key, (Expr("x", len(found)), s))[0]
        if s.op == "x":
            return found.setdefault(s.key, (Expr("x", len(found)), s))[0]
    return _swapped(t, find, {})


def _eliminated(ring, rows, is_zero):
    """The last column after Gauss-Jordan elimination, or None if the rows aren't independent."""
    rows = [list(row) for row in rows]
    for j in range(len(rows)):
        k = next((k for k in range(j, len(rows)) if not is_zero(rows[k][j])), None)
        if k is None:
            return None
        rows[j], rows[k] = rows[k], rows[j]
        rows[j] = [q / rows[j][j] for q in rows[j]]
        for i, row in enumerate(rows):
            if i != j and row[j]:
                rows[i] = [p - row[j] * q for p, q in zip(row, rows[j])]
    return [ring.formula(row[-1]) for row in rows]


def _solved(count, rows, names):
    """The solution of linear equations, whose rows end with the right side, as short formulas."""
    ring = _Ring(count, [t for row in rows for t in row], slopes=0)
    exact = _eliminated(ring, [[ring.quotient(t) for t in row] for row in rows], lambda q: not q)
    if exact is None:
        return None
    # The same with cos(a - b) as one piece. It is often much shorter, but doesn't notice
    # by itself when something is 0.
    found = {}
    pieces = [[_opaque(t, found) for t in row] for row in rows]
    back = {new.args[0]: old for new, old in found.values()}

    def original(t):
        return _swapped(t, lambda s: back[s.args[0]] if s.op == "x" else None, {})

    try:
        plain = _Ring(len(found), [t for row in pieces for t in row], slopes=0)
        short = _eliminated(plain, [[plain.quotient(t) for t in row] for row in pieces],
                            lambda q: not q or not ring.quotient(original(plain.formula(q))))
        short = None if short is None else [original(t) for t in short]
    except (ValueError, ArithmeticError):
        short = None
    out = []
    for i, t in enumerate(exact):
        ways = [_simplify(t)] + ([] if short is None else [short[i], _simplify(short[i])])
        out.append(min(ways, key=lambda way: len(_text(way, names)[0])))
    return out


def _stepwise(rows):
    """The same, but not simplified: quick to find and to work out with numbers."""
    rows = [list(row) for row in rows]
    n = len(rows)
    for j in range(n):
        k = next((k for k in range(j, n) if not _is_c(rows[k][j], 0)), None)
        if k is None:
            return None
        rows[j], rows[k] = rows[k], rows[j]
        for i in range(j + 1, n):
            if not _is_c(rows[i][j], 0):
                factor = rows[i][j] / rows[j][j]
                rows[i] = [p - factor * q for p, q in zip(rows[i], rows[j])]
    out = [None] * n
    for j in reversed(range(n)):
        rest = rows[j][n]
        for k in range(j + 1, n):
            rest = rest - rows[j][k] * out[k]
        out[j] = rest / rows[j][j]
    return out


# ---------------------------------------------------------------------------
# How something moves
# ---------------------------------------------------------------------------

class _Along:
    """Something that depends on t along a motion."""

    _names = ("t",)

    def __init__(self, f, text):
        self._f, self._text = f, text

    def __call__(self, t):
        if isinstance(t, Expr):
            raise _CantWrite
        return self._f(t)

    def __repr__(self):
        return f"<{self._text} as a function of t>"


class Motion:
    """How a system moves, worked out from where it starts.

    You get one from the solve methods of Lagrangian, Hamiltonian and others.

    See Also
    --------
    Lagrangian.solve : One way to get a motion.
    Hamiltonian.solve : Another one.

    Notes
    -----
    ``motion(t)`` is the coordinate at the time t, or a Vector if there are several.
    ``motion["x"]`` is one of them as a function, for example to plot it. That works for velocities
    or momenta too, by the names in .names.

    Every digit is checked, up to the precision that solve was given.

    Examples
    --------
    >>> q = UnknownFunction("q", "t")
    >>> spring = Lagrangian(lambda t: derivative(q)(t)**2/2 - q(t)**2/2)
    >>> motion = spring.solve(1)
    >>> motion(pi())
    -1
    >>> motion.names
    ['q', "q'"]
    >>> motion["q'"](pi()/2)
    -1
    """

    def __init__(self, solution, names, count, work_out, energy=None):
        self.solution, self.names = solution, list(names)
        self._count, self._work_out, self._energy = count, work_out, energy

    def state(self, t):
        """The coordinates at the time t, and then their velocities or momenta, as in .names."""
        return self.solution.state(_si(t) if not isinstance(t, Expr) else t)

    def __call__(self, t):
        state = self.state(t)
        return state[0] if self._count == 1 else Vector(state[:self._count])

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(f"{name}: this motion has {', '.join(self.names)}")
        k = self.names.index(name)
        return _Along(lambda t: self.state(t)[k], name)

    def value(self, f):
        """Something else along the motion, such as a force or an angular momentum.

        Parameters
        ----------
        f : function
            Written with the same names as the Lagrangian or Hamiltonian.

        Returns
        -------
        function
            Its value as a function of t.

        Examples
        --------
        >>> H = Hamiltonian(lambda q, p: p**2/2 + q**2/2)
        >>> product = H.solve(1, 0).value(lambda q, p: q*p)
        >>> product(pi()/4)
        -0.5
        """
        work_out = self._work_out(f)

        def at(t):
            t, old, wanted = _si(t), Num.precision, _wanted[0]
            digits = self.solution.precision
            _wanted[0] = max(wanted or 0, digits + 5)          # so that the last digit is right too
            Num.precision = digits + 15
            try:
                value = work_out(t, self.state(t))
                Num.precision = digits
                return value + 0
            finally:
                Num.precision, _wanted[0] = old, wanted
        return _Along(at, "a value")

    def energy(self, t):
        """The energy at the time t. It stays the same if nothing depends on t itself and there is
        no friction."""
        if self._energy is None:
            raise ValueError("there is no energy for this motion")
        return self.value(self._energy)(t)

    def __repr__(self):
        return f"<motion of {', '.join(self.names[:self._count])}, starting at t = {self.solution.problem.t0}>"


# ---------------------------------------------------------------------------
# The Lagrangian
# ---------------------------------------------------------------------------

class Lagrangian:
    """A mechanical system, given by its kinetic energy minus its potential energy.

    Any coordinates will do, such as angles or distances. The equations of motion follow from the
    energies, without looking at forces.

    Parameters
    ----------
    L : function
        A function of the time and then any constants, made with an UnknownFunction for each
        coordinate and their derivatives.
    zero : function or list of function, optional
        What must stay 0, such as ``lambda t: x(t)**2 + y(t)**2 - 1`` for a rod of length 1.
    rolling : function or list of function, optional
        What must stay 0 and has velocities in it, such as rolling without slipping. It must be
        linear in the velocities.
    forces : dict, optional
        Other forces: {coordinate: function}. For an angle, that is a torque.
    friction : function, optional
        Rayleigh's function: half of the energy that friction takes per second, such as
        ``lambda t, c: c*derivative(x)(t)**2/2`` for the force -c x'.
    vary : str, optional
        The names of the coordinates, like "x, y". You need it if L also has functions that are
        given.

    Raises
    ------
    ValueError
        If L can't be written as a formula, or has no coordinate.
    TypeError
        If L isn't a function.

    See Also
    --------
    Hamiltonian : The same with momenta instead of velocities.
    euler_lagrange : The equations for any integral, also with several variables.
    CentralForce : Orbits and scattering.
    RigidBody : Things that spin.
    DAE.from_lagrangian : The same equations without solving them for the accelerations first.

    Notes
    -----
    All functions must use the same names for the time and the constants.

    For each constraint there is a multiplier: mu, or mu1, mu2, ..., first those of zero. It says
    how strong the force is that holds the constraint.

    Examples
    --------
    A pendulum with length l:

    >>> theta = UnknownFunction("theta", "t")
    >>> pendulum = Lagrangian(lambda t, m, l, g: m*l**2*derivative(theta)(t)**2/2 + m*g*l*cos(theta(t)))
    >>> pendulum.accelerations()
    {'theta': lambda t, m, l, g: -g*sin(theta(t))/l}
    >>> pendulum.energy()
    lambda t, m, l, g: m*l*(l*derivative(theta)(t)**2 - 2*g*cos(theta(t)))/2
    >>> motion = pendulum.solve("90 deg", constants={"m": 1, "l": 2, "g": 9.81})
    >>> motion(1)
    -0.499187784790384
    >>> pendulum.hamiltonian()
    <Hamiltonian: lambda theta, p_theta, m, l, g: p_theta**2/(2*m*l**2) - m*l*g*cos(theta)>
    """

    def __init__(self, L, zero=None, rolling=None, forces=None, friction=None, vary=None):
        self._action = action = _Lagrangian(L, vary)
        if len(action.places) != 1:
            raise ValueError("the coordinates must be functions of the time only. For fields, use euler_lagrange()")
        self._t = action.places[0]
        self.names = list(action.functions)
        self._zero = [self._read(f, "zero") for f in _listed(zero)]
        self._rolling = [self._read(f, "rolling") for f in _listed(rolling)]
        for f in self._rolling:
            if not any(p.args[2][0] == 1 for p in action.used(f)):
                raise ValueError("rolling needs something with velocities. Use zero= for the others")
        self._forces = {}
        if forces is not None and not isinstance(forces, dict):
            raise TypeError('forces must be a dictionary, like {"x": lambda t: sin(t)}')
        for name, f in (forces or {}).items():
            if name not in self.names:
                raise ValueError(f"there is no coordinate {name}, only {', '.join(self.names)}")
            self._forces[name] = self._read(f, f"the force of {name}")
        self._friction = None if friction is None else self._read(friction, "friction")
        taken = set(action.names) | _unknown_names([action.tree])
        count = len(self._zero) + len(self._rolling)
        self._multipliers = _multipliers(count, taken) if count else []
        self._answers = {}

    @classmethod
    def from_positions(cls, parts, V=0, **options):
        """The Lagrangian of masses whose places are given by the coordinates.

        The kinetic energy follows from the places, so you don't have to work out velocities.

        Parameters
        ----------
        parts : list of tuple
            For each mass, the mass itself (a number, or the name of a constant) and its place: a function
            that returns a list with x, y and so on.
        V : function, optional
            The potential energy.
        **options
            zero, rolling, forces, friction and vary, as for Lagrangian.

        Returns
        -------
        Lagrangian
            With L = T - V.

        Raises
        ------
        ValueError
            If the functions don't start with the same variable, the time, or can't be written as formulas.

        Examples
        --------
        A pendulum that hangs from a cart, which rolls along x:

        >>> x, a = UnknownFunction("x", "t"), UnknownFunction("a", "t")
        >>> cart = Lagrangian.from_positions(
        ...     [("M", lambda t: [x(t)]), ("m", lambda t, l: [x(t) + l*sin(a(t)), -l*cos(a(t))])],
        ...     V=lambda t, m, g, l: -m*g*l*cos(a(t)))
        >>> cart.cyclic()
        ['x']
        >>> cart.momenta()["x"]
        lambda t, M, m, l, g: M*derivative(x)(t) + m*derivative(x)(t) + m*l*cos(a(t))*derivative(a)(t)
        """
        names, tree = [], _K(0)

        def renamed(t, own):
            if own and names and own[0] != names[0]:
                raise ValueError(f"the first variable must always be the time, but there are {names[0]} and {own[0]}")
            for name in own:
                if name not in names:
                    names.append(name)
            return _swapped(t, lambda s: Expr("x", names.index(own[s.args[0]])) if s.op == "x" else None, {})
        parts = list(parts)
        if not parts:
            raise ValueError("there must be at least one mass")
        for mass, place in parts:
            if not callable(place) or isinstance(place, Num):
                raise TypeError("the place of a mass must be a function, like lambda t: [x(t), y(t)]")
            named = isinstance(mass, str) and mass.isidentifier()
            square = _K(0)
            for t, own in _components(place):
                square = square + _diff(renamed(t, own), {}, 0) ** 2
            if named and mass not in names:
                names.append(mass)
            tree = tree + (Expr("x", names.index(mass)) if named else _as_expr(_si(mass))) * square / 2
        if callable(V) and not isinstance(V, Num):
            tree = tree - renamed(*_formula_of(V, "V"))
        else:
            tree = tree - _as_expr(_si(V))
        return cls(_Formula(tree, names), **options)

    def _read(self, f, what):
        t = _renamed(f, self._action.names, what, [self._t])
        if self._action.order(t) > 1:
            raise ValueError(f"{what} can't have second derivatives")
        return t

    @property
    def L(self):
        """The Lagrangian itself, as a formula."""
        return _Formula(self._action.tree, self._action.names)

    @property
    def constants(self):
        """The names of the constants."""
        return [name for k, name in enumerate(self._action.names) if k != self._t]

    def __repr__(self):
        return f"<Lagrangian: {self._action.formula(self._action.tree)}>"

    def _formula(self, t):
        return self._action.formula(t)

    def _piece(self, name, order):
        return self._action.piece(name, (order,))

    def _multiplier(self, name):
        return Expr("u", name, (self._action.names[self._t],), (0,), Expr("x", self._t))

    def _trees(self):
        """The left sides of the equations of motion, and then the constraints."""
        action, out = self._action, []
        for name in self.names:
            t = action.equation(action.tree, name)
            if name in self._forces:
                t = t + self._forces[name]
            if self._friction is not None:
                t = t - action.by(self._friction, self._piece(name, 1))
            for mu, f in zip(self._multipliers, self._zero):
                t = t + self._multiplier(mu) * action.by(f, self._piece(name, 0))
            for mu, f in zip(self._multipliers[len(self._zero):], self._rolling):
                t = t + self._multiplier(mu) * action.by(f, self._piece(name, 1))
            out.append(t)
        return out

    def equations(self):
        """The equations of motion.

        Returns
        -------
        function or dict
            What must be 0, as euler_lagrange gives it: a formula, or with several coordinates or
            constraints one for each name.

        Examples
        --------
        A mass on a spring, with friction and a force that shakes it:

        >>> x = UnknownFunction("x", "t")
        >>> Lagrangian(lambda t, m, k, c, w: m*derivative(x)(t)**2/2 - k*x(t)**2/2,
        ...            friction=lambda t, c: c*derivative(x)(t)**2/2,
        ...            forces={"x": lambda t, w: sin(w*t)}).equations()
        lambda t, m, k, c, w: sin(t*w) - m*derivative(x, 2)(t) - k*x(t) - c*derivative(x)(t)
        """
        out = {name: self._formula(t) for name, t in zip(self.names, self._trees())}
        out.update(zip(self._multipliers, map(self._formula, self._zero + self._rolling)))
        return out if len(out) > 1 else out[self.names[0]]

    def _rows(self):
        """Linear equations for the accelerations and the multipliers."""
        action = self._action
        if action.order(action.tree) != 1:
            raise ValueError("L must have first derivatives, and no higher ones")
        trees = self._trees()
        for f in self._zero:
            trees.append(_diff(_diff(f, {}, self._t), {}, self._t))
        trees += [_diff(f, {}, self._t) for f in self._rolling]
        wanted = [self._piece(name, 2) for name in self.names] + [self._multiplier(m) for m in self._multipliers]
        keys = {p.key for p in wanted}
        rows = []
        for t in trees:
            rest = _swapped(t, lambda s: _K(0) if s.op == "u" and s.key in keys else None, {})
            rows.append([action.by(t, p) for p in wanted] + [-rest])
        return rows

    def _accelerations(self):
        if "accelerations" not in self._answers:
            found = _solved(self._action.count, self._rows(), self._action.names)
            if found is None:
                raise ValueError(
                    "these equations don't give all the accelerations. "
                    + ("Is a constraint there twice?" if self._multipliers else
                       "Is each velocity in L, and not only as a factor on its own?"))
            self._answers["accelerations"] = found
        return self._answers["accelerations"]

    def accelerations(self):
        """The second derivatives of the coordinates.

        Returns
        -------
        dict
            A formula for each coordinate.

        Raises
        ------
        ValueError
            If the equations don't give them, because L doesn't have all the velocities squared.

        Examples
        --------
        Two masses on a string over a pulley:

        >>> x = UnknownFunction("x", "t")
        >>> atwood = Lagrangian(lambda t, m1, m2, g: (m1 + m2)*derivative(x)(t)**2/2 + (m2 - m1)*g*x(t))
        >>> atwood.accelerations()
        {'x': lambda t, m1, m2, g: -g*(m1 - m2)/(m1 + m2)}
        """
        return {name: _Formula(t, self._action.names) for name, t in zip(self.names, self._accelerations())}

    def multipliers(self):
        """What the multipliers of the constraints are, which gives the forces that hold them.

        The force on a coordinate q is mu times the derivative of the constraint by q, or for
        rolling by the velocity q'.

        Returns
        -------
        dict
            A formula for each multiplier. It is empty without constraints.

        Examples
        --------
        A block that slides down a slope which rises by s for each meter. The force of the slope:

        >>> x, y = UnknownFunction("x", "t"), UnknownFunction("y", "t")
        >>> block = Lagrangian(lambda t, m, g, s: m*(derivative(x)(t)**2 + derivative(y)(t)**2)/2 - m*g*y(t),
        ...                    zero=lambda t, s: y(t) - s*x(t))
        >>> block.multipliers()
        {'mu': lambda t, m, g, s: m*g/(s**2 + 1)}
        """
        if not self._multipliers:
            return {}
        found = self._accelerations()[len(self.names):]
        return {name: _Formula(t, self._action.names) for name, t in zip(self._multipliers, found)}

    def momenta(self):
        """The momentum that goes with each coordinate: the derivative of L by its velocity.

        Returns
        -------
        dict
            A formula for each coordinate. For an angle, it is an angular momentum.

        Examples
        --------
        >>> r, phi = UnknownFunction("r", "t"), UnknownFunction("phi", "t")
        >>> planet = Lagrangian(lambda t, m, k: m*(derivative(r)(t)**2 + r(t)**2*derivative(phi)(t)**2)/2 + k/r(t))
        >>> planet.momenta()
        {'r': lambda t, m, k: m*derivative(r)(t), 'phi': lambda t, m, k: m*r(t)**2*derivative(phi)(t)}
        """
        return {name: self._formula(self._momentum(name)) for name in self.names}

    def _momentum(self, name):
        return self._action.by(self._action.tree, self._piece(name, 1))

    def _energy(self):
        out = -self._action.tree
        for name in self.names:
            out = out + self._piece(name, 1) * self._momentum(name)
        return out

    def energy(self):
        """The energy: each velocity times its momentum, minus L.

        It stays the same if L doesn't have the time itself in it, and there are no other forces and
        no friction. It is kinetic plus potential energy, unless the coordinates themselves move.

        Returns
        -------
        function
            A formula.

        Examples
        --------
        A bead on a ring that is turned with the angular velocity w. This stays the same, but it isn't
        the kinetic plus the potential energy, as the motor that turns the ring does work:

        >>> a = UnknownFunction("a", "t")
        >>> bead = Lagrangian(lambda t, g, w: (derivative(a)(t)**2 + w**2*sin(a(t))**2)/2 + g*cos(a(t)))
        >>> bead.energy()
        lambda t, g, w: derivative(a)(t)**2/2 - w**2*sin(a(t))**2/2 - g*cos(a(t))
        """
        return self._formula(self._energy())

    def mass_matrix(self):
        """The second derivatives of L by the velocities.

        Returns
        -------
        list of list of function
            Formulas, in the order of .names. For two masses on lines, these are the masses on the
            diagonal and 0 elsewhere.

        Examples
        --------
        >>> r, phi = UnknownFunction("r", "t"), UnknownFunction("phi", "t")
        >>> Lagrangian(lambda t, m: m*(derivative(r)(t)**2 + r(t)**2*derivative(phi)(t)**2)/2).mass_matrix()
        [[lambda t, m: m, lambda t, m: 0], [lambda t, m: 0, lambda t, m: m*r(t)**2]]
        """
        return [[self._formula(self._action.by(self._momentum(a), self._piece(b, 1))) for b in self.names]
                for a in self.names]

    def cyclic(self):
        """The coordinates that L doesn't depend on, only on their velocities.

        The momentum of each of them stays the same.

        Returns
        -------
        list of str
            Their names.

        Examples
        --------
        >>> r, phi = UnknownFunction("r", "t"), UnknownFunction("phi", "t")
        >>> Lagrangian(lambda t: (derivative(r)(t)**2 + r(t)**2*derivative(phi)(t)**2)/2 + 1/r(t)).cyclic()
        ['phi']
        """
        def depends(name):
            piece = self._piece(name, 0)
            pushed = [self._action.by(self._action.tree, piece)] + [self._action.by(f, piece) for f in self._zero]
            pushed += [self._action.by(f, self._piece(name, 1)) for f in self._rolling]
            if self._friction is not None:
                pushed.append(self._action.by(self._friction, self._piece(name, 1)))
            pushed.append(self._forces.get(name, _K(0)))
            return not all(_is_c(self._action.tidy(t), 0) for t in pushed)
        return [name for name in self.names if not depends(name)]

    def conserved(self):
        """Formulas that stay the same during every motion, found from the symmetries of L.

        Returns
        -------
        list of function
            Such as the energy and the momenta. More may exist, as conserved_quantities explains.

        Raises
        ------
        ValueError
            With constraints, friction or other forces, where the symmetries of L aren't enough.

        Examples
        --------
        >>> x = UnknownFunction("x", "t")
        >>> Lagrangian(lambda t, m, k: m*derivative(x)(t)**2/2 - k*x(t)**2/2).conserved()
        [lambda t, m, k: (m*derivative(x)(t)**2 + k*x(t)**2)/2]
        """
        self._only_L("conserved()")
        return conserved_quantities(self.L, vary=self.names)

    def _only_L(self, what):
        if self._multipliers or self._forces or self._friction is not None:
            raise ValueError(f"{what} is only for systems without constraints, friction and other forces")

    # ---- other descriptions ----

    def _velocities(self, names):
        """The velocities with these names, as formulas with the momenta p_x as new variables."""
        action, count = self._action, self._action.count
        wanted = [self._piece(name, 1) for name in names]
        keys = {p.key for p in wanted}
        rows = []
        for i, name in enumerate(names):
            p = self._momentum(name)
            slopes = [action.by(p, v) for v in wanted]
            if any(q.key in keys for s in slopes for q in action.used(action.tidy(s))):
                raise ValueError("this only works if L has no higher powers of the velocities than squares")
            rest = _swapped(p, lambda s: _K(0) if s.op == "u" and s.key in keys else None, {})
            rows.append(slopes + [Expr("x", count + i) - rest])
        for name in names:
            if "p_" + name in action.names:
                raise ValueError(f"p_{name} will be the momentum of {name}, so choose another name for yours")
        found = _solved(count + len(names), rows, action.names + ["p_" + name for name in names])
        if found is None:
            raise ValueError("the momenta don't give all the velocities. Is each velocity squared in L?")
        return {p.key: t for p, t in zip(wanted, found)}

    def hamiltonian(self):
        """The Hamiltonian: the energy, written with the momenta instead of the velocities.

        Returns
        -------
        Hamiltonian
            Its variables are the coordinates, and then the momenta p_x, p_y and so on.

        Raises
        ------
        ValueError
            If there are constraints or other forces, or if L has other powers of the velocities.

        Examples
        --------
        >>> x = UnknownFunction("x", "t")
        >>> Lagrangian(lambda t, m, k: m*derivative(x)(t)**2/2 - k*x(t)**2/2).hamiltonian()
        <Hamiltonian: lambda x, p_x, m, k: (p_x**2/m + x**2*k)/2>
        """
        from .hamiltonian import Hamiltonian
        self._only_L("hamiltonian()")
        action, n = self._action, len(self.names)
        velocities = self._velocities(self.names)
        given = _unknown_names([action.tree]) - set(self.names)
        for name in self.names:
            if name in action.names:
                raise ValueError(f"{name} is both a coordinate and a constant")
        # x, y, p_x, p_y, then the time if it is there, then the constants
        H = _swapped(self._energy(), lambda s: velocities.get(s.key) if s.op == "u" else None, {})
        timed = [self._t] if not _is_c(action.tidy(_partial_t(action.tree, self._t, self.names)), 0) else []
        rest = timed + [k for k in range(action.count) if k != self._t]
        places = {k: 2 * n + i for i, k in enumerate(rest)}
        places.update({action.count + i: n + i for i in range(n)})
        own = {self._piece(name, 0).key: Expr("x", i) for i, name in enumerate(self.names)}

        def find(s):
            if s.op == "u" and s.args[0] not in given:
                return own[s.key]
            if s.op == "x":
                return Expr("x", places[s.args[0]])
        names = self.names + ["p_" + name for name in self.names] + [action.names[k] for k in rest]
        return Hamiltonian(_Formula(_swapped(H, find, {}), names),
                           pairs=[(name, "p_" + name) for name in self.names])

    def reduced(self, name):
        """The same system without a coordinate that L doesn't depend on, by Routh's method.

        The momentum of that coordinate stays the same, so it becomes a constant.

        Parameters
        ----------
        name : str
            One of the names that cyclic() gives, like "phi". The new constant is then p_phi.

        Returns
        -------
        Lagrangian
            With one coordinate less.

        Raises
        ------
        ValueError
            If L depends on this coordinate, or it is the only one.

        Examples
        --------
        A planet. What is left is a motion along a line, with a term that keeps it from the sun:

        >>> r, phi = UnknownFunction("r", "t"), UnknownFunction("phi", "t")
        >>> planet = Lagrangian(lambda t, k: (derivative(r)(t)**2 + r(t)**2*derivative(phi)(t)**2)/2 + k/r(t))
        >>> planet.reduced("phi").accelerations()
        {'r': lambda t, k, p_phi: (p_phi**2 - k*r(t))/r(t)**3}
        """
        self._only_L("reduced()")
        if name not in self.cyclic():
            raise ValueError(f"L depends on {name}" if name in self.names else f"there is no coordinate {name}")
        if len(self.names) == 1:
            raise ValueError(f"{name} is the only coordinate")
        action = self._action
        velocity = self._velocities([name])
        tree = action.tree - Expr("x", action.count) * self._piece(name, 1)
        tree = _swapped(tree, lambda s: velocity.get(s.key) if s.op == "u" else None, {})
        names = action.names + ["p_" + name]
        ring = _Ring(len(names), [tree], slopes=0)
        return Lagrangian(_Formula(_simplify(ring.formula(ring.quotient(tree))), names),
                          vary=[n for n in self.names if n != name])

    # ---- numbers ----

    def _numbered(self, constants, state_of=None):
        """A function that turns formulas into ones of t, the coordinates and the velocities, with
        numbers for the constants."""
        values = _constants(constants, self.constants)
        unknown = _unknown_names([self._action.tree]) - set(self.names)
        if unknown:
            raise ValueError(f"{', '.join(sorted(unknown))} must be known here, so use the function itself in L")
        n, more = len(self.names), dict(state_of or {})
        for i, name in enumerate(self.names):
            more[self._piece(name, 0).key] = Expr("x", 1 + i)
            more[self._piece(name, 1).key] = Expr("x", 1 + n + i)

        def find(s):
            if s.op == "u":
                if s.key not in more:
                    raise ValueError(f"{_text(s, self._action.names)[0]} has no value here")
                return more[s.key]
            if s.op == "x":
                return Expr("x", 0) if s.args[0] == self._t else _as_expr(values[self._action.names[s.args[0]]])
        return lambda t: _swapped(t, find, {})

    def solve(self, start, velocity=0, constants=None, t0=0, precision=15):
        """Work out how the system moves.

        Parameters
        ----------
        start : number, list or dict
            The coordinates at the start, in the order of .names or by name: {"x": 1, "y": 2}.
        velocity : number, list or dict, optional
            Their velocities at the start. What you leave out is 0.
        constants : dict, optional
            The values of the constants, like {"m": 1, "g": 9.81}.
        t0 : number, optional
            The time at the start.
        precision : int, optional
            How many significant digits you want.

        Returns
        -------
        Motion
            Call it with a time to get the coordinates.

        Raises
        ------
        ValueError
            If a value is missing, or the start doesn't obey the constraints.

        Notes
        -----
        Values can have units, like "2 kg" or "30 deg". They are turned into SI units, and the answers
        are plain numbers in SI units.

        Examples
        --------
        A double pendulum, let go from the side:

        >>> a, b = UnknownFunction("a", "t"), UnknownFunction("b", "t")
        >>> A, B = derivative(a), derivative(b)
        >>> double = Lagrangian(lambda t, g: A(t)**2 + B(t)**2/2 + A(t)*B(t)*cos(a(t) - b(t))
        ...                     + 2*g*cos(a(t)) + g*cos(b(t)))
        >>> motion = double.solve(["90 deg", 0], constants={"g": 9.81})
        >>> motion(2)
        Vector(0.829721219707051, -1.21300218780356)
        >>> motion.energy(2)
        -9.81
        """
        n, count = len(self.names), len(self.names) + len(self._multipliers)
        start = _in_order(start, self.names, "start")
        if not isinstance(velocity, (dict, list, tuple, Vector)):
            velocity = [velocity] * n if not _si(velocity) else velocity
        velocity = _in_order(velocity, self.names, "velocity", usual=0)
        number, t0 = self._numbered(constants), _si(t0)
        found = _stepwise([[number(t) for t in row] for row in self._rows()])
        if found is None:
            self._accelerations()                              # says what is wrong
            raise ValueError("these constants don't give all the accelerations")
        self._check_start(number, [t0] + start + velocity)

        def slopes(t, *state):
            memo, x = {}, [t] + list(state)
            out = [_evaluate(f, x, memo) for f in found[:n]]
            return out[0] if n == 1 else Vector(out)
        slopes._names = [f"x{i}" for i in range(2 * n + 1)]
        solution = solve_ode(slopes, t0, start + velocity, precision=precision)
        solution.problem.may_be_stiff = self._friction is not None or bool(self._forces)
        more = {self._piece(name, 2).key: t for name, t in zip(self.names, found)}
        more.update({self._multiplier(m).key: t for m, t in zip(self._multipliers, found[n:count])})
        whole = self._numbered(constants, more)

        def work_out(f):
            tree = whole(_renamed(f, self._action.names, "the function", [self._t]))
            return lambda t, state: Num(_evaluate(tree, [t] + list(state), {}))
        names = self.names + [name + "'" for name in self.names]
        return Motion(solution, names, n, work_out, _Formula(self._energy(), self._action.names))

    def _check_start(self, number, x):
        trees = self._zero + [_diff(f, {}, self._t) for f in self._zero] + self._rolling
        size = max([abs(v) for v in x[1:]] + [Num(1)])
        for i, t in enumerate(trees):
            gap = _evaluate(number(t), x, {})
            if abs(gap) > size ** 2 * Num("1e-12"):
                what = "velocities" if i >= len(self._zero) else "coordinates"
                raise ValueError(f"the {what} at the start don't obey the constraints: "
                                 f"{self._formula(t).text} is {Num(gap):.6}, not 0")

    def small_oscillations(self, at=0, constants=None):
        """How the system swings around a place where it can rest.

        Parameters
        ----------
        at : number, list or dict, optional
            The coordinates of the place.
        constants : dict, optional
            The values of the constants.

        Returns
        -------
        list of tuple
            (angular frequency, Vector) for each way to swing, the slowest first. The Vector says how
            far each coordinate moves, and its largest part is 1. If the frequency is imaginary, the
            place is unstable, and if it is 0 the system can move away freely.

        Raises
        ------
        ValueError
            If the system doesn't rest there, or has terms with velocities that turn it, as in a
            rotating frame.

        Examples
        --------
        Two pendulums that are joined by a spring. They swing together, or against each other:

        >>> a, b = UnknownFunction("a", "t"), UnknownFunction("b", "t")
        >>> both = Lagrangian(lambda t, k: (derivative(a)(t)**2 + derivative(b)(t)**2)/2 + cos(a(t)) + cos(b(t))
        ...                   - k*(a(t) - b(t))**2/2)
        >>> both.small_oscillations(constants={"k": 1.5})
        [(1, Vector(1, 1)), (2, Vector(-1, 1))]
        """
        self._only_L("small_oscillations()")
        action, n = self._action, len(self.names)
        if not isinstance(at, (dict, list, tuple, Vector)):
            at = [at] * n
        at = _in_order(at, self.names, "at", usual=0)
        number, x = self._numbered(constants), [Num(0)] + at + [Num(0)] * n
        old = Num.precision
        Num.precision = old + 15
        try:
            def value(t):
                return Num(_evaluate(number(t), x, {}))
            slopes = [action.by(action.tree, self._piece(name, 0)) for name in self.names]
            K = [[-value(action.by(s, self._piece(b, 0))) for b in self.names] for s in slopes]
            M = [[value(action.by(self._momentum(a), self._piece(b, 1))) for b in self.names] for a in self.names]
            turn = [[value(action.by(s, self._piece(b, 1))) for b in self.names] for s in slopes]
            size = max([abs(v) for row in K + M for v in row] + [Num(1)])
            small = size * Num(10) ** (10 - old)
            if not _is_c(action.tidy(_partial_t(action.tree, self._t, self.names)), 0):
                raise ValueError("L depends on the time itself, so there is no place to rest")
            for name, s in zip(self.names, slopes):
                if abs(value(s)) > small:
                    raise ValueError(f"the system doesn't rest there: {name} is pushed with {value(s):.6}")
            if any(abs(turn[i][j] - turn[j][i]) > small for i in range(n) for j in range(i)):
                raise ValueError("L has terms with single velocities that turn the system, "
                                 "which small_oscillations() can't do")
            found = []
            for square, _, vectors in eigenvectors(solve(Matrix(M), Matrix(K))):
                square = Num(0) if abs(square) <= small else square.real
                for v in vectors:
                    top = max(v, key=abs)
                    found.append((square, Vector([p / max(v, key=lambda q: (abs(q) >= abs(top) * (1 - small), 0))
                                                  for p in v])))
            found.sort(key=lambda pair: pair[0])
        finally:
            Num.precision = old
        def rounded(v):
            v = v + 0
            return Num(0) if abs(v) <= Num(10) ** (5 - old) else v
        return [(sqrt(s) + 0, Vector([rounded(p) for p in _last_positive(v)])) for s, v in found]


def _last_positive(v):
    """v or -v, so that the last part that isn't tiny is positive."""
    last = next(p for p in reversed(list(v)) if abs(p) > Num(10) ** (5 - Num.precision))
    return v if last.real > 0 else -v


def _partial_t(tree, t, names):
    """The derivative of a formula by the time itself, not through the coordinates."""
    found = {}
    def find(s):
        if s.op == "u" and s.args[0] in names:
            return found.setdefault(s.key, Expr("x", 10000 + len(found)))
    d = _diff(_swapped(tree, find, {}), {}, t)
    back = {new.args[0]: key for key, new in found.items()}
    pieces = _unknowns(tree, {}, {})
    return _swapped(d, lambda s: pieces[back[s.args[0]]] if s.op == "x" and s.args[0] in back else None, {})


def _components(f):
    """(formula, names) for each part of the list that a function returns."""
    names, out, count = _var_names(f), [], None

    def part(*x):
        nonlocal count
        values = f(*x)
        values = list(values) if isinstance(values, (list, tuple, Vector)) else [values]
        count = len(values)
        return values[len(out)]
    part._names = names
    while count is None or len(out) < count:
        out.append(_formula_of(part, "a place"))
    return out


def _listed(f):
    return [] if f is None else list(f) if isinstance(f, (list, tuple)) else [f]
