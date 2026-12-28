"""Hamiltonian mechanics: coordinates and their momenta."""

from ..core.expressions import Expr, _as_expr, _diff, _evaluate, _Formula, _is_c, _K, _unknown_names
from ..core.functions import cos, pi, sin, sqrt
from ..core.num import Num
from ..core.vector import Vector
from ..calculus.integrals import integral
from ..differential_equations.ode import solve_ode
from ..variations.euler_lagrange import _formula_of, _shortest, _swapped, _tidy
from .lagrangian import _constants, _in_order, _si, _solved, Lagrangian, Motion

__all__ = ["Hamiltonian", "poisson_bracket", "is_canonical"]


def _paired(names, pairs):
    """[(x, p_x), ...]: which of these names are coordinates, and what their momenta are."""
    if pairs is not None:
        if isinstance(pairs, str):
            pairs = [part.split() for part in pairs.split(",")]
        pairs = [tuple(pair) for pair in pairs]
        if not pairs or any(len(pair) != 2 for pair in pairs):
            raise ValueError('pairs must be like "x px, y py": each coordinate with its momentum')
        for name in (name for pair in pairs for name in pair):
            if name not in names:
                raise ValueError(f"there is no variable {name}, only {', '.join(names)}")
        if len({name for pair in pairs for name in pair}) != 2 * len(pairs):
            raise ValueError("a variable is in pairs twice")
        return pairs
    out = []
    for name in names:
        tries = ["p_" + name, "p" + name] + ["p" + name[1:]] * (name[0] == "q") + ["P" + name[1:]] * (name[0] == "Q")
        momentum = next((p for p in tries if p in names and p != name), None)
        if momentum and not any(name in pair or momentum in pair for pair in out):
            out.append((name, momentum))
    if not out:
        raise ValueError('which variables are the momenta? Call them p, p_x and so on, or say it: pairs="x y"')
    return out


def _bracket(f, g, places):
    out = _K(0)
    for q, p in places:
        out = out + _diff(f, {}, q) * _diff(g, {}, p) - _diff(f, {}, p) * _diff(g, {}, q)
    return out


def _trees(functions, names, what):
    """Formulas for these functions, all in the variables names, to which new ones are added."""
    out = []
    for f in functions:
        if isinstance(f, (int, float, Num)):
            out.append(_as_expr(f))
            continue
        tree, own = _formula_of(f, what)
        if names is None:
            names = list(own)
        for name in own:
            if name not in names:
                names.append(name)
        out.append(_swapped(tree, lambda s: Expr("x", names.index(own[s.args[0]])) if s.op == "x" else None, {}))
    return out, names


def _is_zero(t, count):
    """Is this formula always 0? Roots can hide that: sqrt(P/w)*w is sqrt(P*w). So what doesn't
    simplify to 0 is also worked out at some places."""
    t = _tidy(t, count)
    if t.op == "c":
        return not t.args[0]
    if _unknown_names([t]):
        return False
    old, seen = Num.precision, 0
    Num.precision = 60
    try:
        for k in range(1, 8):
            x = [Num((37 * k + 53 * i) % 97 + 20) / 61 for i in range(count)]
            try:
                if abs(_evaluate(t, x, {})) > Num(10) ** -45:
                    return False
                seen += 1
            except (ZeroDivisionError, ValueError):
                pass
    finally:
        Num.precision = old
    return seen > 2


def _written(t, names):
    return _Formula(_shortest(t, len(names), names), names)


def poisson_bracket(f, g, pairs=None):
    """The Poisson bracket {f, g} of two functions of coordinates and momenta.

    Parameters
    ----------
    f, g : function
        Functions of coordinates, momenta and constants. Variables with the same name are the same.
    pairs : str, optional
        Which momentum goes with which coordinate, like "x px, y py". Without it, p goes with q, p1
        with q1, and px or p_x with x.

    Returns
    -------
    function
        A formula: for each pair, the derivative of f by x times that of g by p, minus the other way
        around.

    Raises
    ------
    ValueError
        If no pairs are found, or a function can't be written as a formula.

    See Also
    --------
    Hamiltonian.rate : The bracket with H, which is how fast something changes.

    Examples
    --------
    >>> poisson_bracket(lambda q, p: q, lambda q, p: p)
    lambda q, p: 1

    The bracket of two parts of the angular momentum is the third one:

    >>> L_x = lambda x, y, z, px, py, pz: y*pz - z*py
    >>> L_y = lambda x, y, z, px, py, pz: z*px - x*pz
    >>> poisson_bracket(L_x, L_y)
    lambda x, y, z, px, py, pz: x*py - y*px
    """
    (a, b), names = _trees([f, g], [], "the function")
    places = [(names.index(q), names.index(p)) for q, p in _paired(names, pairs)]
    return _written(_bracket(a, b, places), names)


def _new_variables(changes, pairs):
    """(trees by old name, new names, new pairs) from {old name: function of the new ones}."""
    if not changes:
        raise TypeError("give each old variable as a function of the new ones, like q=lambda Q, P: ...")
    trees, names = _trees(changes.values(), [], "the change")
    return dict(zip(changes, trees)), names, _paired(names, pairs)


def _why_not_canonical(trees, old, names, new):
    """None if all brackets are as they must be, else what is wrong."""
    places = [(names.index(q), names.index(p)) for q, p in new]
    flat = [name for pair in old for name in pair]
    if len(new) != len(old):
        return f"there are {len(old)} old pairs, but {len(new)} new ones"
    for i, a in enumerate(flat):
        for b in flat[i + 1:]:
            t = _tidy(_bracket(trees[a], trees[b], places), len(names))
            right = 1 if (a, b) in old else 0
            if not _is_zero(t - right, len(names)):
                return f"the bracket of {a} and {b} is {_written(t, names).text}, not {right}"
    return None


def is_canonical(pairs=None, new_pairs=None, **changes):
    """Does a change of variables keep the form of Hamilton's equations?

    Parameters
    ----------
    pairs, new_pairs : str, optional
        Which momentum goes with which coordinate, for the old and the new variables, as for
        poisson_bracket.
    **changes : function
        Each old variable, as a function of the new ones.

    Returns
    -------
    bool
        True if all Poisson brackets are kept.

    Raises
    ------
    ValueError
        If no pairs are found, or a function can't be written as a formula.

    See Also
    --------
    Hamiltonian.changed : Writes a Hamiltonian with the new variables.

    Examples
    --------
    >>> is_canonical(q=lambda Q, P: sqrt(2*P)*sin(Q), p=lambda Q, P: sqrt(2*P)*cos(Q))
    True
    >>> is_canonical(q=lambda Q, P: P*sin(Q), p=lambda Q, P: P*cos(Q))
    False
    """
    old = _paired(list(changes), pairs)
    trees, names, new = _new_variables(changes, new_pairs)
    return _why_not_canonical(trees, old, names, new) is None


class Hamiltonian:
    """A mechanical system, given by its energy as a function of coordinates and momenta.

    Parameters
    ----------
    H : function
        A function of the coordinates, their momenta, and any constants. If it depends on the time,
        call that t.
    pairs : str, optional
        Which momentum goes with which coordinate, like "x px, y py". Without it, p goes with q, p1
        with q1, and px or p_x with x.

    Raises
    ------
    ValueError
        If no pairs are found, or H can't be written as a formula.
    TypeError
        If H isn't a function.

    See Also
    --------
    Lagrangian : The same with velocities. Its hamiltonian() makes one of these.
    poisson_bracket : The bracket of any two functions.
    Plot.flow : Draws all motions of one coordinate and its momentum.
    symplectic_flow : Steps that keep the energy for a very long time.

    Notes
    -----
    .H is the formula, .coordinates, .momenta and .constants have the names.

    Examples
    --------
    >>> spring = Hamiltonian(lambda q, p, m, k: p**2/(2*m) + k*q**2/2)
    >>> spring.equations()
    {'q': lambda q, p, m, k: p/m, 'p': lambda q, p, m, k: -q*k}
    >>> spring.rate(lambda q, p: q*p)
    lambda q, p, m, k: p**2/m - q**2*k
    >>> motion = spring.solve(1, 0, {"m": 1, "k": 4})
    >>> motion(1)
    Num('-0.416146836547142')
    >>> spring.period(1, {"m": 1, "k": 4})
    Num('3.14159265358979')
    """

    def __init__(self, H, pairs=None):
        self._tree, self._names = _formula_of(H, "H")
        self._pairs = _paired(self._names, pairs)
        self.coordinates = [q for q, _ in self._pairs]
        self.momenta = [p for _, p in self._pairs]
        self._places = [(self._names.index(q), self._names.index(p)) for q, p in self._pairs]
        known = self.coordinates + self.momenta
        self._t = self._names.index("t") if "t" in self._names and "t" not in known else None
        self.constants = [name for name in self._names if name not in known and name != "t"]

    @property
    def H(self):
        """The formula."""
        return _written(self._tree, self._names)

    def __repr__(self):
        return f"<Hamiltonian: {self.H}>"

    def _read(self, f):
        """The formula of a function of some of these variables."""
        (tree,), names = _trees([f], list(self._names), "the function")
        if len(names) > len(self._names):
            raise ValueError(f"this Hamiltonian has no {', '.join(names[len(self._names):])}, "
                             f"only {', '.join(self._names)}")
        return tree

    def equations(self):
        """Hamilton's equations: how fast each coordinate and momentum changes.

        Returns
        -------
        dict
            A formula for each of them.

        Examples
        --------
        >>> Hamiltonian(lambda x, p_x, g: p_x**2/2 + g*x).equations()
        {'x': lambda x, p_x, g: p_x, 'p_x': lambda x, p_x, g: -g}
        """
        out = {q: _diff(self._tree, {}, p) for q, (_, p) in zip(self.coordinates, self._places)}
        out.update({p: -_diff(self._tree, {}, q) for p, (q, _) in zip(self.momenta, self._places)})
        return {name: _written(t, self._names) for name, t in out.items()}

    def bracket(self, f, g):
        """The Poisson bracket of two functions of these variables.

        Parameters
        ----------
        f, g : function
            Functions of some of the variables of H.

        Returns
        -------
        function
            A formula, as from poisson_bracket.

        Examples
        --------
        >>> H = Hamiltonian(lambda x, p_x, m: p_x**2/(2*m))
        >>> H.bracket(lambda x: x**2, lambda p_x: p_x)
        lambda x, p_x, m: 2*x
        """
        return _written(_bracket(self._read(f), self._read(g), self._places), self._names)

    def _rate(self, f):
        out = _bracket(f, self._tree, self._places)
        return out if self._t is None else out + _diff(f, {}, self._t)

    def rate(self, f):
        """How fast a function of these variables changes along every motion.

        Parameters
        ----------
        f : function
            A function of some of the variables of H.

        Returns
        -------
        function
            A formula: the bracket {f, H}, plus the derivative of f by the time itself.

        Examples
        --------
        >>> Hamiltonian(lambda q, p: p**2/2 + cos(q)).rate(lambda p: p)
        lambda q, p: sin(q)
        """
        return _written(self._rate(self._read(f)), self._names)

    def is_conserved(self, f):
        """Does a function of these variables stay the same along every motion?

        Parameters
        ----------
        f : function
            A function of some of the variables of H.

        Returns
        -------
        bool
            True if its rate is always 0.

        Examples
        --------
        For the motion of a planet, the Runge-Lenz vector stays the same. Its first part:

        >>> planet = Hamiltonian(lambda x, y, px, py: (px**2 + py**2)/2 - 1/sqrt(x**2 + y**2))
        >>> planet.is_conserved(lambda x, y, px, py: py*(x*py - y*px) - x/sqrt(x**2 + y**2))
        True
        >>> planet.is_conserved(lambda px: px)
        False
        """
        return _is_zero(self._rate(self._read(f)), len(self._names))

    def lagrangian(self):
        """The Lagrangian of the same system.

        Returns
        -------
        Lagrangian
            With the coordinates as functions of t.

        Raises
        ------
        ValueError
            If H has other powers of the momenta than squares, or a momentum isn't squared.

        Examples
        --------
        >>> Hamiltonian(lambda x, p_x, m, g: p_x**2/(2*m) + m*g*x).lagrangian()
        <Lagrangian: lambda t, m, g: m*derivative(x)(t)**2/2 - m*g*x(t)>
        """
        count, n = len(self._names), len(self._pairs)
        rows, momenta = [], [p for _, p in self._places]
        for i, p in enumerate(momenta):
            speed = _diff(self._tree, {}, p)
            slopes = [_diff(speed, {}, k) for k in momenta]
            if any(not _is_c(_tidy(_diff(s, {}, k), count), 0) for s in slopes for k in momenta):
                raise ValueError("this only works if H has no higher powers of the momenta than squares")
            rest = _swapped(speed, lambda s: _K(0) if s.op == "x" and s.args[0] in momenta else None, {})
            rows.append(slopes + [Expr("x", count + i) - rest])
        found = _solved(count + n, rows, self._names + [f"v{i}" for i in range(n)])
        if found is None:
            raise ValueError("the velocities don't give all the momenta. Is each momentum squared in H?")
        L = -self._tree
        for i, p in enumerate(momenta):
            L = L + Expr("x", p) * Expr("x", count + i)
        L = _swapped(L, lambda s: found[momenta.index(s.args[0])] if s.op == "x" and s.args[0] in momenta else None, {})
        names = ["t"] + self.constants
        time = Expr("x", 0)

        def find(s):
            if s.op != "x":
                return None
            k = s.args[0]
            if k == self._t:
                return time
            if k >= count:
                return Expr("u", self.coordinates[k - count], ("t",), (1,), time)
            if self._names[k] in self.coordinates:
                return Expr("u", self._names[k], ("t",), (0,), time)
            return Expr("x", names.index(self._names[k]))
        return Lagrangian(_Formula(_swapped(L, find, {}), names), vary=self.coordinates)

    def hamilton_jacobi(self):
        """The left side of the Hamilton-Jacobi equation, for an unknown function S.

        It must be 0. The derivatives of S by the coordinates are the momenta.

        Returns
        -------
        function
            A formula with S, of the coordinates and t.

        Examples
        --------
        >>> free = Hamiltonian(lambda x, p_x, m: p_x**2/(2*m)).hamilton_jacobi()
        >>> free
        lambda x, t, m: partial(S, "t")(x, t) + partial(S, "x")(x, t)**2/(2*m)

        For m = 1, one solution is x**2/(2*t):

        >>> formula(lambda x, t: free(x, t, 1)).replace(S=lambda x, t: x**2/(2*t))
        lambda x, t: 0
        """
        if "S" in self._names:
            raise ValueError("S will be the unknown function, so choose another name for yours")
        inside = tuple(self.coordinates + ["t"])
        names = list(inside) + self.constants
        places = [Expr("x", k) for k in range(len(inside))]

        def slope(k):
            return Expr("u", "S", inside, tuple([int(j == k) for j in range(len(inside))]), *places)

        def find(s):
            if s.op == "x":
                name = self._names[s.args[0]]
                return slope(self.momenta.index(name)) if name in self.momenta else Expr("x", names.index(name))
        return _written(_swapped(self._tree, find, {}) + slope(len(inside) - 1), names)

    def changed(self, pairs=None, **changes):
        """The same system in other variables, if the change is canonical.

        Parameters
        ----------
        pairs : str, optional
            Which new momentum goes with which new coordinate, as for poisson_bracket.
        **changes : function
            Each coordinate and momentum, as a function of the new ones and of the constants. The time
            can't be in it.

        Returns
        -------
        Hamiltonian
            With the new variables.

        Raises
        ------
        ValueError
            If the change isn't canonical, so that Hamilton's equations would no longer be right.

        See Also
        --------
        is_canonical : Only checks it.

        Examples
        --------
        With the angle and the action of a spring as the new variables, the angle is gone from H. So P
        stays the same, and Q goes up evenly:

        >>> spring = Hamiltonian(lambda q, p, w: p**2/2 + w**2*q**2/2)
        >>> spring.changed(q=lambda Q, P, w: sqrt(2*P/w)*sin(Q), p=lambda Q, P, w: sqrt(2*P*w)*cos(Q))
        <Hamiltonian: lambda Q, P, w: P*w>
        """
        old = self.coordinates + self.momenta
        if set(changes) != set(old):
            raise ValueError(f"give each of {', '.join(old)} as a function of the new variables")
        trees, names, new = _new_variables(changes, pairs)
        if "t" in names:
            raise ValueError("a change of variables that depends on the time isn't supported")
        why = _why_not_canonical(trees, self._pairs, names, new)
        if why:
            raise ValueError(f"this change isn't canonical: {why}")
        kept = [name for name in self._names if name not in old]
        flat = [name for pair in new for name in pair]
        clash = [name for name in kept if name in flat]
        if clash:
            raise ValueError(f"{clash[0]} is a constant of H, so choose another name for the new variable")
        names = names + [name for name in kept if name not in names]
        places = [trees[name] if name in trees else Expr("x", names.index(name)) for name in self._names]
        tree = _swapped(self._tree, lambda s: places[s.args[0]] if s.op == "x" else None, {})
        return Hamiltonian(_written(tree, names), pairs=new)

    # ---- numbers ----

    def _numbered(self, tree, values):
        """The formula with numbers for the constants, in t, the coordinates and the momenta."""
        order = self.coordinates + self.momenta

        def find(s):
            if s.op == "x":
                name = self._names[s.args[0]]
                return Expr("x", 1 + order.index(name)) if name in order else \
                    Expr("x", 0) if name == "t" else _as_expr(values[name])
        return _swapped(tree, find, {})

    def solve(self, start, momentum, constants=None, t0=0, precision=15):
        """Work out how the system moves.

        Parameters
        ----------
        start, momentum : number, list or dict
            The coordinates and the momenta at the start, in the order of .coordinates and .momenta, or
            by name.
        constants : dict, optional
            The values of the constants, like {"m": 1}.
        t0 : number, optional
            The time at the start.
        precision : int, optional
            How many significant digits you want.

        Returns
        -------
        Motion
            Call it with a time to get the coordinates. ``motion["p"]`` is a momentum.

        Raises
        ------
        ValueError
            If a value is missing.

        Notes
        -----
        Values can have units. They are turned into SI units, and the answers are plain numbers in SI
        units.

        Examples
        --------
        The Henon-Heiles system, a star in a galaxy:

        >>> star = Hamiltonian(lambda x, y, px, py: (px**2 + py**2 + x**2 + y**2)/2 + x**2*y - y**3/3)
        >>> motion = star.solve([0, 0.1], [0.3, 0])
        >>> motion(10)
        Vector(-0.0638211311402432, -0.130443031197516)
        >>> motion.energy(10)
        Num('0.0496666666666667')
        """
        n = len(self._pairs)
        start = _in_order(start, self.coordinates, "start") + _in_order(momentum, self.momenta, "momentum")
        values, t0 = _constants(constants, self.constants), _si(t0)
        trees = [_diff(self._tree, {}, p) for _, p in self._places]
        trees += [-_diff(self._tree, {}, q) for q, _ in self._places]
        trees = [self._numbered(t, values) for t in trees]

        def slopes(t, *state):
            memo, x = {}, [t] + list(state)
            return Vector([_evaluate(f, x, memo) for f in trees])
        slopes._names = [f"x{i}" for i in range(2 * n + 1)]
        solution = solve_ode(slopes, t0, start, precision=precision)
        solution.problem.may_be_stiff = False

        def work_out(f):
            tree = self._numbered(self._read(f), values)
            return lambda t, state: Num(_evaluate(tree, [t] + list(state), {}))
        return Motion(solution, self.coordinates + self.momenta, n, work_out, _Formula(self._tree, self._names))

    def _swing(self, energy, constants, inside):
        """(A, disc, a, b): H = A*p**2 + B*p + C, p has two values between a and b, and disc(q) is
        B**2 - 4*A*(C - E)."""
        if len(self._pairs) != 1 or self._t is not None:
            raise ValueError("this is only for one coordinate, and H can't depend on the time")
        values, (q, p) = _constants(constants, self.constants), self._places[0]
        slope = _diff(self._tree, {}, p)
        bend = _diff(slope, {}, p)
        if not _is_c(_tidy(_diff(bend, {}, p), len(self._names)), 0):
            raise ValueError("this only works if H has no higher powers of the momentum than squares")
        A, B, C = [self._numbered(_swapped(t, lambda s: _K(0) if s.key == ("x", p) else None, {}), values)
                   for t in (bend / 2, slope, self._tree)]

        def A_at(x):
            return _evaluate(A, [Num(0), x, Num(0)], {})

        def disc(x):
            place = [Num(0), x, Num(0)]
            return _evaluate(B, place, {})**2 - 4 * _evaluate(A, place, {}) * (_evaluate(C, place, {}) - energy)
        return A_at, disc, _edge(disc, inside, -1), _edge(disc, inside, 1)

    def action(self, energy, constants=None, inside=0, precision=15):
        """The action variable of something that swings: the area of its path in the plane of q and p,
        divided by 2 pi.

        Parameters
        ----------
        energy : number
            The value of H.
        constants : dict, optional
            The values of the constants.
        inside : number, optional
            A place that it passes through.
        precision : int, optional
            How many significant digits you want.

        Returns
        -------
        Num
            The action.

        Raises
        ------
        ValueError
            If there is more than one coordinate, if H has other powers of p than squares, or if it
            can't get to that place with this energy.
        ArithmeticError
            If it doesn't turn around.

        Examples
        --------
        For a spring it is the energy divided by the angular frequency:

        >>> Hamiltonian(lambda q, p, w: p**2/2 + w**2*q**2/2).action(3, {"w": 2})
        Num('1.5')
        """
        return self._between(energy, constants, inside, precision,
                             lambda A, root: root / (2 * pi() * abs(A)))

    def period(self, energy, constants=None, inside=0, precision=15):
        """How long it takes to swing once forth and back with this energy.

        Parameters
        ----------
        energy : number
            The value of H.
        constants : dict, optional
            The values of the constants.
        inside : number, optional
            A place that it passes through.
        precision : int, optional
            How many significant digits you want.

        Returns
        -------
        Num
            The time.

        Raises
        ------
        ValueError
            If there is more than one coordinate, if H has other powers of p than squares, or if it
            can't get to that place with this energy.
        ArithmeticError
            If it doesn't turn around.

        Examples
        --------
        A pendulum that swings up to 90 degrees on both sides:

        >>> Hamiltonian(lambda q, p: p**2/2 - cos(q)).period(0)
        Num('7.41629870920549')
        """
        return self._between(energy, constants, inside, precision, lambda A, root: 2 / root)

    def _between(self, energy, constants, inside, precision, f):
        """The integral of f(A, root of disc) between the two places where it turns around."""
        old = Num.precision
        Num.precision = 2 * precision + 20
        try:
            A, disc, a, b = self._swing(_si(energy), constants, _si(inside))
            middle, half = (a + b) / 2, (b - a) / 2
            value = _smooth(lambda s: half * cos(s) * f(A(middle + half * sin(s)), sqrt(disc(middle + half * sin(s)))),
                            -pi() / 2, pi() / 2, precision)
            Num.precision = precision
            return value + 0
        finally:
            Num.precision = old


def _smooth(f, a, b, precision):
    """An integral where f is a difference of nearly equal numbers at the ends, so it needs the digits
    that Num.precision has now."""
    digits = Num.precision

    def careful(x):
        old = Num.precision
        Num.precision = max(old, digits)
        try:
            return f(x)
        finally:
            Num.precision = old
    careful._names = ["x"]
    return integral(a, b, careful, precision=precision + 3)


def _edge(f, inside, direction, first=None):
    """The first place from here in this direction where f is no longer positive."""
    if not f(inside) > 0:
        raise ValueError(f"with this energy it can't be at {inside:.6}. Give another place as inside=")
    near, step = inside, first or max(abs(inside), Num(1)) / 64
    for _ in range(2000):
        far = near + direction * step
        try:
            value = f(far)
            stop = not value.is_real() or value <= 0
        except (ZeroDivisionError, ValueError):
            stop = True
        if stop:
            break
        near, step = far, step * Num("1.1")
    else:
        raise ArithmeticError("it doesn't turn around: it can get away with this energy")
    return _crossing(f, near, far)


def _crossing(f, near, far):
    """Where f goes from positive at near to something else at far, to Num.precision digits."""
    small = Num(10) ** (3 - Num.precision)
    fn = f(near)
    for k in range(20 * Num.precision):
        if abs(far - near) <= small * max(abs(near), abs(far), small):
            break
        middle = (near + far) / 2
        if k > 8:                                  # Newton from the side where f is fine
            h = (far - near) * Num(10) ** (-Num.precision // 3)
            slope = (f(near + h) - fn) / h
            if slope:
                guess = near - fn / slope
                wide = (far - near) * Num(10) ** -6
                guess += wide if k % 2 else -wide
                if min(near, far) < guess < max(near, far):
                    middle = guess
        try:
            v = f(middle)
            good = v.is_real() and v > 0
        except (ZeroDivisionError, ValueError):
            good = False
        if good:
            near, fn = middle, v
        else:
            far = middle
    return near
