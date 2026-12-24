"""The Euler-Lagrange equations of an integral, as formulas."""

from ..core.expressions import (
    Expr, _as_expr, _call, _diff, _Formula, _K, _REBUILD, _simplify, _text, _trace)
from ..core.vector import _is_function
from ..tensors.quotients import _Ring

__all__ = ["euler_lagrange"]


# ---------------------------------------------------------------------------
# L is a formula with unknown functions in it, like y(x) and derivative(y)(x).
# In the formula each of those is one piece, Expr("u", "y", ("x",), (1,), x): the
# name, its variables, how often it is differentiated by each of them, and where.
#
# To take the derivative of L by y'(x), that piece is swapped for a new variable,
# and swapped back afterwards. _diff by x itself gives the total derivative d/dx,
# because it knows the chain rule for unknown functions.
#
# If L has y(x), y'(x), ..., the equation for y is
#     dL/dy - d/dx dL/dy' + d2/dx2 dL/dy'' - ... = 0
# and with several variables, there is a term like that for each partial derivative.
# ---------------------------------------------------------------------------

def _swapped(t, find, memo):
    """Formula t with find(piece) in place of each piece where that isn't None."""
    if id(t) not in memo:
        new = find(t)
        if new is None:
            args = [_swapped(a, find, memo) if isinstance(a, Expr) else a for a in t.args]
            new = t if all(a is b for a, b in zip(args, t.args)) else \
                _REBUILD[t.op](*args) if t.op in _REBUILD else Expr(t.op, *args)
        memo[id(t)] = t, new
    return memo[id(t)][1]


def _unknowns(t, found, seen):
    """Every piece y(x), derivative(y)(x), ... in formula t, in order, as {key: piece}."""
    if id(t) not in seen:
        seen[id(t)] = t
        if t.op == "u":
            found.setdefault(t.key, t)
        for a in t.args:
            if isinstance(a, Expr):
                _unknowns(a, found, seen)
    return found


def _is_plain(piece):
    """Is it y(x) or u(x, t), and not something like y(2*x) or y(0)?"""
    inside = piece.args[3:]
    return all(a.op == "x" for a in inside) and len({a.args[0] for a in inside}) == len(inside)


def _tidy(t, count):
    """Formula t in these variables, in a form where it is 0 if it is always 0."""
    if t.op == "c":
        return t
    try:
        ring = _Ring(count, [t], slopes=0)
        return ring.formula(ring.quotient(t))
    except ValueError:                                     # it has something a ring can't hold
        return _simplify(t)


def _shortest(t, count, names):
    """Formula t in these variables, written as short as we can."""
    ways = [_simplify(t)]
    try:
        ring = _Ring(count, [t], slopes=0)
        q = ring.quotient(t)
        ways.append(ring.formula(q))
        for i, atom in enumerate(ring.atoms):              # y*sqrt(a)/a is y/sqrt(a)
            if q and atom and atom.base is not None and atom.degree == 2:
                inside = ring.formula(ring.quotient(atom.base))
                ways.append(_simplify(ring.formula(q * ring._variable(i)) / _call("sqrt", inside)))
    except ValueError:
        pass
    ways.reverse()
    return min(ways, key=lambda way: len(_text(way, names)[0]))


def _formula_of(f, what):
    """(formula, names of the variables)."""
    if not _is_function(f):
        raise TypeError(f"{what} must be a function, like lambda x: derivative(y)(x)**2, "
                        f"where y = UnknownFunction('y')")
    tree, names = _trace(f)
    if tree is None:
        raise ValueError(f"{what} can't be written as a formula: {_trace.why}")
    return tree, list(names)


def _renamed(f, names, what, places=()):
    """The formula of f, a number or a function of some of these variables, by name. If
    there is only one place, a function of one variable, like sin, can call it anything."""
    if not _is_function(f):
        tree = _as_expr(f)
        if tree is None:
            raise TypeError(f"{what} must be a number or a function")
        return tree
    tree, own = _formula_of(f, what)
    if len(own) == len(places) == 1 and own[0] not in names:
        own = [names[places[0]]]
    for name in own:
        if name not in names:
            raise ValueError(f"{what} has a variable {name}, but the integral only has "
                             f"{', '.join(names)}: use the same names")
    return _swapped(tree, lambda t: Expr("x", names.index(own[t.args[0]])) if t.op == "x" else None, {})


class _Lagrangian:
    """The formula L inside an integral, and what is what in it."""

    def __init__(self, L, vary=None):
        self.tree, self.names = _formula_of(L, "L")
        self._sort(vary)

    def _sort(self, vary):
        pieces = list(_unknowns(self.tree, {}, {}).values())
        if not pieces:
            raise ValueError("there is no unknown function in L. Make one with y = UnknownFunction('y')")
        there = list(dict.fromkeys(p.args[0] for p in pieces))
        if vary is not None:
            vary = vary.replace(",", " ").split() if isinstance(vary, str) else list(vary)
            for name in vary:
                if name not in there:
                    raise ValueError(f"there is no unknown function {name} in L, only {', '.join(there)}")
            if not vary:
                raise ValueError("vary needs at least one name")
        else:                              # those of all the variables: not V in V(y(x))
            plain = [p for p in pieces if _is_plain(p)]
            most = {a.args[0] for p in plain for a in p.args[3:]}
            vary = [name for name in there
                    if any(p.args[0] == name and len(p.args[3:]) == len(most) for p in plain)]
            if not vary:
                raise ValueError("L needs an unknown function of its variables, like y(x) in lambda x: y(x)**2")
        self.functions = {}                # name: its own piece, like y(x)
        for name in there:
            if name in vary:
                for p in pieces:
                    if p.args[0] == name:
                        self._add(name, p)
        self.places = sorted({a.args[0] for p in self.functions.values() for a in p.args[3:]})
        for name, p in self.functions.items():
            if len(p.args[3:]) != len(self.places):
                raise ValueError(f"the functions to find must all have the same variables, but {name} "
                                 f"doesn't have {', '.join(self.names[k] for k in self.places)}")

    def _add(self, name, piece):
        if not _is_plain(piece):
            raise ValueError(f"{name} must be used at its variables, like {name}(x), and not at "
                             f"other points like {name}(2*x) or {name}(0)")
        _, names, _, *inside = piece.args
        own = Expr("u", name, names, (0,) * len(names), *inside)
        if self.functions.setdefault(name, own).key != own.key:
            raise ValueError(f"{name} is used at two different points, but it must be the same one everywhere")

    @property
    def count(self):
        return len(self.names)

    def used(self, t):
        """The pieces of formula t that belong to the functions to find."""
        return [p for p in _unknowns(t, {}, {}).values() if p.args[0] in self.functions]

    def piece(self, name, orders):
        """The function of that name, differentiated orders[i] times by its input i."""
        own = self.functions[name]
        return Expr("u", name, own.args[1], tuple(orders), *own.args[3:])

    def raised(self, piece, k):
        """The derivative of a piece by variable k."""
        name, names, orders, *inside = piece.args
        return self.piece(name, [n + (a.args[0] == k) for n, a in zip(orders, inside)])

    def order(self, t):
        return max((sum(p.args[2]) for p in self.used(t)), default=0)

    def by(self, t, piece):
        """The derivative of formula t by one of its pieces, the others staying the same."""
        new = Expr("x", self.count)
        d = _diff(_swapped(t, lambda s: new if s.op == "u" and s.key == piece.key else None, {}),
                  {}, self.count)
        return _swapped(d, lambda s: piece if s.op == "x" and s.args[0] == self.count else None, {})

    def along(self, t, piece):
        """t, differentiated by the same variables as this piece was."""
        for n, a in zip(piece.args[2], piece.args[3:]):
            for _ in range(n):
                t = _diff(t, {}, a.args[0])
        return t

    def equation(self, t, name):
        """The left side of the Euler-Lagrange equation of formula t for this function."""
        out = _K(0)
        for p in self.used(t):
            if p.args[0] == name:
                term = self.along(self.by(t, p), p)
                out = out - term if sum(p.args[2]) % 2 else out + term
        return out

    def tidy(self, t):
        return _tidy(t, self.count)

    def formula(self, t):
        return _Formula(_shortest(t, self.count, self.names), self.names)


def _listed(rules):
    if rules is None:
        return []
    return list(rules) if isinstance(rules, (list, tuple)) else [rules]


def _multipliers(count, taken):
    """Names for the Lagrange multipliers: mu, or mu1, mu2, ..."""
    names = ["mu"] if count == 1 else [f"mu{i + 1}" for i in range(count)]
    for name in names:
        if name in taken:
            raise ValueError(f"{name} is the name of a Lagrange multiplier, so choose another name for yours")
    return names


def _with_multipliers(L, vary, zero, fixed):
    """The _Lagrangian of L + mu*(the constraints), and the names of the multipliers of
    zero, which are functions, and of fixed, which are constants."""
    action = _Lagrangian(L, vary)
    zero, fixed = _listed(zero), _listed(fixed)
    if not zero and not fixed:
        return action, [], []
    taken = set(action.names) | {p.args[0] for p in _unknowns(action.tree, {}, {}).values()}
    names = _multipliers(len(zero) + len(fixed), taken)
    tree, vary, known = action.tree, list(action.functions), list(action.names)
    places = [Expr("x", k) for k in action.places]
    inside = tuple(action.names[k] for k in action.places)
    for name, f in zip(names, zero):
        mu = Expr("u", name, inside, (0,) * len(places), *places)
        tree = tree + mu * _renamed(f, known, "a constraint", action.places)
    for name, f in zip(names[len(zero):], fixed):
        tree = tree + Expr("x", action.count) * _renamed(f, known, "a constraint", action.places)
        action.names.append(name)
    action.tree, action.functions = tree, {}
    action._sort(vary + names[:len(zero)])
    return action, names[:len(zero)], names[len(zero):]


def euler_lagrange(L, zero=None, fixed=None, vary=None):
    """The Euler-Lagrange equations: when is the integral of L smallest or largest?

    More exactly, they say what an unknown function must obey so that the integral of L doesn't
    change when the function changes a little.

    Parameters
    ----------
    L : function
        A function of the variables, made with UnknownFunctions and their derivatives. Variables
        that no unknown function has are constants.
    zero : function or list of function, optional
        What must be 0 everywhere, such as ``lambda t: x(t)**2 + y(t)**2 - 1``. The answer then
        has a new unknown function mu in it, the Lagrange multiplier.
    fixed : function or list of function, optional
        What must keep the same integral, such as the length of a rope. The answer then has a
        new constant mu, its last variable.
    vary : str, optional
        Which functions to look for, like "x, y". You need it if L also has functions that are
        given.

    Returns
    -------
    function or dict
        What must be 0. It prints as a formula. With several unknown functions, you get a
        formula for each name.

    Raises
    ------
    ValueError
        If L has no unknown function, or can't be written as a formula.
    TypeError
        If L isn't a function.

    See Also
    --------
    UnknownFunction : How to make the functions in L.
    extremal : Finds the function itself, as numbers.
    conserved_quantities : What stays the same along the solutions.

    Notes
    -----
    L can have higher derivatives, and functions of several variables. Then you get a partial
    differential equation. With more than one constraint, the multipliers are mu1, mu2, ..., first
    those of zero.

    An unknown function of something else, like V in V(q(t)), counts as given. All variables and
    functions are taken to be real.

    Examples
    --------
    The answer means y'' = y:

    >>> y = UnknownFunction("y")
    >>> euler_lagrange(lambda x: derivative(y)(x)**2 + y(x)**2)
    lambda x: 2*(y(x) - derivative(y, 2)(x))

    A mass on a spring, with constants m and k:

    >>> q = UnknownFunction("q", "t")
    >>> euler_lagrange(lambda t, m, k: m*derivative(q)(t)**2/2 - k*q(t)**2/2)
    lambda t, m, k: -(m*derivative(q, 2)(t) + k*q(t))

    The wave equation:

    >>> u = UnknownFunction("u", "x, t")
    >>> euler_lagrange(lambda x, t: partial(u, "t")(x, t)**2 - partial(u, "x")(x, t)**2)
    lambda x, t: 2*(partial(u, "x", "x")(x, t) - partial(u, "t", "t")(x, t))
    """
    action, multipliers, _ = _with_multipliers(L, vary, zero, fixed)
    out = {name: action.formula(action.equation(action.tree, name)) for name in action.functions}
    return out if len(out) > 1 or multipliers else next(iter(out.values()))
