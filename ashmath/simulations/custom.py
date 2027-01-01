"""CustomSimulation: your own equations with units, sliders, and switches from one formula to another."""

import time
from array import array

from ..constants.physical import PhysicalConstant
from ..core import float_functions as floats
from ..core.num import Num
from ..core.vector import Vector
from ..physics.equations import physics_equation, PhysicsEquation
from ..physics.quantities import Quantity
from ..physics.unit_table import dimension, factor, is_offset, read, si_units, write
from ..plotting.plot import Plot
from . import kernels, rules as r
from .engine import _Chart, _window, Simulation
from .inputs import remembered
from .showing import _BodiesLayer, _ChartLayer, _ColorsLayer, _joined, _LinesLayer, _trails

__all__ = ["CustomSimulation"]

_COLORS = "#d55e00", "#0072b2", "#009e73", "#cc79a7", "#b07d00", "#56b4e9", "#6b4fa0"
_MOST_EVENTS = 20000


class _Given:
    """A number with its unit: how it's shown, and what it is in SI units."""

    def __init__(self, value):
        if isinstance(value, str):
            value = Quantity(value)
        elif isinstance(value, PhysicalConstant):
            value = Quantity(value)
        self.units = {}
        if isinstance(value, Quantity):
            self.units = value._units
            value = value._value
        self.shown = float(Num(value))
        if not floats.isfinite(self.shown):
            raise ValueError("a value must be a finite number")
        self._scale()

    def _scale(self):
        self.dim = dimension(self.units)
        self.factor, self.offset = float(factor(self.units)), 0.0
        if is_offset(self.units):
            self.offset = float(Quantity("0 " + write(self.units)).to("K").value)
        self.si = self.shown * self.factor + self.offset
        self.unit = write(self.units)

    def in_si(self, shown):
        return shown * self.factor + self.offset

    def to_shown(self, si):
        return (si - self.offset) / self.factor

    @classmethod
    def of_dim(cls, dim):
        """The usual SI unit for this."""
        made = cls(0)
        made.units = si_units(dim) if dim is not None else {}
        made._scale()
        return made


def _is_number(value):
    """A number, with or without a unit, and not a formula."""
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        try:
            Quantity(value)
        except (ValueError, TypeError):
            return False
        return True
    return isinstance(value, (int, float, Num, PhysicalConstant)) or isinstance(value, Quantity) and not isinstance(value._value, Vector)


def _parts_of(value):
    if isinstance(value, Quantity):
        return [value[k] for k in range(len(value))]
    return list(value)


def _is_list(value):
    return isinstance(value, (list, Vector, array)) or isinstance(value, Quantity) and isinstance(value._value, Vector)


class CustomSimulation(Simulation):
    """A simulation of your own equations. They are written as text, and can have units.

    Parameters
    ----------
    rules : list
        The equations, like ["x' = v", "m*v' = -k*x"]. A ' means how fast something changes, and '' how fast that changes. They can come in
        any order, and don't need to be solved for anything. The name of an equation of physics works too, such as "hookes law", or
        ("hookes law", {"F": "F_spring"}) to give its letters other names.
    start : dict
        What changes, and what it is at the start: {"x": "1 m", "v": 0}. A list is a vector: {"r": ["1 au", "0 au"]}.
    bodies : int, optional
        How many bodies there are. Then a list has one for each of them.
    space : dict, optional
        For fields, such as the temperature along a rod: {"x": ("0 m", "2 m", 100)} is from where to where, and in how many places. It can have
        an x and a y. A field starts as a formula with x, or as a function.
    edges : str or dict, optional
        What a field does at the ends of the space: "fixed" keeps what it has there at the start, "free" lets nothing through, and with
        "around" it comes in again on the other side. Or one for each: {"T": "free"}.
    events : dict, optional
        What happens at the moment when something gets true: {"y < 0": "v = -0.8*v"}. It can be a list of several, and "stop" stops.
    pace : number or str, optional
        How much time passes in the simulation for each second that you watch, like "1 day".
    **values : optional
        What the other letters are:

        - k="5 N/m" is a value,
        - k=("5 N/m", 0, 20) has a slider from 0 to 20 N/m,
        - F="-k*x" is a formula,
        - F={"spring": "-k*x", "magnet": "-k/x^2"} has a switch, which changes the formula,
        - wind=True has a box to tick, and is 1 or 0 in a formula,
        - V=lambda x: exp(-x**2) is a function, for V(x) in a formula.

        A switch can also change whole equations. Put its name into the rules, and give it equations.

    Raises
    ------
    ValueError
        If an equation can't be read, something is missing, or the units don't fit.

    See Also
    --------
    Simulation : From a function in Python. It explains what all simulations can do.
    physics_equations : Finds the equations of physics that you can use.
    PhysicsEquation : Solves one equation for a letter.
    ForceSimulation, SpringSimulation, GravitySimulation : Ready ones.

    Notes
    -----
    **Formulas.** They use + - * / and ^ (or ``**``), and all usual functions, such as sqrt, exp, ln, sin and abs. ``t`` is the time. Constants of
    nature, like g, G, c, e, h, hbar, k_B, epsilon_0, mu_0, m_e and m_p, have their value if you don't give them another one. ``a if x < 0 else b``
    chooses.

    **Vectors.** ``r_x`` or ``r.x`` is a part of r. There are dot(a, b), cross(a, b), unit(a), and abs(a) for the length. [a, b] makes one.

    **Several bodies.** ``r_j`` is that of another body, and sum(...) with it adds up all others:
    "r'' = sum(G*m_j*(r_j - r)/abs(r_j - r)^3)". Without a _j, sum adds up all bodies. ``i`` is the number of a body, from 1.

    **Fields.** d(f, x) is a derivative by place, d(f, x, 2) the second one, and there are laplacian(f), grad(f), div(v) and curl(v).
    mean(f) and integral(f) are over the
    whole space. More places are more exact, but take much more work.

    **Units.** They are checked before it starts, so that "m*v' = -k*x^2" is an error if k is in N/m. Without any units, nothing is checked.
    An angle without a unit is in radians.

    ``s["E"]`` is what something is now, for any formula, and ``s["k"] = "7 N/m"`` changes a value, a switch or the state. ``chart`` takes
    any formulas. ``draw`` shows balls, lines, springs, arrows and fields. Without it, vectors and fields are shown as they are, and for
    plain numbers there is a chart. A ball at a place that is a part of the state can be dragged.

    All of it is worked out with Dormand and Prince's method, with steps that fit so that each one is right to about 9 digits.
    With C++ this is fast. It can take long when some of it is much faster than what you want to see.

    CustomSimulation.spring, bouncing, three_bodies, tunneling and heated_rod make some to start with, and
    ``print(s.program())`` shows how they are written.

    Examples
    --------
    A weight on a spring, with a slider for the spring and a switch for what slows it down:

    >>> s = CustomSimulation(["x' = v", "m*v' = -k*x + friction", "E = m*v^2/2 + k*x^2/2"], {"x": "10 cm", "v": "0 m/s"},
    ...                      m="2 kg", k=("8 N/m", 0, 20), c="1 kg/s", friction={"none": "0 N", "oil": "-c*v"})
    >>> s.run(pi()/2)
    <CustomSimulation: x = -10 cm, v = 0 m/s at t = 1.571 s>
    >>> s["E"]
    Quantity('0.04 J')
    >>> s.friction = "oil"
    >>> s["E"] > s.run(5)["E"]
    True

    The Moon around the Earth, for a week:

    >>> s = CustomSimulation(["r'' = -G*M*r/abs(r)^3"], {"r": ["384400 km", "0 km"], "r'": ["0 m/s", "1022 m/s"]}, M=earth_mass, pace="1 day")
    >>> s.run("7 days")
    <CustomSimulation: r = (-1.102e+04, 3.871e+05) km, r' = (-1014, -21.49) m/s at t = 7 days>
    """

    _kept = ("_state", "_flags", "_stopped", "_numbers")
    _reserved = ("rules", "start", "bodies", "space", "edges", "events", "pace")

    def __init__(self, rules, start, bodies=None, space=None, edges="fixed", events=None, pace=1, **values):
        self._told = dict(rules=rules, start=start, bodies=bodies, space=space, edges=edges, events=events, pace=pace, values=values)
        self.time, self._stopped, self._programs = 0.0, False, {}
        if bodies is not None and (isinstance(bodies, bool) or not isinstance(bodies, int) or not 1 <= bodies <= 300):
            raise ValueError("bodies must be a whole number from 1 to 300")
        if not isinstance(start, dict) or not start:
            raise TypeError('start must say what changes, like {"x": "1 m"}')
        self._count, self._functions, self._formulas = bodies or 0, {}, {}
        self._switches, self._numbers, self._values = {}, array("d"), {}      # _values: name: (place, parts, per body?, dim), its unit
        self._with_units = False
        self._own = {name.partition("'")[0] for name in [*start, *values, *(space or {})]}
        self._axes(space)
        for name, value in values.items():
            self._read_value(name, value)
        self._rules = self._read_rules(rules)
        self._read_start(start)
        self._edges = self._read_edges(edges)
        self._events = self._read_events(events)
        self._settle()
        pace = _Given(pace)
        if pace.units and pace.dim != r._SECOND:
            raise ValueError("the pace must be a time")
        self._time_unit = (pace.factor, "days" if pace.unit == "day" else pace.unit) if pace.units else (1.0, "s" if self._with_units else "")
        self._try_switches()
        self._first_state()
        self._specs, self._main, self._trails = [], None, None
        self._flags = self._first_flags()
        self._begin(pace.si)
        self._main = _Chart(self, self._own_numbers())
        self._main.write_down()

    # ---- reading what the user wrote ----

    def _check_name(self, name):
        if not name.isidentifier() or "__" in name or name.startswith("_"):
            raise ValueError(f"{name!r} can't be a name, use something like 'k'")
        if name == "speed" or name in ("t", "pi", "i") or name in r._ONE or name in r._SEVERAL or name.endswith("_j"):
            raise ValueError(f"{name} means something else already, so use another letter")
        if hasattr(type(self), name):
            raise ValueError(f"{name} is something that simulations can do, so use another name")

    def _axes(self, space):
        self._space = {}
        for name, given in (space or {}).items():
            if name not in ("x", "y") or not isinstance(given, (tuple, list)) or len(given) != 3:
                raise ValueError('the space must be like {"x": ("0 m", "1 m", 100)}, with x and perhaps y')
            low, high, n = _Given(given[0]), _Given(given[1]), given[2]
            low.units, high.units = low.units or high.units if low.shown == 0 else low.units, high.units or low.units
            low._scale(), high._scale()
            if low.dim != high.dim or not low.si < high.si:
                raise ValueError(f"{name} must go from a lower to a higher place, in the same kind of unit")
            if isinstance(n, bool) or not isinstance(n, int) or not 3 <= n <= 2000:
                raise ValueError("the number of places must be a whole number from 3 to 2000")
            self._with_units |= bool(high.units)
            self._space[name] = low, high, n
        if floats.prod(n for _, _, n in self._space.values()) > 40000:
            raise ValueError("there can be at most 40000 places in all")
        if self._space and "x" not in self._space:
            raise ValueError("a space with one direction needs to call it x")
        if self._space and self._count:
            raise ValueError("a simulation has bodies or a space, not both")

    def _new_value(self, name, numbers, parts=0, each=False):
        """Keep numbers that are all in the same kind of unit."""
        kinds = {g.dim for g in numbers if g.shown or g.units}
        if len(kinds) > 1:
            raise ValueError(f"the numbers of {name} have different kinds of units")
        first = next((g for g in numbers if g.units), numbers[0])
        self._with_units |= bool(first.units)
        self._values[name] = (len(self._numbers), parts, each, first.dim), first
        self._numbers.extend([g.si if g.units else first.in_si(g.shown) for g in numbers])

    def _read_value(self, name, value):
        self._check_name(name)
        if isinstance(value, bool):
            self._new_value(name, [_Given(int(value))])
            self._add_switch(name, ["off", "on"], int(value))
        elif isinstance(value, dict):
            if len(value) < 2:
                raise ValueError(f"the switch {name} needs two formulas or more to choose from")
            self._switches[name] = {str(k): v for k, v in value.items()}
            self._add_switch(name, list(self._switches[name]), 0)
        elif isinstance(value, tuple):
            if not 1 <= len(value) <= 4 or not all(_is_number(v) for v in value):
                raise ValueError(f'{name} gets a slider from its value, the lowest and the highest one, like ("5 N/m", 0, 20). A vector is a list: [1, 2]')
            self._new_value(name, [_Given(value[0])])
            unit = self._values[name][1]
            unit.units = unit.units or next((g.units for g in map(_Given, value[1:3]) if g.units), {})
            unit._scale()
            self._with_units |= bool(unit.units)
            place = self._values[name][0]
            self._values[name] = (*place[:3], unit.dim), unit
            self._slider(name, unit.shown, *[self._in_unit(v, unit, name) for v in value[1:]])
            self._sliders[name].unit = unit.unit
            self._numbers[place[0]] = unit.si
        elif callable(value) and not isinstance(value, PhysicalConstant):
            self._functions[name] = r.own_function(name, value)
        elif _is_number(value):
            self._new_value(name, [_Given(value)])
        elif isinstance(value, str):
            self._formulas[name] = value
        elif _is_list(value):
            self._read_list(name, value)
        else:
            raise TypeError(f"{name} must be a number, a text, a tuple for a slider, a dict for a switch, or a list for a vector")

    def _add_switch(self, name, choices, value):
        self._slider(name, value, 0, len(choices) - 1, 1)
        self._sliders[name].choices = choices

    def _in_unit(self, value, unit, name):
        """value as a number in this unit."""
        given = _Given(value)
        if not given.units:
            return given.shown
        if given.dim != unit.dim:
            raise ValueError(f"{name} must be in {unit.unit or 'plain numbers'}, not {given.unit}")
        return unit.to_shown(given.si)

    def _rows(self, name, value):
        """(numbers, parts of a vector, one for each body?) of a list."""
        items = _parts_of(value)
        if not self._count:
            if len(items) not in (2, 3):
                raise ValueError(f"{name} is a list, which is a vector, so it needs 2 or 3 parts. For several bodies, say bodies={len(items)}")
            return items, len(items), False
        if len(items) != self._count:
            raise ValueError(f"{name} needs one for each of the {self._count} bodies, not {len(items)}")
        if _is_list(items[0]) or isinstance(items[0], tuple):
            rows = [_parts_of(v) for v in items]
            if len(rows[0]) not in (2, 3) or any(len(row) != len(rows[0]) for row in rows):
                raise ValueError(f"the vectors of {name} need 2 or 3 parts")
            return [v for row in rows for v in row], len(rows[0]), True
        return items, 0, True

    def _read_list(self, name, value):
        items, parts, each = self._rows(name, value)
        if not all(map(_is_number, items)):
            raise ValueError(f"{name} must have numbers in it")
        self._new_value(name, [_Given(v) for v in items], parts, each)

    def _read_rules(self, rules):
        """A list of equations as text, or the names of switches."""
        rules = [rules] if isinstance(rules, (str, PhysicsEquation)) else list(rules)
        out = []
        for rule in rules:
            if isinstance(rule, str) and rule.strip() in self._switches:
                out.append(rule.strip())
            else:
                out.append(self._read_equation(rule))
        self._whole = {name for name in out if isinstance(name, str)}
        for name, choices in self._switches.items():
            for key, given in choices.items():
                if name in self._whole:
                    given = [given] if isinstance(given, (str, tuple, PhysicsEquation)) else list(given)
                    choices[key] = [self._read_equation(g) for g in given]
                elif isinstance(given, str) and "=" in given.replace("<=", "").replace(">=", ""):
                    raise ValueError(f"{name} switches between equations, so put {name!r} into the rules")
                elif _is_number(given):
                    number = _Given(given)
                    self._with_units |= bool(number.units)
                    choices[key] = ("quantity", number.si, number.dim)
                else:
                    choices[key] = self._parse(given)
        self._formulas = {name: self._parse(text) for name, text in self._formulas.items()}
        return out

    def _parse(self, given):
        """A formula, a number with a unit, or a list of those, as a tree."""
        if isinstance(given, (list, tuple)):
            return ("list", *[self._parse(v) for v in given])
        if _is_number(given):
            number = _Given(given)
            return ("quantity", number.si, number.dim) if number.units else ("number", Num(number.si))
        if not isinstance(given, str):
            raise TypeError(f"a formula must be text, not {given!r}")
        return self._noticed(r.parse(given, self._functions, self._own))

    def _read_equation(self, rule):
        """(left, right, text)."""
        new = {}
        if isinstance(rule, tuple) and len(rule) == 2 and isinstance(rule[1], dict):
            rule, new = rule
        if isinstance(rule, str) and "=" not in rule:
            rule = physics_equation(rule)
        if isinstance(rule, PhysicsEquation):
            sides = (rule._left, rule._right) if rule._left is not None else r.equation(rule.formula, self._functions)
            wrong = [n for n in new if n not in [name.partition("__")[0] for side in sides for name in r.names(side)]]
            if wrong:
                raise ValueError(f"there is no {wrong[0]} in {rule.formula}")
            new = {letter: self._parse(text) for letter, text in new.items()}
            left, right = (r.replaced(side, new) for side in sides)
            return left, right, rule.formula
        if not isinstance(rule, str):
            raise TypeError(f"a rule must be text like \"x' = v\", or an equation, not {rule!r}")
        return (*map(self._noticed, r.equation(rule, self._functions, self._own)), rule)

    def _noticed(self, tree):
        """The same tree. If something in it has a unit, then all of them are checked."""
        waiting = [tree] if "_state" not in self.__dict__ else []
        while waiting:
            some = waiting.pop()
            self._with_units |= some[0] == "quantity" and some[2] != r.PLAIN
            waiting += [part for part in some[1:] if isinstance(part, tuple) and part and isinstance(part[0], str)]
        return tree

    def _read_start(self, start):
        """The variables, with what they are at the start."""
        self._start, orders = {}, {}
        for name, given in start.items():
            name = r._named(name)
            base, _, primes = name.partition("__")
            self._check_name(base)
            self._start[name] = given
            orders[base] = max(orders.get(base, 0), int(primes or 0) + 1)
        for name in orders:
            if name in self._values or name in self._formulas or name in self._switches or name in self._space:
                raise ValueError(f"{name} is there twice")
            if name not in self._start:
                raise ValueError(f"start also needs {name}")
        used = []
        for rule in self._rules + [e for name in self._whole for choice in self._switches[name].values() for e in choice]:
            if not isinstance(rule, str):
                used += r.names(rule[0]) + r.names(rule[1])
        for name in used:                                     # what x'' stands for needs x' in the state
            base, _, primes = name.partition("__")
            if base not in orders and base[-2:] in ("_x", "_y", "_z", "_j"):
                base = base[:-2]
            if primes and base in orders:
                orders[base] = max(orders[base], int(primes))
        self._variables, self._units_of = [], {}
        for name, order in orders.items():
            given = self._start[name]
            numbers, parts, each = [given], 0, bool(self._count)
            if self._is_field(given):
                variable = r.Variable(name, 0, None, field=True, order=order)
                unit = _Given(0)
            else:
                if _is_list(given):
                    numbers, parts, each = self._rows(name, given)
                    each = bool(self._count)
                units = [_Given(v) for v in numbers if _is_number(v)]
                unit = next((g for g in units if g.units), units[0] if units else _Given(0))
                if any(g.dim != unit.dim for g in units if g.shown or g.units):
                    raise ValueError(f"the numbers of {name} at the start have different kinds of units")
                if len(units) < len(numbers) and not unit.units:
                    unit = None                               # from a formula, whose unit comes later
                variable = r.Variable(name, parts, unit and unit.dim, bodies=each, order=order)
                self._with_units |= bool(unit and unit.units)
            self._variables.append(variable)
            self._units_of[name] = unit
            for k in range(1, order):
                given = self._start.get(f"{name}__{k}")
                numbers = _parts_of(given) if _is_list(given) or isinstance(given, tuple) else [given]
                numbers = [w for v in numbers for w in (_parts_of(v) if _is_list(v) or isinstance(v, tuple) else [v])]
                found = next((g for g in (_Given(v) for v in numbers if v is not None and _is_number(v)) if g.units), None)
                self._units_of[f"{name}__{k}"] = found
                self._with_units |= found is not None

    def _is_field(self, given):
        if callable(given) and not isinstance(given, PhysicalConstant):
            if not self._space:
                raise ValueError("a start that is a function needs a space")
            return True
        return bool(self._space) and isinstance(given, str) and not _is_number(given) and \
            any(n in self._space for n in r.names(self._parse(given)))

    def _read_edges(self, edges):
        given = edges if isinstance(edges, dict) else {v.name: edges for v in self._variables}
        for name, edge in given.items():
            if edge not in ("fixed", "free", "around"):
                raise ValueError(f'edges must be "fixed", "free" or "around", not {edge!r}')
            if name not in [v.name for v in self._variables]:
                raise ValueError(f"there is no field {name}")
        return given

    def _read_events(self, events):
        out = []
        for text, actions in (events or {}).items():
            tree, made = r.condition(text, self._functions, self._own), []
            for action in [actions] if isinstance(actions, str) else actions:
                if action.strip() == "stop":
                    made.append("stop")
                    continue
                left, right = r.equation(action, self._functions, self._own)
                if left[0] == "part" and left[1][0] == "name":
                    left = ("name", f"{left[1][1]}_{'xyz'[left[2]]}")
                if left[0] != "name":
                    raise ValueError(f"an event sets one name, like \"v = 0\", not {action!r}")
                made.append((left[1], right))
            out.append((tree, made, text))
        return out

    # ---- putting it together ----

    def _choice(self):
        """Which way the switches between formulas are now."""
        return tuple(int(round(self._sliders[name]._value)) for name in self._switches)

    def _settle(self):
        """Find out which variables are fields, and where all of them are in the state."""
        for _ in range(len(self._variables) + 1):
            changed = False
            for choice in self._some_choices():
                world = self._world(choice)
                for v in self._variables:
                    name = f"{v.name}__{v.order}"
                    needs = world.needs(("name", name))
                    if "cell" in needs and not v.field:
                        v.field = changed = True
                    if "j" in needs or "i" in needs and not v.bodies:
                        raise ValueError(f"the equation for {v.name} has a _j that isn't inside of sum()")
            if not changed:
                return

    def _some_choices(self):
        """The usual one, and those where one switch is another way."""
        usual = self._choice()
        yield usual
        for k, name in enumerate(self._switches):
            for other in range(len(self._switches[name])):
                if other != usual[k]:
                    yield usual[:k] + (other,) + usual[k + 1:]

    def _world(self, choice):
        axes = {}
        for name, (low, high, n) in self._space.items():
            axes[name] = low.si, (high.si - low.si) / (n if "around" in self._edges_now() else n - 1), n, low.dim if low.units else high.dim
        world = r.World(self._variables, {name: about for name, (about, _) in self._values.items()}, axes, self._count, self._edges_now(),
                        self._functions)
        world.arrange()
        world.rules.update(self._formulas)
        equations = []
        for (name, choices), k in zip(self._switches.items(), choice):
            if name not in self._whole:
                world.rules[name] = list(choices.values())[k]
        for rule in self._rules:
            if isinstance(rule, str):
                equations += list(self._switches[rule].values())[choice[list(self._switches).index(rule)]]
            else:
                equations.append(rule)
        r.solve(world, equations)
        for v in self._variables:
            if not world.is_known(f"{v.name}__{v.order}"):
                raise ValueError(f"say how {v.name} changes, with an equation for {v.name}'")
        return world

    def _edges_now(self):
        return self.__dict__.get("_edges", {}) if isinstance(self.__dict__.get("_edges"), dict) else {}

    def _try_switches(self):
        """See mistakes in any choice now, and find the units of what has no unit yet."""
        for choice in self._some_choices():
            world = self._world(choice)
            work = r.Work(world, r.Units() if self._with_units else r.NoUnits())
            if self._with_units:
                self._find_units(world, work)
            for v in self._variables:
                name = f"{v.name}__{v.order}"
                found = self._explained(lambda: work.of(("name", name), self._somewhere(world)), name, world)
                parts = len(found) if isinstance(found, list) else 0
                if parts != v.parts and not (v.parts and _is_zero(found)):
                    raise ValueError(f"{v.name} is {_kind(v.parts)}, but the equation for {r.nice(name)} gives {_kind(parts)}")
                if self._with_units and v.dim is not None:
                    want = tuple(a - v.order * b for a, b in zip(v.dim, r._SECOND))
                    for one in found if parts else [found]:
                        if one.value != 0 and one.powers is not None and one.powers != want:
                            raise ValueError(f"{r.nice(name)} must be in {r.unit_text(want)}, but {self._text_about(name)} gives {r.unit_text(one.powers)}")
            for name in list(world.rules):                    # also those that nothing else needs
                self._explained(lambda name=name: work.of(("name", name), self._somewhere(world)), name, world)
            for tree, actions, text in self._events:
                try:
                    if isinstance(work.of(tree, self._somewhere(world)), list):
                        raise ValueError("it compares vectors")
                    for action in actions:
                        if action != "stop":
                            self._target(world, action[0])
                            work._each("-", work.of(("name", action[0]), self._somewhere(world)), work.of(action[1], self._somewhere(world)))
                except ValueError as problem:
                    raise ValueError(f"in the event {text!r}: {problem}") from None

    def _explained(self, work_out, name, world):
        try:
            return work_out()
        except r.UnitProblem as problem:
            raise ValueError(f"the units don't fit in {self._text_about(name)}: {problem}") from None
        except ValueError as problem:
            raise ValueError(f"in {self._text_about(name)}: {problem}") from None

    def _text_about(self, name):
        choice = self._choice()
        for rule in self._rules:
            for equation in ([rule] if not isinstance(rule, str) else list(self._switches[rule].values())[choice[list(self._switches).index(rule)]]):
                if name in r.names(equation[0]) + r.names(equation[1]):
                    return repr(equation[2])
        return f"the formula for {r.nice(name)}"

    def _somewhere(self, world):
        return 0, 1 if self._count > 1 else None, tuple(2 * (c[2] // 2) for c in world.coordinates.values())

    def _find_units(self, world, work):
        """What starts from a formula or a function has the unit that this gives, or else the one that its equation asks for."""
        for v in self._variables:
            given = self._start[v.name]
            if v.dim is None and not callable(given) and not _is_list(given):
                try:
                    found = work.of(self._parse(given), self._somewhere(world))
                    if found.powers is not None and found.value != 0:
                        v.dim = found.powers
                except (ValueError, AttributeError):
                    pass
        for _ in self._variables:                             # x' = v tells about v, once x is known
            for v in self._variables:
                if v.dim is not None:
                    continue
                for other in self._variables:
                    tree = world.rules.get(f"{other.name}__{other.order}")
                    if other.dim is not None and tree == ("name", v.name):
                        v.dim = tuple(a - other.order * b for a, b in zip(other.dim, r._SECOND))
        for v in self._variables:
            if self._units_of[v.name] is None or not self._units_of[v.name].units:
                self._units_of[v.name] = _Given.of_dim(v.dim)

    def _made(self):
        """(world, work, the program for the kernels) for the switches as they are."""
        choice = self._choice()
        if choice not in self._programs:
            world = self._world(choice)
            work = r.Work(world, r.Steps())
            places = [()]
            for n in (c[2] for c in world.coordinates.values()):
                places = [p + (2 * k,) for p in places for k in range(n)]
            outputs = [None] * world.size
            for v in self._variables:
                parts = max(1, v.parts)
                held = v.field and self._edges.get(v.name, "fixed") == "fixed"
                for primes in range(v.order):
                    name = f"{v.name}__{primes + 1}"
                    for i in range(self._count if v.bodies else 1):
                        for c, place in enumerate(places if v.field else [places[len(places) // 2]]):
                            at = v.start + primes * v.each + parts * (i if v.bodies else c)
                            if held and any(p in (0, 2 * (n - 1)) for p, (_, _, n, _) in zip(place, world.coordinates.values())):
                                found = work._number(0)
                            else:
                                found = work.of(("name", name), (i, None, place))
                            outputs[at:at + parts] = found if isinstance(found, list) else [found] * parts
            events = [work.of(tree, (i, None, _middle(world))) for tree, _, _ in self._events for i in self._bodies_of(world, tree)]
            program = work.a.made(outputs + events, world.size, self._numbers, world.groups)
            self._programs[choice] = world, work, program
            self._check_straight(work, world)
        return self._programs[choice]

    def _bodies_of(self, world, tree):
        return range(self._count) if "i" in world.needs(tree) else [0]

    def _check_straight(self, work, world):
        checks = [pair for together in work.systems.values() for pair in together.checks]
        if checks and "_state" in self.__dict__:
            program = work.a.made([a for pair in checks for a in pair], world.size, self._numbers)
            found = kernels._numbers(kernels.rule_values(self._with_values(program), self.time, self._state.tobytes()))
            for a, b in zip(found[::2], found[1::2]):
                if abs(a - b) > 1e-6 * max(abs(a), abs(b)):
                    some = ", ".join(r.nice(n) for n in next(iter(work.systems)))
                    raise ValueError(f"{some} can't be worked out from these equations, because they are inside of a power or a function. "
                                     "Turn the equations around yourself")

    def _with_values(self, program):
        """The program with the values as they are now, and those of the sliders."""
        for name, slider in self._sliders_now().items():
            if name in self._values:
                (place, *_), unit = self._values[name]
                self._numbers[place] = unit.in_si(slider._value)
        steps, still, values, outputs, groups = program
        return steps, still, self._numbers.tobytes() + values[8 * len(self._numbers):], outputs, groups

    def _first_state(self):
        """The state at the start, from numbers, formulas and functions."""
        world = self._world(self._choice())
        self._state, waiting = array("d", [0.0]) * world.size, []
        for v in self._variables:
            for primes in range(v.order):
                name = f"{v.name}__{primes}" if primes else v.name
                given = self._start.get(name)
                start, unit = v.start + primes * v.each, self._units_of[name]
                if unit is None or not unit.units:
                    base = self._units_of[v.name]
                    if primes == 1 and base.unit and v.dim == r.PLAIN:      # an angle, so that is deg/s
                        unit = self._units_of[name] = _Given(f"1 {base.unit}/s")
                    else:
                        unit = self._units_of[name] = _Given.of_dim(v.dim and tuple(a - primes * b for a, b in zip(v.dim, r._SECOND)))
                if given is not None:
                    waiting.append((v, name, given, start, unit))
        later = []
        for v, name, given, start, unit in waiting:
            if callable(given) and not isinstance(given, PhysicalConstant):
                for c, place in enumerate(self._cell_places()):
                    found = given(*[Num(p) for p in place])
                    self._state[start + c] = self._start_number(found, unit, name)
            elif _is_list(given) or isinstance(given, tuple):
                items, parts, each = self._rows(name, list(given) if isinstance(given, tuple) else given)
                if parts != v.parts:
                    raise ValueError(f"{r.nice(name)} must be {_kind(v.parts)}, as {v.name} is")
                items = items if each == v.bodies else items * self._count
                for k, item in enumerate(items):
                    if _is_number(item):
                        self._state[start + k] = self._start_number(item, unit, name)
                    else:
                        later.append((start + k, self._parse(item), [(k // max(1, parts), None)], name, 1, 0))
            elif _is_number(given):
                value = self._start_number(given, unit, name)
                if v.parts and value:
                    raise ValueError(f"{r.nice(name)} must be a vector, like [{', '.join(['0'] * (v.parts - 1) + ['1'])}]")
                self._state[start:start + v.each] = array("d", [value]) * v.each
            else:
                each = range(self._count) if v.bodies else [0]
                later.append((start, self._parse(given), [(i, None) for i in each], name, max(1, v.parts), v.field))
        for start, tree, bodies, name, parts, field in later:
            work = r.Work(world, r.Steps())
            places = [()]
            for n in (c[2] for c in world.coordinates.values()):
                places = [p + (2 * k,) for p in places for k in range(n)]
            outputs = []
            for i, j in bodies:
                for place in places if field else [places[len(places) // 2]]:
                    found = work.of(tree, (i, j, place))
                    outputs += found if isinstance(found, list) else [found]
            if len(outputs) != parts * len(bodies) * (len(places) if field else 1):
                raise ValueError(f"the start of {r.nice(name)} must be {_kind(parts if parts > 1 else 0)}")
            found = kernels.rule_values(self._with_values(work.a.made(outputs, world.size, self._numbers)), 0.0, self._state.tobytes())
            self._state[start:start + len(outputs)] = kernels._numbers(found)
        if not all(map(floats.isfinite, self._state)):
            raise ValueError("something at the start isn't a finite number")
        self._made()

    def _start_number(self, given, unit, name):
        given = _Given(given)
        if not given.units:
            return unit.in_si(given.shown)
        if self._with_units and unit.units and given.dim != unit.dim:
            raise ValueError(f"{r.nice(name)} at the start must be in {unit.unit}, not {given.unit}")
        return given.si

    def _cell_places(self):
        world = self._world(self._choice())
        places = [()]
        for low, step, n, _ in world.coordinates.values():
            places = [p + (low + step * k,) for p in places for k in range(n)]
        return places

    def _first_flags(self):
        """2 for each event that is true from the start, and otherwise 0."""
        seen = self._seen_by_events()
        return array("d", [2.0 if v < 0 else 0.0 for v in seen])

    def _seen_by_events(self):
        program = self._with_values(self._made()[2])
        return list(kernels._numbers(kernels.rule_values(program, self.time, self._state.tobytes())))[len(self._state):]

    # ---- the motion ----

    def _advance(self, duration, budget=0):
        if self._stopped:
            return duration
        begun, done, count = time.perf_counter(), 0.0, 0
        held, first = self._held and self._holding(), 0.0
        while done < duration * (1 - 1e-12) and not self._stopped:
            program = self._with_values(self._made()[2])
            left = max(1e-9, budget - (time.perf_counter() - begun)) if budget else 0
            took, state, flags, fired = kernels.run_rules(program, self.time + done, self._state.tobytes(), self._flags.tobytes(), duration - done,
                                                          1e-9 if len(self._state) < 200 else 1e-7, first, left)
            if took < 0:
                raise ArithmeticError(f"the simulation can't go on after {self._time_text()}. Something gets infinite there, has no value, or "
                                      "changes too fast")
            flags_before, state_before = self._flags, self._state
            self._flags, self._state = kernels._numbers(flags), kernels._numbers(state)
            done += took
            first = 0.0
            if fired >= 0:
                count += 1
                if flags_before[fired] == 1:
                    self._rest(fired, state_before, self.time + done)
                else:
                    self._happen(fired, self.time + done)
                    first = 1e-3 * (duration - done)          # so that small bounces aren't missed
                if count > _MOST_EVENTS:
                    raise ArithmeticError("an event happens again and again without end")
            elif budget:
                break
            if budget and time.perf_counter() - begun > budget:
                break
        if held:
            places, speeds, values = held
            for k, v in zip(places, values):
                self._state[k] = v
            for k in speeds:
                self._state[k] = 0.0
        return duration if self._stopped else min(done, duration)

    def _happen(self, fired, now):
        """An event sets what it says."""
        towards = self._towards(fired, now)
        self._set_all(self._event(fired)[1], self._event(fired)[2], now, self._state)
        # If it turns back now, as in a bounce, then it may come to rest there. Otherwise this is over until it gets true again.
        self._flags[fired] = 1.0 if self._towards(fired, now) >= -1e-9 * abs(towards) else 2.0

    def _rest(self, fired, before, now):
        """It bounced, but came back within one step. So it rests there: it mustn't sink in, and what it gained in this step is lost."""
        world = self._made()[0]
        tree, actions, body = self._event(fired)
        actions = [a for a in actions if a != "stop" and self._is_state(world, a[0])]
        state = array("d", self._state)
        for name, _ in actions:
            for k in self._target(world, name, body)[1]:
                state[k] = before[k]
        sides = [k for k in (1, 2) if tree[k][0] == "name" and self._is_state(world, tree[k][1])]
        if sides and tree[sides[0]][1] not in [a[0] for a in actions]:
            actions = [(tree[sides[0]][1], tree[3 - sides[0]]), *actions]
        self._set_all(actions, body, now, state)

    def _event(self, fired):
        """(what must be true, what it sets, the body) for one of the numbers that the kernel looks at."""
        world = self._made()[0]
        tree, actions, body = [(tree, actions, i) for tree, actions, _ in self._events for i in self._bodies_of(world, tree)][fired]
        return tree, actions, body

    def _towards(self, fired, now):
        """How fast the number of an event changes. It is true below 0."""
        program, n = self._with_values(self._made()[2]), len(self._state)
        found = kernels._numbers(kernels.rule_values(program, now, self._state.tobytes()))
        moved = max((abs(a) / abs(b) for a, b in zip(self._state, found) if a and b), default=1.0) * 1e-7
        later = array("d", [a + moved * b for a, b in zip(self._state, found)])
        return (kernels._numbers(kernels.rule_values(program, now + moved, later.tobytes()))[n + fired] - found[n + fired]) / moved

    def _set_all(self, actions, body, now, state):
        """Set numbers in the state, and values, all at once. The formulas see this state."""
        world = self._made()[0]
        work, targets, outputs = r.Work(world, r.Steps()), [], []
        for action in actions:
            if action == "stop":
                self._stopped = True
                continue
            name, value = action
            kind, places = self._target(world, name, body)
            found = work.of(value, (body, None, _middle(world)))
            found = found if isinstance(found, list) else [found] * len(places)
            if len(found) != len(places):
                raise ValueError(f"an event gives {r.nice(name)} the wrong number of parts")
            targets.extend((kind, k) for k in places)
            outputs.extend(found)
        if outputs:
            program = self._with_values(work.a.made(outputs, world.size, self._numbers))
            for (kind, k), v in zip(targets, kernels._numbers(kernels.rule_values(program, now, state.tobytes()))):
                (self._state if kind == "state" else self._numbers)[k] = v

    def _is_state(self, world, name):
        part = world.part_of(name)
        return bool(world.state(part[0] if part and not world.state(name) else name))

    def _target(self, world, name, body=0):
        """("state" or "value", places) of what an event or a user sets."""
        part = None
        if not world.state(name) and name not in self._values:
            found = world.part_of(name)
            if found:
                name, part = found
        found = world.state(name)
        if found:
            v, primes = found
            if v.field:
                raise ValueError(f"an event can't set the field {name}")
            start = v.start + primes * v.each + body * max(1, v.parts) * v.bodies
            places = range(start, start + max(1, v.parts))
            return "state", places if part is None else [places[part]]
        if name in self._values and name not in self._sliders_now():
            (start, parts, each, _), _ = self._values[name]
            start += body * max(1, parts) * each
            places = range(start, start + max(1, parts))
            return "value", places if part is None else [places[part]]
        raise ValueError(f"{r.nice(name)} can't be set there. It must be in start, or a value without a slider")

    # ---- what something is now ----

    def _work_out(self, trees, everywhere=False):
        """(numbers in SI units, their unit) for formulas, now."""
        world, work, _ = self._made()
        found = []
        for tree in trees:
            for at in self._places_for(world, tree) if everywhere else [(0, None, _middle(world))]:
                one = work.of(tree, at)
                found += one if isinstance(one, list) else [one]
        key = tuple(found)
        cache = work.__dict__.setdefault("programs", {})
        if key not in cache:
            if len(cache) > 200:
                cache.clear()
            cache[key] = work.a.made(found, world.size, self._numbers)
        return kernels._numbers(kernels.rule_values(self._with_values(cache[key]), self.time, self._state.tobytes()))

    def _places_for(self, world, tree):
        needs = world.needs(tree)
        if "j" in needs:
            raise ValueError("a _j must be inside of sum()")
        if "cell" in needs:
            places = [()]
            for c in world.coordinates.values():
                places = [p + (2 * k,) for p in places for k in range(c[2])]
            return [(0, None, p) for p in places]
        return [(i, None, _middle(world)) for i in (range(self._count) if "i" in needs else [0])]

    def _unit_for(self, tree):
        """How to show what a formula gives."""
        if tree[0] == "name":
            name = tree[1]
            world = self._made()[0]
            part = world.part_of(name)
            if name not in self._units_of and part:
                name = part[0]
            if self._units_of.get(name) is not None:
                return self._units_of[name]
            if name in self._values:
                return self._values[name][1]
            if name == "t":
                made = _Given(0)
                made.factor, made.unit = self._time_unit
                return made
        if not self._with_units:
            return _Given(0)
        world = self._made()[0]
        found = r.Work(world, r.Units()).of(tree, self._somewhere(world))
        found = found[0] if isinstance(found, list) else found
        return _Given.of_dim(found.powers)

    def _formula(self, text):
        tree = self._parse(text if not isinstance(text, str) else r._named(text))
        world = self._made()[0]
        if self._with_units:
            r.Work(world, r.Units()).of(tree, self._somewhere(world))
        return tree

    def __getitem__(self, formula):
        """What a formula gives now: a Quantity, or a Num without units. For vectors, bodies and fields it's a list."""
        if isinstance(formula, str) and formula in self._switches:
            return getattr(self, formula)
        tree = self._formula(formula)
        world, work, _ = self._made()
        unit, needs = self._unit_for(tree), world.needs(tree)
        found = [unit.to_shown(v) for v in self._work_out([tree], True)]
        parts = work.of(tree, self._places_for(world, tree)[0])
        made = [self._shown_number(v, unit) for v in found]
        if isinstance(parts, list):
            made = [tuple(made[k:k + len(parts)]) for k in range(0, len(made), len(parts))]
        return made if needs & {"i", "cell"} else made[0]

    def _shown_number(self, value, unit):
        if not floats.isfinite(value):
            raise ArithmeticError(f"this has no value at {self._time_text()}, or it's too large")
        value = Num(float(f"{value:.9g}"))
        if not unit.unit:
            return value
        made = Quantity(value)
        made._units = unit.units or read(unit.unit)
        return made

    def __setitem__(self, name, value):
        """Change a value, a slider, a switch or something in the state."""
        name = r._named(name)
        if name in self._sliders_now():
            setattr(self, name, value)
            return
        world = self._made()[0]
        kind, places = self._target_all(world, name)
        unit = self._units_of.get(name) if kind == "state" else self._values[name][1]
        items = [value]
        if _is_list(value) or isinstance(value, tuple):
            items = [w for v in _parts_of(value) for w in (_parts_of(v) if _is_list(v) or isinstance(v, tuple) else [v])]
        if len(items) not in (1, len(places)):
            raise ValueError(f"{r.nice(name)} needs {len(places)} numbers, not {len(items)}")
        numbers = [unit.in_si(self._in_unit(v, unit, r.nice(name))) if unit else _Given(v).si for v in items]
        numbers = numbers * (len(places) // len(numbers))
        for k, v in zip(places, numbers):
            (self._state if kind == "state" else self._numbers)[k] = v
            if kind == "value":
                self._saved["_numbers"][k] = v                # for start_again
        if self.time == 0:
            self._saved = self._copy()
        self._touched()

    def _target_all(self, world, name):
        found = world.state(name)
        if found:
            v, primes = found
            return "state", range(v.start + primes * v.each, v.start + (primes + 1) * v.each)
        if name in self._values:
            (start, parts, each, _), _ = self._values[name]
            return "value", range(start, start + max(1, parts) * (self._count if each else 1))
        raise ValueError(f"there is no {r.nice(name)} to change. There are {', '.join([*self._units_of, *self._values, *self._switches])}")

    def _sliders_now(self):
        return self.__dict__.get("_sliders", {})

    def __getattr__(self, name):
        slider = self.__dict__.get("_sliders", {}).get(name)
        if slider is not None:
            return slider.choices[int(round(slider._value))] if slider.choices and name in self._switches else \
                bool(slider._value) if slider.choices else slider._value
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}. For what is in the equations, write s[{name!r}]")

    def __setattr__(self, name, value):
        slider = self.__dict__.get("_sliders", {}).get(name)
        if slider is None:
            if name in self.__dict__.get("_values", {}) or name in self.__dict__.get("_units_of", {}):
                self[name] = value
                return
            object.__setattr__(self, name, value)
            return
        if slider.choices:
            if isinstance(value, bool) and name not in self._switches:
                value = int(value)
            elif value in slider.choices:
                value = slider.choices.index(value)
            else:
                raise ValueError(f"{name} must be one of {', '.join(slider.choices)}, not {value!r}")
            slider.value = value
            return
        super().__setattr__(name, self._in_unit(value, self._values[name][1], name))

    # ---- showing ----

    def _unit(self):
        return self._time_unit

    def _time_text(self):
        size, unit = self._unit()
        return f"t = {self.time / size:.4g}{unit and ' ' + unit}"

    def _text(self):
        out = []
        for v in self._variables:
            if v.field:
                out.append(f"{v.name} in {floats.prod(n for _, _, n in self._space.values())} places")
                continue
            if v.bodies:
                continue
            for primes in range(v.order):
                name = f"{v.name}__{primes}" if primes else v.name
                unit, start = self._units_of[name], v.start + primes * v.each
                numbers = [unit.to_shown(x) for x in self._state[start:start + v.each]]
                size = max(map(abs, numbers))
                texts = [f"{0.0 if abs(x) < 1e-9 * max(size, self._largest(name, size)) else x:.4g}" for x in numbers]
                out.append(f"{r.nice(name)} = " + (f"({', '.join(texts)})" if v.parts else texts[0]) + (unit.unit and " " + unit.unit))
        if self._count:
            out.insert(0, f"{self._count} bodies")
        return ", ".join(out[:6]) + (", ..." if len(out) > 6 else "")

    def _largest(self, name, size):
        """The largest that this has been, to tell what is as good as 0."""
        sizes = self.__dict__.setdefault("_sizes", {})
        sizes[name] = max(sizes.get(name, 0.0), size)
        return sizes[name]

    def _write_down(self):
        super()._write_down()
        if self.__dict__.get("_main") is not None:
            self._main.write_down()
        for v in self._variables:
            if not v.field and not v.bodies:
                for primes in range(v.order):
                    name = f"{v.name}__{primes}" if primes else v.name
                    start, unit = v.start + primes * v.each, self._units_of[name]
                    self._largest(name, max(abs(x) for x in self._state[start:start + v.each]) / unit.factor)

    def _own_numbers(self):
        """What a chart shows if nothing is drawn."""
        out = []
        for v in self._variables:
            if not v.field and not v.bodies:
                for primes in range(v.order):
                    name = f"{v.name}__{primes}" if primes else v.name
                    out += [self._measure(r.nice(name) + (f".{'xyz'[k]}" if v.parts else "")) for k in range(max(1, v.parts))]
        return out[:8] or [("t", lambda: self.time)]

    def _measure(self, what):
        if callable(what):
            return super()._measure(what)
        tree = self._formula(what)
        world, work, _ = self._made()
        if world.needs(tree) or isinstance(work.of(tree, (0, None, _middle(world))), list):
            raise ValueError(f"a chart needs one number, but {what!r} gives several. Use abs, sum or mean, or a part like r.x")
        unit = self._unit_for(tree)

        def now():
            value = unit.to_shown(self._work_out([tree])[0])
            return value if floats.isfinite(value) else floats.nan
        return f"{what} ({unit.unit})" if unit.unit else what, now

    def chart(self, *what):
        """Show beside the simulation how something changes with time.

        Parameters
        ----------
        *what : str or function
            Formulas, like "x" or "m*v^2/2". They share one chart, and each call makes another.

        Returns
        -------
        CustomSimulation
            This one.
        """
        return super().chart(*what)

    def start_again(self):
        """Go back to t = 0. The sliders, switches and values stay as they are.

        Returns
        -------
        CustomSimulation
            This one.
        """
        if self._main is not None:
            self._main.numbers.clear()
        return super().start_again()

    _KINDS = "ball", "line", "spring", "arrow", "field"

    @remembered
    def draw(self, kind, *what, color=None, size=None, name=None, trail=None, scale=None, colors=None, limits=None, unit=None):
        """Say what the page shows. Call it once for each thing.

        Parameters
        ----------
        kind : str
            "ball" at a place, "line" through several places, "spring" between two, "arrow" at a place with a vector, or a "field".
        *what : str or list
            The places and so on. A place is a formula for a vector, like "r", or a list of formulas and numbers, like ["x", 0]. An arrow has
            a place and a vector, and a field is a formula, like "T".
        color : str, optional
            Its color.
        size : str or number, optional
            For a ball its radius, like "10 cm". Otherwise it has the same size on the screen from near and far. For lines their width.
        name : str, optional
            What the legend calls it.
        trail : bool, optional
            Show where a ball has been?
        scale : str or number, optional
            How long an arrow is: the vector times this. Otherwise they are as long as fits.
        colors, limits : optional
            For a field in a plane: a color map such as "coolwarm", and the values for its first and last color. For a field along a line, the limits
            are those of the axis.
        unit : str, optional
            The unit of the axes, like "km". Otherwise it is the one that you used.

        Returns
        -------
        CustomSimulation
            This one.

        Examples
        --------
        >>> s = CustomSimulation(["L*a'' = -g*sin(a)"], {"a": "60 deg"}, L=("1 m", "0.5 m", "3 m"))
        >>> s.draw("line", [0, 0], ["L*sin(a)", "-L*cos(a)"]).draw("ball", ["L*sin(a)", "-L*cos(a)"], trail=True)
        <CustomSimulation: a = 60 deg, a' = 0 deg/s at t = 0 s>
        """
        if self._plot is not None:
            raise ValueError("say what to draw before the plot is there")
        if kind not in self._KINDS:
            raise ValueError(f"draw knows {', '.join(self._KINDS)}, not {kind!r}")
        need = {"ball": 1, "spring": 2, "arrow": 2, "field": 1}.get(kind)
        if need is not None and len(what) != need or not what or kind == "line" and len(what) < 2:
            raise ValueError(f"a {kind} needs {need or 'two or more'} {'thing' if need == 1 else 'things'}, not {len(what)}")
        trees = [self._formula(w) for w in what]
        world, work, _ = self._made()
        dims = 0
        for tree in trees:
            found = work.of(tree, self._places_for(world, tree)[0])
            if kind == "field":
                if "cell" not in world.needs(tree) or isinstance(found, list):
                    raise ValueError(f"{what[0]!r} isn't a field. It must be one number for each place")
                continue
            if not isinstance(found, list):
                raise ValueError(f"{what[trees.index(tree)]!r} is one number. A place needs 2 or 3, like [\"x\", 0]")
            dims = len(found)
        kinds = {("field", len(self._space)) if spec["kind"] == "field" else ("places", spec["dims"]) for spec in self._specs}
        mine = ("field", len(self._space)) if kind == "field" else ("places", dims)
        if kinds - {mine} and not (kinds | {mine} <= {("field", 2), ("places", 2)}):
            raise ValueError("these can't be in the same picture. They need as many directions, and a field along a line is alone")
        size_ = None if size is None else self._formula(size) if kind == "ball" else float(size)
        self._specs.append(dict(kind=kind, trees=trees, dims=dims, color=color, size=size_, name=name, trail=trail, colors=colors, limits=limits,
                                unit=unit, scale=None if scale is None else self._parse(scale)))
        self._trails = None
        self._shots.clear()
        return self

    def _all_specs(self):
        """What the user wants to see, or else vectors as balls and fields as they are."""
        if self._specs:
            return self._specs
        first = next((v for v in self._variables if v.field), None)
        blank = dict(color=None, size=None, name=None, trail=None, colors=None, limits=None, unit=None, scale=None)
        if first is not None:
            return [dict(blank, kind="field", trees=[("name", first.name)], dims=0)]
        world = self._made()[0]
        speeds = {tree[1] for name, tree in world.rules.items() if "__" in name and tree[0] == "name"}
        places = [v for v in self._variables if v.parts and v.name not in speeds]
        length = r.dimension(read("m"))
        some = [v for v in places if v.dim == length] or ([] if self._with_units and any(v.dim for v in places) else places)
        return [dict(blank, kind="ball", trees=[("name", v.name)], dims=v.parts, trail=True) for v in some if v.parts == some[0].parts]

    def _length_unit(self, specs):
        """How long the unit of the axes is, and its name."""
        for spec in specs:
            if spec["unit"]:
                return _Given("1 " + spec["unit"])
        for spec in specs:
            waiting = list(spec["trees"][:1] if spec["kind"] == "arrow" else spec["trees"])
            while waiting:
                tree = waiting.pop(0)
                if tree[0] == "name" and spec["kind"] != "field":
                    unit = self._unit_for(tree)
                    if unit.dim == r.dimension(read("m")):
                        return unit
                waiting += [part for part in tree[1:] if isinstance(part, tuple)]
        return _Given("1 m") if self._with_units else _Given(1)

    def _new_plot(self):
        specs = self._shown = self._all_specs()
        if not specs:
            if self._charts:
                self._main = self._charts.pop(0)
            unit = self._time_unit[1]
            return Plot(x_label=f"t ({unit})" if unit else "t")
        if specs[0]["kind"] == "field":
            return self._field_plot(specs)
        self._long = unit = self._length_unit(specs)
        self._dimensions = specs[0]["dims"]
        names = [f"{a} ({unit.unit})" if unit.unit else a for a in "xyz"[:self._dimensions]]
        ends = self._reach(specs)
        return Plot(self._dimensions, *ends, equal=True, **{f"{a}_label": text for a, text in zip("xyz", names)})

    def _field_plot(self, specs):
        axes = [(low.si / unit.factor, high.si / unit.factor, unit) for low, high, _ in self._space.values() for unit in [high if high.units else low]]
        labels = [f"{a} ({unit.unit})" if unit.unit else a for a, (_, _, unit) in zip(self._space, axes)]
        self._dimensions = 2
        if len(axes) == 2:
            self._long = axes[0][2]
            return Plot(2, axes[0][:2], (axes[1][0] * axes[1][2].factor / self._long.factor, axes[1][1] * axes[1][2].factor / self._long.factor),
                        equal=True, x_label=labels[0], y_label=labels[1])
        ends = [e for spec in specs for e in (spec["limits"] or [f(self._field_numbers(spec["trees"][0])) for f in (min, max)])]
        low, high = (_Given(e).si if isinstance(e, str) else e for e in (min(ends), max(ends))) if not any(isinstance(e, str) for e in ends) else \
            (min(_Given(e).shown for e in ends), max(_Given(e).shown for e in ends))
        room = (high - low) * 0.15 or abs(high) or 1.0
        unit = self._unit_for(specs[0]["trees"][0])
        return Plot(2, axes[0][:2], (low - room, high + room), x_label=labels[0], y_label=unit.unit)

    def _field_numbers(self, tree):
        unit = self._unit_for(tree)
        return [unit.to_shown(v) for v in self._work_out([tree], True)]

    def _reach(self, specs):
        """The part of space that has room for what moves, from a try on a copy."""
        state, values, flags, stopped, time_ = self._state, array("d", self._numbers), self._flags, self._stopped, self.time
        rows, dims = [], specs[0]["dims"]
        begun = time.perf_counter()
        try:
            for k in range(60):
                for spec in specs:
                    for tree in spec["trees"][:1] if spec["kind"] == "arrow" else spec["trees"]:
                        rows.append([v / self._long.factor for v in self._work_out([tree], True)])
                if time.perf_counter() - begun > 1:
                    break
                self.time += self._advance(self._pace / 6, 0.05)
        except ArithmeticError:
            pass
        self._state, self._flags, self._stopped, self.time = state, flags, stopped, time_
        self._numbers[:] = values
        out = []
        for d in range(dims):
            found = sorted(v for row in rows for v in row[d::dims] if floats.isfinite(v))
            start = [v for row in rows[:len(specs) * 2] for v in row[d::dims]]
            cut = len(found) // 50 if self._count > 5 else 0      # some may fly away
            out.append([min(start + found[cut:cut + 1]), max(start + found[len(found) - 1 - cut:len(found) - cut])])
        size = max(b - a for a, b in out) or 2 * max(abs(v) for ends in out for v in ends) or 2.0
        middle = [(a + b) / 2 for a, b in out]
        return [(min(a - 0.12 * size, m - 0.3 * size), max(b + 0.12 * size, m + 0.3 * size)) for (a, b), m in zip(out, middle)]

    def _bodies(self):
        if self._trails is None:
            specs = self._all_specs()
            self._trails = self._trailed(specs), self._length_unit(specs).factor
        trees, long = self._trails
        return [v / long for v in self._work_out(trees, True)] if trees else None

    @staticmethod
    def _trailed(specs):
        return [spec["trees"][0] for spec in specs if spec["kind"] == "ball" and spec["trail"]]

    def _layers(self, plot):
        specs = self._shown
        if not specs:
            for k, (name, _) in enumerate(self._main.measures):
                plot._add(_ChartLayer(lambda k=k: {"places": array("d", [v for row in self._main.numbers for v in (row[0], row[k + 1])])}, 2,
                                      plot._changed, {}, lambda name=name, k=k: f"{name} = {self._main.numbers[-1][k + 1]:.5g}"))
            plot._window = lambda: _window(self._main.numbers, range(1, len(self._main.measures) + 1))
            return
        order = {"field": 0, "line": 1, "spring": 1, "arrow": 2, "ball": 3}
        dims, trailed = self._dimensions, self._trailed(specs)
        if trailed:
            count = len(self._work_out(trailed, True)) // dims
            plot._add(_LinesLayer(lambda: {"places": _trails(self._shots, count, dims)}, dims, plot._changed, {"color": "gray", "width": 1.2}, "trail"))
        for k, spec in sorted(enumerate(specs), key=lambda pair: order[pair[1]["kind"]]):
            color = spec["color"] or _COLORS[k % len(_COLORS)]
            getattr(self, f"_show_{spec['kind']}")(plot, spec, color)

    def _now_at(self, tree):
        return array("d", [v / self._long.factor for v in self._work_out([tree], True)])

    def _label(self, spec):
        return lambda: spec["name"] or self._time_text()

    def _show_ball(self, plot, spec, color):
        dims, tree = self._dimensions, spec["trees"][0]

        def now():
            places = self._now_at(tree)
            found = {"places": places}
            if spec["size"] is not None:
                radii = [v / self._long.factor for v in self._work_out([spec["size"]], True)]
                found["radii"] = radii * (len(places) // dims // len(radii))
            return found
        grab = (lambda which, place, tree=tree: self._hold((tree, which), place)) if self._can_drag(tree) else None
        many = len(now()["places"]) // dims
        style = {"color": color, "size": 14 if many < 20 else 8}
        if many > 1 and spec["color"] is None and many <= 30:
            style.pop("color")
        paints = [_COLORS[k % len(_COLORS)] for k in range(many)] if "color" not in style else None
        plot._add(_BodiesLayer(lambda: dict(now(), paints=paints), dims, plot._changed, style, self._label(spec), grab))

    def _show_line(self, plot, spec, color):
        def now():
            paths = [self._now_at(tree) for tree in spec["trees"]]
            dims, many = self._dimensions, max(len(p) for p in paths) // self._dimensions
            return {"places": _joined([[(p * many if len(p) == dims else p)[dims * k:dims * k + dims] for p in paths] for k in range(many)], dims)}
        plot._add(_LinesLayer(now, self._dimensions, plot._changed, {"color": color, "width": spec["size"] or 2}, spec["name"] or "line"))

    def _show_spring(self, plot, spec, color):
        dims = self._dimensions

        def now():
            a, b = (self._now_at(tree) for tree in spec["trees"])
            many = max(len(a), len(b)) // dims
            a, b = (p * many if len(p) == dims else p for p in (a, b))
            wide = 0.02 * max(q - p for p, q in (e or (0, 1) for e in plot._ranges))
            return {"places": _joined([_coil(a[dims * k:dims * k + dims], b[dims * k:dims * k + dims], wide) for k in range(many)], dims)}
        plot._add(_LinesLayer(now, dims, plot._changed, {"color": color, "width": spec["size"] or 2}, spec["name"] or "spring"))

    def _show_arrow(self, plot, spec, color):
        dims, (place, way) = self._dimensions, spec["trees"]
        largest = [0.0]

        def now():
            starts, ways = self._now_at(place), self._work_out([way], True)
            many = max(len(starts), len(ways)) // dims
            starts, ways = (p * many if len(p) == dims else p for p in (starts, ways))
            if spec["scale"] is not None:
                factor = self._work_out([spec["scale"]])[0] / self._long.factor
            else:                                             # the longest one is a fifth of the picture
                largest[0] = max(largest[0], *[floats.sqrt(sum(v * v for v in ways[k:k + dims])) for k in range(0, len(ways), dims)])
                factor = 0.2 * max(q - p for p, q in (e or (0, 1) for e in plot._ranges)) / (largest[0] or 1.0)
            return {"places": _joined([path for k in range(many) for path in
                                       _arrow(starts[dims * k:dims * k + dims], [factor * v for v in ways[dims * k:dims * k + dims]])], dims)}
        plot._add(_LinesLayer(now, dims, plot._changed, {"color": color, "width": spec["size"] or 2.5}, spec["name"] or "arrow"))

    def _show_field(self, plot, spec, color):
        tree = spec["trees"][0]
        unit, axes = self._unit_for(tree), list(self._space.values())
        text = spec["name"] or (r.nice(tree[1]) if tree[0] == "name" else "field")
        text += f" in {unit.unit}" if unit.unit else ""
        if len(axes) == 1:
            low, high, n = axes[0]
            one = high if high.units else low
            step = (high.si - low.si) / (n if "around" in self._edges.values() else n - 1)
            places = [(low.si + step * k) / one.factor for k in range(n)]
            plot._add(_LinesLayer(lambda: {"places": array("d", [v for pair in zip(places, self._field_numbers(tree)) for v in pair])}, 2,
                                  plot._changed, {"color": color, "width": spec["size"] or 2.5}, lambda: f"{text} at {self._time_text()}"))
            return
        nx, ny = axes[0][2], axes[1][2]

        def now():
            values = self._field_numbers(tree)
            return {"values": [values[i * ny + j] for j in range(ny) for i in range(nx)], "counts": (nx, ny),
                    "box": [(low.si / self._long.factor, high.si / self._long.factor) for low, high, _ in axes]}
        style = {"colors": spec["colors"] or "viridis"}
        if spec["limits"]:
            style["limits"] = tuple(self._in_unit(v, unit, "a limit") for v in spec["limits"])
        plot._add(_ColorsLayer(now, 2, plot._changed, style, lambda: f"{text} at {self._time_text()}"))

    # ---- the mouse ----

    def _state_places(self, tree):
        """Where the numbers of a place are in the state, for each part. None for a part that isn't in it."""
        world = self._made()[0]
        if tree[0] == "name" and world.state(tree[1]):
            v, primes = world.state(tree[1])
            return [(v, primes, k) for k in range(v.parts)] if v.parts and not v.field else None
        if tree[0] == "list":
            out = []
            for part in tree[1:]:
                found = world.state(part[1]) if part[0] == "name" else None
                out.append((*found, 0) if found and not found[0].parts and not found[0].field else None)
            return out if any(out) else None
        return None

    def _can_drag(self, tree):
        return self._state_places(tree) is not None

    def _speed_place(self, v, primes, part, body):
        """Where the velocity of this is in the state, or None."""
        if primes + 1 < v.order:
            return v.start + (primes + 1) * v.each + body * max(1, v.parts) * v.bodies + part
        world = self._made()[0]
        tree = world.rules.get(f"{v.name}__{v.order}", ("",))
        other = world.state(tree[1]) if tree[0] == "name" else None
        if other and other[0].parts == v.parts:
            return other[0].start + other[1] * other[0].each + body * max(1, v.parts) * v.bodies + part
        return None

    def _holding(self):
        """(places in the state, those of its velocity, values) for what the mouse has."""
        (tree, body), place = self._held
        places, speeds, values = [], [], []
        for part, value in zip(self._state_places(tree), place):
            if part is not None:
                v, primes, k = part
                places.append(v.start + primes * v.each + body * max(1, v.parts) * v.bodies + k)
                values.append(value * self._long.factor)
                speed = self._speed_place(v, primes, k, body)
                if speed is not None:
                    speeds.append(speed)
        return places, speeds, values

    def _throw(self, which, speed):
        tree, body = which
        for part, value in zip(self._state_places(tree), speed):
            if part is not None:
                place = self._speed_place(*part, body)
                if place is not None:
                    self._state[place] = value * self._long.factor

    # ---- ready ones ----

    @classmethod
    def spring(cls):
        """A weight on a spring, with sliders, and a switch for what slows it down.

        Returns
        -------
        CustomSimulation
            To run or to show.

        Examples
        --------
        >>> s = CustomSimulation.spring()
        >>> s.friction = "air"
        >>> s.run(1)["E"] < Quantity("0.09 J")
        True
        """
        made = cls(["x' = v", "m*v' = -k*x + friction", "E = m*v^2/2 + k*x^2/2"], {"x": "30 cm", "v": "0 m/s"},
                   m=("0.5 kg", 0.1, 2), k=("2 N/m", 0, 10), c=("0.2 kg/s", 0, 1), friction={"none": "0 N", "oil": "-c*v", "air": "-(1 kg/m)*v*abs(v)"})
        made.draw("spring", ["-60 cm", 0], ["x", 0], color="gray").draw("ball", ["x", 0], size="4 cm", name="the weight")
        return made.chart("x").chart("E")

    @classmethod
    def bouncing(cls):
        """A ball that bounces on the ground, with an event for each bounce, and air that you can switch on.

        Returns
        -------
        CustomSimulation
            To run or to show.

        Examples
        --------
        >>> s = CustomSimulation.bouncing()
        >>> s.run(3)["bounces"]
        3
        """
        made = cls(["r'' = [0, -g] - air*c*abs(r')*r'/m"], {"r": ["0 m", "2 m"], "r'": ["1 m/s", "0 m/s"]},
                   events={"r_y < 0": ["r'_y = -bounce*r'_y", "bounces = bounces + 1"]}, m="0.1 kg", c="0.02 kg/m", bounce=(0.8, 0, 1),
                   g=("9.81 m/s^2", 0, 25), air=False, bounces=0)
        return made.draw("ball", "r", trail=True, name="the ball").chart("r_y")

    @classmethod
    def three_bodies(cls):
        """Three stars that pull at each other, on a path like an 8. A switch changes the law of gravity.

        Returns
        -------
        CustomSimulation
            To run or to show.

        Examples
        --------
        >>> s = CustomSimulation.three_bodies()
        >>> round(s.run(6.3259)["r"][0][0], 3)
        -0.97
        """
        x, y, vx, vy = 0.97000436, -0.24308753, 0.466203685, 0.43236573
        return cls(["r'' = sum(G*m_j*pull*(r_j - r))", "d = abs(r_j - r)"], {"r": [[-x, -y], [0, 0], [x, y]], "r'": [[vx, vy], [-2*vx, -2*vy], [vx, vy]]},
                   bodies=3, G=1, m=1, pull={"1/d^2, as it is": "1/d^3", "1/d^3": "1/d^4", "1/d": "1/d^2"})

    @classmethod
    def tunneling(cls):
        """An electron flies at a thin wall. By quantum mechanics, a part of its wave gets through. The wall is higher than its energy.

        Returns
        -------
        CustomSimulation
            To run or to show.

        Examples
        --------
        >>> s = CustomSimulation.tunneling()
        >>> s.run("8 fs")["integral(P if x > 0.5 nm else 0)"]    # how much of it gets through
        0.0778307574
        """
        made = cls(["hbar*A' = -hbar^2/(2*m_e)*laplacian(B) + V*B", "hbar*B' = hbar^2/(2*m_e)*laplacian(A) - V*A", "P = (A^2 + B^2)"],
                   {"A": "wave*cos(k*x)", "B": "wave*sin(k*x)"}, space={"x": ("-12 nm", "12 nm", 400)}, pace="2 fs",
                   wave="(2/(pi*w^2))^(1/4)*exp(-((x + 5 nm)/w)^2)", w="1.5 nm", k="5/(1 nm)",
                   height=("1.5 eV", 0, 3), V={"wall": "height if abs(x) < 0.15 nm else 0 J", "nothing": "0 J", "step": "height if x > 0 nm else 0 J"})
        return made.draw("field", "P", name="how likely it is there")

    @classmethod
    def heated_rod(cls):
        """A rod of copper with a flame in the middle, and ends that stay cold. The flame can be switched off.

        Returns
        -------
        CustomSimulation
            To run or to show.

        Examples
        --------
        >>> s = CustomSimulation.heated_rod()
        >>> s.run(60)["mean(T)"] > Quantity("300 K")
        True
        """
        made = cls(["rho*c*T' = lambda_*d(T, x, 2) + flame*q*exp(-(x/(3 cm))^2)"], {"T": "293 K + 0 K/m*x"}, space={"x": ("-20 cm", "20 cm", 80)},
                   pace=5, rho="8960 kg/m^3", c="385 J/(kg K)", lambda_=("400 W/(m K)", 10, 2000), q=("5 MW/m^3", 0, 20), flame=True)
        return made.draw("field", "T", limits=("290 K", "350 K"))

    # ---- as text ----

    def program(self):
        """The Python code that makes this simulation, as it was at the start.

        Returns
        -------
        str
            To print, copy and change.
        """
        told = self._told

        def text(value):
            if isinstance(value, PhysicalConstant):
                return value.name
            if callable(value):
                return getattr(value, "__name__", "f").replace("<lambda>", "f")
            if isinstance(value, dict):
                return "{" + ", ".join(f"{k!r}: {text(v)}" for k, v in value.items()) + "}"
            if isinstance(value, (list, tuple)):
                inside = ", ".join(map(text, value))
                return f"[{inside}]" if isinstance(value, list) else f"({inside}{',' if len(value) == 1 else ''})"
            return str(value) if isinstance(value, Num) else repr(value)
        rules = told["rules"] if isinstance(told["rules"], (list, tuple)) else [told["rules"]]
        parts = ["[" + ",\n     ".join(text(rule) for rule in rules) + "]", text(told["start"])]
        usual = dict(bodies=None, space=None, edges="fixed", events=None, pace=1)
        parts += [f"{name}={text(told[name])}" for name, value in usual.items() if told[name] != value]
        parts += [f"{name}={text(value)}" for name, value in told["values"].items()]
        return "s = CustomSimulation(\n    " + ",\n    ".join(parts) + ")\n"


def _kind(parts):
    return f"a vector with {parts} parts" if parts else "a number"


def _is_zero(found):
    return not isinstance(found, list) and found.value == 0


def _middle(world):
    return tuple(2 * (c[2] // 2) for c in world.coordinates.values())


def _coil(a, b, wide):
    """A zigzag from a to b."""
    way = [q - p for p, q in zip(a, b)]
    long = floats.sqrt(sum(v * v for v in way)) or 1.0
    side = [-way[1] / long, way[0] / long] + [0.0] * (len(way) - 2)
    if floats.hypot(*side[:2]) < 0.1:
        side = [1.0] + [0.0] * (len(way) - 1)
    turns = 16
    out = [list(a)]
    for k in range(turns):
        part, sign = 0.1 + 0.8 * (k + 0.5) / turns, 1 if k % 2 else -1
        out.append([p + part * v + sign * wide * s for p, v, s in zip(a, way, side)])
    return [list(a), [p + 0.1 * v for p, v in zip(a, way)], *out[1:], [p + 0.9 * v for p, v in zip(a, way)], list(b)]


def _arrow(start, way):
    """The paths of an arrow."""
    end = [p + v for p, v in zip(start, way)]
    side = [-way[1], way[0]] + [0.0] * (len(way) - 2)
    if len(way) == 3 and floats.hypot(*side[:2]) < 1e-9 * abs(way[2]):
        side = [way[2], 0.0, 0.0]
    return [[list(start), end], *[[end, [p - 0.22 * v + sign * 0.1 * s for p, v, s in zip(end, way, side)]] for sign in (-1, 1)]]
