"""Electric circuits made of parts: batteries, resistors, capacitors, coils, transistors and more."""

from array import array

from ..core import float_functions as floats
from ..plotting.plot import Plot
from . import kernels
from .circuit_symbols import amplifier, ground, leads_of, symbol, transistor
from .engine import _number, _place, Simulation
from .inputs import remembered
from .showing import _BodiesLayer, _joined, _LinesLayer

__all__ = ["CircuitSimulation"]

# How many places each kind of part has, and then its values: a name, a unit, what it is when it isn't given, and the
# lowest that it can be (None: anything, 0.0: more than 0).
_KINDS = {
    "wire": (2, ""), "ground": (1, ""),
    "battery": (2, "B", ("voltage", "V", 9, None)),
    "source": (2, "S", ("voltage", "V", 10, None), ("frequency", "Hz", 1, 0.0), ("middle", "V", 0, None)),
    "square": (2, "S", ("voltage", "V", 10, None), ("frequency", "Hz", 1, 0.0), ("middle", "V", 0, None)),
    "triangle": (2, "S", ("voltage", "V", 10, None), ("frequency", "Hz", 1, 0.0), ("middle", "V", 0, None)),
    "current": (2, "I", ("current", "A", 0.01, None)),
    "resistor": (2, "R", ("resistance", "ohm", 1000, 0.0)),
    "lamp": (2, "LA", ("resistance", "ohm", 100, 0.0)),
    "capacitor": (2, "C", ("capacitance", "F", 1e-5, 0.0), ("start", "V", 0, None)),
    "inductor": (2, "L", ("inductance", "H", 0.1, 0.0), ("start", "A", 0, None)),
    "switch": (2, "SW", ("closed", "", 0, None)),
    "button": (2, "SW"),
    "diode": (2, "D", ("voltage", "V", 0.7, 0.0)),
    "led": (2, "D", ("voltage", "V", 2, 0.0)),
    "zener": (2, "D", ("voltage", "V", 5.1, 0.0)),
    "npn": (3, "Q", ("gain", "", 100, 0.0)), "pnp": (3, "Q", ("gain", "", 100, 0.0)),
    "nmos": (3, "Q", ("start", "V", 2, 0.0)), "pmos": (3, "Q", ("start", "V", 2, 0.0)),
    "amplifier": (3, "U", ("limit", "V", 15, 0.0)),
    "transformer": (4, "T", ("first", "H", 1, 0.0), ("second", "H", 1, 0.0)),
}
_SOURCES = {"source": 0, "square": 1, "triangle": 2}
_SHOWN = {"battery": 1, "source": 2, "square": 2, "triangle": 2, "current": 1, "resistor": 1, "lamp": 1, "capacitor": 1, "inductor": 1,
          "zener": 1}
_SIGNS = {"ohm": "\u03a9"}
_VOLTS = 0.025852                 # k*T/e at 300 K
_NEAR = 1e-6
_GROUND = "ground"
_LEVELS = 3                       # colors for the voltages above 0, and below
_COLORS = {3: "#c62f1c", 2: "#e0701f", 1: "#d9a441", 0: "#8b949e", -1: "#6fa8dc", -2: "#3d78c9", -3: "#4b3fb5"}
_APART = 0.5                      # between the dots of a current


def _written(value, unit):
    """Something like 4.7 kohm."""
    if unit == "" or not value:
        return f"{value:.4g}{unit and ' ' + unit}"
    power = max(-5, min(3, floats.floor(floats.log10(abs(value)) / 3 + 1e-9)))
    return f"{value / 1000.0 ** power:.4g} {['f', 'p', 'n', 'u', 'm', '', 'k', 'M', 'G'][power + 5]}{unit}"


def _key(place):
    return tuple(round(v / _NEAR) * _NEAR + 0.0 for v in place)


class _Part:
    def __init__(self, kind, places, given, name):
        self.kind, self.places, self.given, self.name = kind, places, given, name


class CircuitSimulation(Simulation):
    """An electric circuit of parts that you put together: voltages, moving currents, lamps and switches to click on.

    Parameters
    ----------
    parts : list, optional
        Each part as (kind, places, values): ("resistor", (0, 0), (2, 0), "1 kohm"). Parts that share a place are
        connected. The kinds are below.
    pace : number or str, optional
        How much time passes in the circuit for each second that you watch, like "2 ms". Otherwise it comes from
        the frequencies, or from how fast the capacitors charge.
    names : bool, optional
        Show the names and the values of the parts?
    **sliders : optional
        Numbers with sliders, which parts can have as their values: ("resistor", (0, 0), (2, 0), "R") with R=500, or
        R=(500, 10, 1000) for a slider from 10 to 1000.

    Raises
    ------
    ValueError
        If there is no such part, a value doesn't fit, or wires join both ends of a battery.

    See Also
    --------
    ChargeSimulation, LightSimulation : Charges in fields, and waves of light.
    solve_ode : The equations of a circuit, with every digit checked.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    These are the parts, with their places and their values. All values have usual ones, so you can leave them out:

    * ``wire``: from, to. It also connects to whatever begins or ends on it.
    * ``battery``: minus, plus, voltage.
    * ``source``, ``square``, ``triangle``: from, to, highest voltage, frequency, and the voltage in the middle. They give
      waves of these shapes.
    * ``current``: from, to, current. It sends the same current through whatever is there.
    * ``resistor``, ``lamp``: from, to, resistance.
    * ``capacitor``: from, to, capacitance, voltage at the start.
    * ``inductor``: from, to, inductance, current at the start.
    * ``switch``: from, to, True if it's closed. A click opens and closes it.
    * ``button``: from, to. It is closed while you press on it.
    * ``diode``, ``led``: from, to, and its voltage at 10 mA. Current goes only this way.
    * ``zener``: from, to, and the voltage at which it also lets current go back.
    * ``npn``, ``pnp``: base, collector, emitter, gain.
    * ``nmos``, ``pmos``: gate, drain, source, and the voltage at which it begins to conduct.
    * ``amplifier``: plus input, minus input, output, and the highest voltage that it gives. It's an operational amplifier.
    * ``transformer``: both ends of one coil, both ends of the other coil, and both inductances.
    * ``ground``: a place that has 0 volts. All grounds are connected. Without one, the minus pole of the first battery has 0 volts.

    Wires are gray at 0 volts, red where the voltage is high, and blue where it is below 0. The dots move with the current, from
    plus to minus. Dots for different currents go at different speeds, but only compared with each other.

    Parts are called R1, R2, C1 and so on, in the order in which they come. ``chart`` knows "voltage C1", "current R1",
    "power R1" and "energy", which is what all capacitors and inductors have.

    CircuitSimulation.lamps, charging, resonance, rectifier, blinker, amplifier and nand make some to start with.

    Examples
    --------
    A capacitor that is charged through a resistor. After R*C = 1 s it has 1 - 1/e of the voltage:

    >>> c = CircuitSimulation([("battery", (0, 0), (0, 2), "9 V"), ("resistor", (0, 2), (2, 2), "1 kohm"),
    ...                        ("capacitor", (2, 2), (2, 0), "1 mF"), ("wire", (2, 0), (0, 0))])
    >>> c.run("1 s")
    <CircuitSimulation: 3 parts at t = 1 s>
    >>> round(c.voltage("C1"), 3), round(c.current("R1"), 5)
    (5.689, 0.00331)
    """

    _kept = ("_state",)

    def __init__(self, parts=(), pace=None, names=True, **sliders):
        for name, given in sliders.items():
            self._slider(name, *(given if isinstance(given, (tuple, list)) else (given,)))
        self._parts, self._closed, self._own_pace, self._names, self._view = [], {}, pace, bool(names), None
        for part in parts:
            if isinstance(part, str) or not isinstance(part, (tuple, list)):
                raise TypeError('each part must be a tuple, like ("resistor", (0, 0), (2, 0), 100)')
            self._put(*part)
        self._connect()

    def _input_name(self, call, path, given):
        """The values of the parts have the names of these, like R1_resistance. The places aren't something to turn."""
        name, *keys = path
        if name not in ("parts", "given"):
            return super()._input_name(None, path, given)
        which = keys[0] if name == "parts" else len(self._parts) - len(self._recipe.added + self._recipe.calls) + call[0]
        part, at = self._parts[which], keys[-1] - (name == "parts") - len(self._parts[which].places)
        if len(keys) != (2 if name == "parts" else 1) or at < 0 or part.kind in ("switch", "button"):
            return None
        return f"{part.name}_{_KINDS[part.kind][2 + at][0]}"

    @remembered
    def add(self, kind, *given, name=None):
        """Put in one more part.

        The simulation starts again.

        Parameters
        ----------
        kind : str
            What it is, like "resistor".
        *given : tuple, number or str
            Its places and then its values, as in the list of parts.
        name : str, optional
            What to call it.

        Returns
        -------
        CircuitSimulation
            This one.

        Examples
        --------
        >>> c = CircuitSimulation([("battery", (0, 0), (0, 1), 6)])
        >>> c.add("resistor", (0, 1), (0, 0), 300, name="load").run(1)
        <CircuitSimulation: 2 parts at t = 1 s>
        >>> round(c.current("load"), 6)
        0.02
        """
        if self._plot is not None:
            raise ValueError("add all parts before the circuit is shown")
        self._put(kind, *given, name=name)
        try:
            self._connect()
        except ValueError:
            self._parts.pop()
            self._connect()
            raise
        return self

    # ---- the parts ----

    def _put(self, kind, *given, name=None):
        if kind not in _KINDS:
            raise ValueError(f"there is no part {kind!r}, only {', '.join(_KINDS)}")
        count, letter, *values = _KINDS[kind]
        if len(given) < count:
            raise ValueError(f"a {kind} needs {count} place{'' if count == 1 else 's'}")
        places = [_key(_place(p, "", f"a place of a {kind}", 2)) for p in given[:count]]
        given = list(given[count:])
        if len(set(places)) < count:
            raise ValueError(f"two ends of a {kind} are at the same place")
        if len(given) > len(values):
            raise ValueError(f"a {kind} has {len(values)} value{'' if len(values) == 1 else 's'}, not {len(given)}")
        for k, value in enumerate(given):
            if isinstance(value, str) and value in self._all_sliders():
                continue
            what, unit, _, low = values[k]
            value = bool(value) if what == "closed" else _number(value, unit, f"the {what} of a {kind}")
            if low is not None and value <= low:
                raise ValueError(f"the {what} of a {kind} must be more than {low:g}")
            given[k] = value
        given += [v[2] for v in values[len(given):]]
        if name is None and letter:
            taken, k = {p.name for p in self._parts}, 1
            while f"{letter}{k}" in taken:
                k += 1
            name = f"{letter}{k}"
        elif name is not None and (not isinstance(name, str) or not name or any(p.name == name for p in self._parts)):
            raise ValueError("the name must be a text that no other part has")
        self._parts.append(_Part(kind, places, given, name))
        if kind in ("switch", "button"):
            self._closed[name] = kind == "switch" and bool(given[0])

    def _value(self, part, k):
        """One of its values now, which may be that of a slider."""
        value = part.given[k]
        if isinstance(value, str):
            value = float(getattr(self, value))
            if _KINDS[part.kind][2 + k][3] is not None:
                value = max(value, 1e-12)
        return value

    def _connect(self):
        """Find out what is connected, and start."""
        places = {p: None for part in self._parts for p in part.places}
        pieces, grounds = [], []                  # of wires, between places
        for part in self._parts:
            if part.kind == "ground":
                grounds.append((part.places[0], _GROUND))
            if part.kind == "wire":
                (ax, ay), (bx, by) = part.places
                long = floats.hypot(bx - ax, by - ay)
                on = []
                for p in places:
                    along = ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / long
                    if -_NEAR <= along <= long + _NEAR and abs((p[0] - ax) * (by - ay) - (p[1] - ay) * (bx - ax)) <= 2 * _NEAR * long:
                        on.append((along, p))
                on.sort()
                pieces += [(a, b) for (_, a), (_, b) in zip(on, on[1:])]
        self._pieces, self._switches = pieces, [p for p in self._parts if p.kind in ("switch", "button")]
        self._own = own = [p for p in self._parts if p.kind not in ("wire", "ground")]
        joined = _Groups(list(places) + [_GROUND])
        for a, b in pieces + grounds:
            joined.join(a, b)
        for part in own:
            if part.kind in ("battery", "source", "square", "triangle") and joined.of(part.places[0]) == joined.of(part.places[1]):
                raise ValueError(f"wires join both ends of {part.name}")
        # Voltages are only between places, so each part that hangs together needs one with 0 volts.
        whole = _Groups(joined.all())
        for part in own:
            ends = [joined.of(p) for p in part.places]
            if part.kind == "transformer":
                whole.join(ends[0], ends[1]), whole.join(ends[2], ends[3])
            elif part.kind == "amplifier":
                whole.join(ends[2], joined.of(_GROUND))
                if not grounds:
                    raise ValueError("a circuit with an amplifier needs a ground")
                if ends[2] == joined.of(_GROUND):
                    raise ValueError(f"the output of {part.name} is at the ground")
            else:
                for e in ends[1:]:
                    whole.join(ends[0], e)
        zero = {whole.of(joined.of(_GROUND)): joined.of(_GROUND)}
        for part in sorted(own, key=lambda p: p.kind != "battery"):
            for p in part.places[::2] if part.kind == "transformer" else part.places:
                zero.setdefault(whole.of(joined.of(p)), joined.of(p))
        zero, self._nodes, count = set(zero.values()), {}, 0
        for group in joined.all():
            if group in zero or group not in {joined.of(p) for part in own for p in part.places}:
                self._nodes[group] = -1
            else:
                self._nodes[group], count = count, count + 1
        self._nodes = {p: self._nodes[joined.of(p)] for p in places}
        self._count, self._spread = count, _spread(places, pieces + grounds, joined)
        self._time_scales()
        rows, self._branches, _ = self._rows()
        self._state = array("d", [0.0] * (count + self._branches + 3 * len(rows) + 1))
        for k, part in enumerate(self._first):
            if part is not None and part.kind in ("capacitor", "inductor"):
                self._state[count + self._branches + k] = self._value(part, 1)
        self._strongest = 0.0
        self._paths = [[a, b] for a, b in pieces]
        for part in own:
            self._paths += leads_of(part.kind, part.places)
        self._moved = [0.0] * len(self._paths)
        self._begin(self._found_pace)
        self._refresh()
        self._saved = self._copy()

    def _time_scales(self):
        if self._own_pace is not None:
            self._found_pace = _number(self._own_pace, "s", "the pace", above=0)
            return
        own, slow = self._own, []
        waves = [self._value(p, 1) for p in own if p.kind in _SOURCES]
        if waves:
            slow = [0.5 / min(waves)]
        else:
            r = [floats.log(self._value(p, 0)) for p in own if p.kind in ("resistor", "lamp")]
            r = floats.exp(sum(r) / len(r)) if r else 0
            c = [self._value(p, 0) for p in own if p.kind == "capacitor"]
            l = [self._value(p, 0) for p in own if p.kind == "inductor"]
            slow = [r * v / 2 for v in c] + [v / r / 2 for v in l if r] + [3 * floats.sqrt(a * b) for a in c for b in l]
        self._found_pace = float(f"{max(slow):.1g}") if slow and max(slow) > 0 else 1.0

    def _rows(self):
        """(a row of numbers for each part of the kernel, how many branches, which rows belong to each part)."""
        rows, branches, where, self._first = [], 0, [], []

        def row(part, kind, ends, values, branch=False):
            nonlocal branches
            rows.append([kind] + (list(ends) + [-1, -1])[:3] + (list(values) + [0.0] * 6)[:6] + [branches if branch else -1])
            branches += branch
            self._first.append(part)
        for part in self._own:
            kind, start = part.kind, len(rows)
            ends = [self._nodes[p] for p in part.places]
            v = [self._value(part, k) for k in range(len(part.given))]
            if kind in ("resistor", "lamp"):
                row(part, 0, ends, v)
            elif kind == "capacitor":
                row(part, 1, ends, v[:1])
            elif kind == "inductor":
                row(part, 2, ends, v[:1], True)
            elif kind == "battery":
                row(part, 3, ends, [v[0], 0, 0, 0, 0, 1e-6], True)
            elif kind in _SOURCES:
                row(part, 3, ends, [v[2], v[0], v[1], 0, _SOURCES[kind], 1e-6], True)
            elif kind == "current":
                row(part, 4, ends, v)
            elif kind in ("switch", "button"):
                row(part, 9, ends, [float(self._closed[part.name])], True)
            elif kind in ("diode", "led", "zener"):
                heat = _VOLTS * (2 if kind == "led" else 1)
                at = 0.7 if kind == "zener" else v[0]
                row(part, 5, ends, [0.01 / floats.expm1(at / heat), heat, max(v[0] - 0.7, 0.01) if kind == "zener" else 0])
            elif kind in ("npn", "pnp"):
                row(part, 6, ends, [1 if kind == "npn" else -1, 1e-14, v[0], 1])
                row(None, 1, [ends[0], ends[2]], [1e-10]), row(None, 1, [ends[0], ends[1]], [1e-11])
            elif kind in ("nmos", "pmos"):
                sign = 1 if kind == "nmos" else -1
                row(part, 7, ends, [sign, 0.05, v[0]])
                row(None, 1, [ends[0], ends[2]], [1e-10])
            elif kind == "amplifier":
                row(part, 8, ends, [2 * floats.pi * 1e6, 1e7, v[0]], True)
            elif kind == "transformer":
                shared = 0.999 * floats.sqrt(v[0] * v[1])
                row(part, 2, [ends[0], ends[1], start + 1], [v[0], shared], True)
                row(None, 2, [ends[2], ends[3], start], [v[1], shared], True)
            where.append(range(start, len(rows)))
        return rows, branches, where

    # ---- time ----

    def _kernel(self, duration, budget=0):
        rows, _, self._where = self._rows()
        parts = array("d", [v for row in rows for v in row]).tobytes()
        done, state = kernels.run_circuit(self._state.tobytes(), parts, self._count, self._branches, self.time, duration, self._pace / 240, 3e-4,
                                          budget)
        return done, kernels._numbers(state)

    def _refresh(self):
        """The voltages and currents right now, for example after a switch was closed."""
        if not self._own:
            return
        size, many = self._count + self._branches, (len(self._state) - self._count - self._branches - 1) // 3
        kept, last = self._state[size:size + many], self._state[-1]
        self._state = self._kernel(1e-9 * self._pace)[1]
        self._state[size:size + many], self._state[-1] = kept, last

    def _advance(self, duration, budget=0):
        if not self._own:
            return duration
        done, self._state = self._kernel(duration, budget)
        currents = self._along()
        self._strongest = max([abs(c) for c in currents] + [self._strongest * 0.99 ** (60 * done / self._pace), 1e-12])
        for k, current in enumerate(currents):
            self._moved[k] = (self._moved[k] + 2.0 * current / self._strongest * done / self._pace) % _APART
        return done

    def start_again(self):
        super().start_again()
        self._refresh()
        return self

    def flip(self, name):
        """Open or close a switch, like a click on it.

        Parameters
        ----------
        name : str
            What it is called, like "SW1".

        Returns
        -------
        CircuitSimulation
            This one.

        Examples
        --------
        >>> c = CircuitSimulation([("battery", (0, 0), (0, 1), 9), ("switch", (0, 1), (1, 1)), ("lamp", (1, 1), (0, 0), 90)])
        >>> round(c.current("LA1"), 6), round(c.flip("SW1").current("LA1"), 3)
        (0.0, 0.1)
        """
        if name not in self._closed:
            raise ValueError(f"there is no switch {name!r}" + (f", only {', '.join(self._closed)}" if self._closed else ""))
        self._closed[name] = not self._closed[name]
        self._refresh()
        self._touched()
        return self

    def _hold(self, which, place):
        part = self._switches[which]
        now = place is not None
        if part.kind == "button" and self._closed[part.name] != now or part.kind == "switch" and now and self._held is None:
            self.flip(part.name)
        self._held = (which, place) if now else None

    # ---- how it is now ----

    def _find(self, name):
        for k, part in enumerate(self._own):
            if part.name == name:
                return k, part
        raise ValueError(f"there is no part {name!r}, only {', '.join(p.name for p in self._own)}")

    def _at(self, place):
        node = self._nodes[place]
        return self._state[node] if node >= 0 else 0.0

    def _two(self, k):
        """The two currents of a row of the kernel."""
        start = len(self._state) - 1 - 2 * ((len(self._state) - self._count - self._branches - 1) // 3) + 2 * k
        return self._state[start], self._state[start + 1]

    def voltage(self, what, other=None):
        """A voltage now.

        Parameters
        ----------
        what : str or tuple
            The name of a part, for the voltage between its two ends: where the current would come in minus where it would go out,
            and plus minus minus for batteries and sources. Or a place, for the voltage there compared with the ground.
        other : tuple, optional
            Another place, to compare with instead of the ground.

        Examples
        --------
        >>> c = CircuitSimulation([("battery", (0, 0), (0, 2), 9), ("resistor", (0, 2), (2, 2), 100), ("resistor", (2, 2), (0, 0), 200)])
        >>> round(c.voltage("R1"), 6), round(c.voltage((2, 2)), 6)
        (3.0, 6.0)
        """
        if isinstance(what, str):
            part = self._find(what)[1]
            if len(part.places) == 3:
                a, b = (part.places[2], None) if part.kind == "amplifier" else (part.places[1], part.places[2])
            else:
                a, b = part.places[:2]
                if part.kind == "battery" or part.kind in _SOURCES:
                    a, b = b, a
            return self._at(a) - (self._at(b) if b else 0.0) + 0.0
        found = []
        for place in (what, other):
            if place is not None:
                key = _key(_place(place, "", "a place", 2))
                if key not in self._nodes:
                    raise ValueError(f"nothing begins or ends at {place}")
                found.append(self._at(key))
        return found[0] - (found[1] if len(found) > 1 else 0.0) + 0.0

    def current(self, name):
        """The current through a part now, from its first to its second place.

        For a transistor it's the current into the collector or the drain, for an amplifier the one that comes out, and for a
        transformer the one in its first coil.

        Parameters
        ----------
        name : str
            What the part is called, like "R1".
        """
        k, part = self._find(name)
        one, two = self._two(self._where[k][0])
        return (two if part.kind in ("npn", "pnp", "nmos", "pmos") else one) + 0.0

    def power(self, name):
        """The power that a part takes now. It's below 0 for one that gives power, such as a battery.

        Parameters
        ----------
        name : str
            What the part is called.
        """
        k, part = self._find(name)
        ends, (one, two) = [self._at(p) for p in part.places], self._two(self._where[k][0])
        if part.kind == "transformer":
            return (ends[0] - ends[1]) * one + (ends[2] - ends[3]) * self._two(self._where[k][1])[0]
        if part.kind == "amplifier":
            return -ends[2] * one
        if len(ends) == 3:
            return ends[0] * one + ends[1] * two - ends[2] * (one + two)
        return (ends[0] - ends[1]) * one

    def energy(self):
        """The energy in all capacitors and inductors now."""
        total = 0.0
        for k, part in enumerate(self._own):
            if part.kind == "capacitor":
                total += self._value(part, 0) * self.voltage(part.name) ** 2 / 2
            elif part.kind == "inductor":
                total += self._value(part, 0) * self.current(part.name) ** 2 / 2
            elif part.kind == "transformer":
                (a, _), (b, _) = (self._two(row) for row in self._where[k])
                first, second = self._value(part, 0), self._value(part, 1)
                total += first * a * a / 2 + second * b * b / 2 + 0.999 * floats.sqrt(first * second) * a * b
        return total

    def _measure(self, what):
        if isinstance(what, str):
            if what == "energy":
                return what, self.energy
            kind, _, name = what.partition(" ")
            if kind in ("voltage", "current", "power"):
                self._find(name)
                return what, lambda: getattr(self, kind)(name)
            raise ValueError(f'there is no {what!r} to measure, only things like "voltage C1", "current R1", "power R1" and "energy"')
        return super()._measure(what)

    # ---- showing ----

    def _unit(self):
        size, unit = next(((s, u) for s, u in ((1.0, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns")) if self._pace > 0.0999 * s), (1e-9, "ns"))
        return size, unit

    def _text(self):
        n = len(self._own)
        return f"{n} part{'' if n == 1 else 's'}"

    def _along(self):
        """The current along each path that has dots."""
        into = {}                                 # what the parts take from their places
        inside = []
        for k, part in enumerate(self._own):
            one, two = self._two(self._where[k][0])
            if part.kind in ("npn", "pnp", "nmos", "pmos"):
                takes = [one, two, -one - two]
                inside += takes
            elif part.kind == "amplifier":
                takes = [0.0, 0.0, -one]
                inside += takes
            elif part.kind == "transformer":
                other = self._two(self._where[k][1])[0]
                takes = [one, -one, other, -other]
                inside += [one, other]
            else:
                takes = [one, -one]
                inside.append(one)
            for p, i in zip(part.places, takes):
                into[p] = into.get(p, 0.0) + i
        wires = [sum(f * into.get(p, 0.0) for p, f in row) for row in self._spread]
        return wires[:len(self._pieces)] + inside

    def _colored(self):
        """The lines for each color, from those below 0 to those above."""
        high = max([abs(v) for v in self._state[:self._count]] + [1e-9])
        limit = self._limit = min(max(self._limit, high), self._most) if self._most else high
        rows = {k: [] for k in range(-_LEVELS, _LEVELS + 1)}
        for path, end in self._leads:
            level = round(self._at(end) / limit * _LEVELS)
            rows[max(-_LEVELS, min(_LEVELS, level))].append(path)
        return rows

    def _new_plot(self):
        ranges = self._view
        if ranges is None:
            places = [p for part in self._parts for p in part.places] or [(0, 0)]
            ends = [(min(p[d] for p in places), max(p[d] for p in places)) for d in (0, 1)]
            ranges = [(ends[0][0] - 0.9, ends[0][1] + 1.2), (ends[1][0] - 1.1, ends[1][1] + 0.6)]
        return Plot(2, *ranges, equal=True, grid=False, axes=False, numbers=False, legend=False)

    def _layers(self, plot):
        self._usual = max([abs(self._value(p, 0)) + (abs(self._value(p, 2)) if p.kind in _SOURCES else 0) for p in self._own
                           if p.kind == "battery" or p.kind in _SOURCES], default=0.0)
        self._limit = self._usual
        self._most = max([5 * self._usual] + [self._value(p, 0) for p in self._own if p.kind == "amplifier"])
        self._leads, still, words = [([a, b], a) for a, b in self._pieces], [], []
        lamps, moving = [], []
        for part in self._parts:
            if part.kind == "ground":
                still += ground(part.places[0])
                continue
            if part.kind == "wire":
                continue
            if len(part.places) == 3:
                leads, lines, at = (amplifier if part.kind == "amplifier" else transistor)(part.kind, part.places)
            elif part.kind == "transformer":
                (one, some, _), (two, others, _) = (symbol("inductor", *part.places[k:k + 2]) for k in (0, 2))
                middle = [[sum(c) / 2 for c in zip(*part.places[k:k + 2])] for k in (0, 2)]
                x, y = ((b - a) for a, b in zip(*middle))
                a, b = part.places[:2]
                along = [(q - p) * 0.35 for p, q in zip(a, b)]
                lines = some + others + [[(middle[0][0] + f * x + s * along[0], middle[0][1] + f * y + s * along[1]) for s in (-1, 1)]
                                         for f in (0.46, 0.54)]
                leads, at = one + two, (middle[0][0] + x / 2 + along[0] * 1.4, middle[0][1] + y / 2 + along[1] * 1.4)
            else:
                leads, lines, at = symbol(part.kind, *part.places)
            self._leads += leads
            middle = tuple(sum(c) / len(part.places) for c in zip(*part.places))
            if part.kind in ("switch", "button"):
                moving.append((part, lines))
            else:
                still += lines
            if part.kind in ("lamp", "led"):
                lamps.append((part, middle))
            words.append((at, self._caption(part)))
        for level in range(_LEVELS, -_LEVELS - 1, -1):
            def wires(level=level):
                return {"places": _joined(self._colored()[level], 2) or array("d", [floats.nan] * 2)}
            plot._add(_LinesLayer(wires, 2, plot._changed, {"color": _COLORS[level], "width": 3},
                                  lambda level=level: _written(self._limit * level / _LEVELS, "V")))
        if still:
            placed = _joined(still, 2)
            plot._add(_LinesLayer(lambda: {"places": placed}, 2, plot._changed, {"color": "#7b8794", "width": 2.5}, "parts"))
        if moving:
            def levers():
                return _joined([line for part, lines in moving for line in lines[self._closed[part.name]]], 2)
            plot._add(_LinesLayer(lambda: {"places": levers()}, 2, plot._changed, {"color": "#7b8794", "width": 4}, "switches"))
        if lamps:
            where = array("d", [v for _, p in lamps for v in p])
            radii = [min(1.0, 0.8 * floats.dist(*p.places)) * (0.27 if p.kind == "lamp" else 0.24) for p, _ in lamps]
            plot._add(_BodiesLayer(lambda: {"places": where, "values": [self._bright(p) for p, _ in lamps], "radii": radii, "bar": False}, 2,
                                   plot._changed,
                                   {"size": 4, "opacity": 0.75, "colors": "glow", "limits": (0, 1)}, "light"))
        plot._add(_BodiesLayer(lambda: {"places": self._dots()}, 2, plot._changed, {"size": 6, "color": "#e6b800"},
                               lambda: f"current at {self._time_text()}"))
        if words and self._names:
            beside = array("d", [v for p, _ in words for v in p])
            plot._add(_BodiesLayer(lambda: {"places": beside, "names": [w for _, w in words], "sizes": [0] * len(words)}, 2,
                                   plot._changed, {"size": 1, "color": "#7b8794"}, "names"))
        if self._switches:
            spots = array("d", [sum(c) / 2 for p in self._switches for c in zip(*p.places)])
            plot._add(_BodiesLayer(lambda: {"places": spots, "radii": [0.4] * len(self._switches)}, 2, plot._changed,
                                   {"size": 20, "color": "#5b9bd5", "opacity": 0.25}, "click here", self._hold, press=True))

    def _caption(self, part):
        words = [part.name]
        for k in range(_SHOWN.get(part.kind, 0)):
            value = part.given[k]
            unit = _KINDS[part.kind][2 + k][1]
            words.append(value if isinstance(value, str) else _written(value, unit).replace("ohm", _SIGNS["ohm"]).replace(" u", " \u00b5"))
        return " ".join(words)

    def _bright(self, part):
        """How bright a lamp is, from 0 to 1."""
        if part.kind == "led":
            return min(1.0, max(0.0, self.current(part.name) / 0.01)) ** 0.5
        usual = self._usual ** 2 / self._value(part, 0) or 1.0
        return min(1.0, self.power(part.name) / usual) ** 0.5

    def _dots(self):
        row = array("d")
        for (a, b), start in zip(self._paths, self._moved):
            x, y = b[0] - a[0], b[1] - a[1]
            long = floats.hypot(x, y)
            many = int((long - start) / _APART + 1 - 1e-9)
            for k in range(many):
                f = (start + k * _APART) / long
                row.extend((a[0] + f * x, a[1] + f * y))
        return row


    # ---- some to start with ----

    @classmethod
    def lamps(cls):
        """Two lamps one after the other, and two side by side, with switches. Those side by side are brighter."""
        return cls([("battery", (0, 0), (0, 3), 9), ("wire", (0, 3), (6, 3)), ("wire", (0, 0), (6, 0)),
                    ("switch", (2, 3), (2, 2), True), ("lamp", (2, 2), (2, 1), 90), ("lamp", (2, 1), (2, 0), 90),
                    ("switch", (4, 3), (4, 1.7), True), ("lamp", (4, 1.7), (4, 0), 90),
                    ("switch", (6, 3), (6, 1.7)), ("lamp", (6, 1.7), (6, 0), 90)])

    @classmethod
    def charging(cls, resistance=1000, capacitance=1e-3):
        """A capacitor that is charged through a resistor. Press the button to empty it.

        Parameters
        ----------
        resistance, capacitance : number or str, optional
            Their product is the time in which the voltage gets closer by a factor of e.
        """
        made = cls([("battery", (0, 0), (0, 2), 9), ("resistor", (0, 2), (2, 2), resistance), ("capacitor", (2, 2), (2, 0), capacitance),
                    ("wire", (2, 0), (0, 0)), ("wire", (2, 2), (4, 2)), ("button", (4, 2), (4, 1)), ("resistor", (4, 1), (4, 0), 50),
                    ("wire", (4, 0), (2, 0))], pace=0.5 * _number(resistance, "ohm", "the resistance", above=0)
                   * _number(capacitance, "F", "the capacitance", above=0))
        return made.chart("voltage C1")

    @classmethod
    def resonance(cls, resistance=20):
        """An alternating voltage at a coil and a capacitor. The current is highest at 1/(2*pi*sqrt(L*C)), about 50 Hz here. The
        frequency has a slider.

        Parameters
        ----------
        resistance : number or str, optional
            With less of it, the current gets higher, and it takes longer.
        """
        made = cls([("source", (0, 0), (0, 2), 5, "frequency"), ("resistor", (0, 2), (2, 2), resistance), ("inductor", (2, 2), (4, 2), 1),
                    ("capacitor", (4, 2), (4, 0), 10.1e-6), ("wire", (4, 0), (0, 0))], pace=0.03, frequency=(30, 5, 150))
        return made.chart("voltage S1", "voltage C1")

    @classmethod
    def rectifier(cls):
        """Four diodes that turn an alternating voltage into one that always has the same direction, and a capacitor that
        makes it even. Open the switch to see it without the capacitor."""
        made = cls([("source", (0, -1), (0, 2), 12, 50), ("wire", (0, 2), (2.2, 2)), ("wire", (0, -1), (5.8, -1)), ("wire", (5.8, -1), (5.8, 2)),
                    ("diode", (2.2, 2), (4, 4)), ("diode", (5.8, 2), (4, 4)), ("diode", (4, 0), (2.2, 2)), ("diode", (4, 0), (5.8, 2)),
                    ("ground", (4, 0)), ("wire", (4, 4), (9.5, 4)), ("wire", (4, 0), (9.5, 0)),
                    ("switch", (7.5, 4), (7.5, 2.5), True), ("capacitor", (7.5, 2.5), (7.5, 0), 100e-6), ("resistor", (9.5, 4), (9.5, 0), 1000)])
        return made.chart("voltage S1", "voltage R1")

    @classmethod
    def blinker(cls):
        """Two transistors that turn each other off, so that two lights blink in turns."""
        made = cls([("battery", (-1.5, 0), (-1.5, 5), 6), ("wire", (-1.5, 5), (6, 5)), ("wire", (-1.5, 0), (6, 0)),
                    ("resistor", (0, 5), (0, 3.6), 470), ("led", (0, 3.6), (0, 2.5)), ("resistor", (6, 5), (6, 3.6), 470), ("led", (6, 3.6), (6, 2.5)),
                    ("resistor", (2, 5), (2, 2.5), 47000), ("resistor", (4, 5), (4, 2.5), 47000),
                    ("capacitor", (0, 2.5), (2, 2.5), 22e-6), ("capacitor", (6, 2.5), (4, 2.5), 22e-6, 1),
                    ("wire", (0, 2.5), (0, 1.5)), ("wire", (6, 2.5), (6, 1.5)),
                    ("wire", (4, 2.5), (1.6, 0.7)), ("wire", (2, 2.5), (4.4, 0.7)),
                    ("npn", (1.6, 0.7), (0, 1.5), (0, 0)), ("npn", (4.4, 0.7), (6, 1.5), (6, 0))], pace=1)
        return made.chart("voltage Q1", "voltage Q2")

    @classmethod
    def amplifier(cls, gain=5):
        """An amplifier that makes a small voltage larger. Two resistors set by how much: 1 + R1/R2.

        Parameters
        ----------
        gain : number, optional
            How many times larger, more than 1. R1 has a slider. Above 15 volts it's cut off.
        """
        gain = _number(gain, "", "the gain", above=1)
        made = cls([("ground", (0, 0)), ("source", (0, 0), (0, 3), 1, 100), ("wire", (0, 3), (2, 3)), ("amplifier", (2, 3), (2, 2), (5, 2.5)),
                    ("wire", (5, 2.5), (5, 1)), ("resistor", (5, 1), (2, 1), "R"), ("wire", (2, 1), (2, 2)),
                    ("resistor", (2, 1), (2, -0.8), 1000), ("ground", (2, -0.8)), ("wire", (5, 2.5), (7, 2.5)),
                    ("resistor", (7, 2.5), (7, 0), 1000), ("ground", (7, 0))], R=(1000 * (gain - 1), 0, max(20000, 2000 * (gain - 1))))
        return made.chart("voltage S1", "voltage R3")

    @classmethod
    def nand(cls):
        """What computers are made of: four transistors that give 5 volts unless both switches are on. Then the light goes out."""
        return cls([("battery", (-3, 0), (-3, 6), 5), ("wire", (-3, 6), (4.5, 6)), ("wire", (-3, 0), (6, 0)),
                    ("pmos", (0, 5), (1, 4), (1, 6)), ("pmos", (2, 5), (3, 4), (3, 6)), ("wire", (1, 4), (6, 4)), ("wire", (1, 4), (1, 3.4)),
                    ("nmos", (0, 2.5), (1, 3.4), (1, 1.6)), ("nmos", (2, 0.8), (1, 1.6), (1, 0)),
                    ("wire", (0, 5), (0, 2.5)), ("wire", (2, 5), (2, 0.8)),
                    ("switch", (-1.5, 6), (-1.5, 4)), ("wire", (-1.5, 4), (0, 4)), ("resistor", (-1.5, 4), (-1.5, 0), 10000),
                    ("switch", (4.5, 6), (4.5, 4.7)), ("wire", (4.5, 4.7), (4.5, 2.5)), ("wire", (4.5, 2.5), (2, 2.5)),
                    ("resistor", (4.5, 2.5), (4.5, 0), 10000), ("resistor", (6, 4), (6, 2), 300), ("led", (6, 2), (6, 0))])


class _Groups:
    """Which things belong together."""

    def __init__(self, things):
        self.up = {t: t for t in things}

    def of(self, thing):
        while self.up[thing] != thing:
            self.up[thing] = self.up[self.up[thing]]
            thing = self.up[thing]
        return thing

    def join(self, a, b):
        self.up[self.of(a)] = self.of(b)

    def all(self):
        return [t for t in self.up if self.up[t] == t]


def _spread(places, pieces, joined):
    """How the current in each piece of wire comes from what the parts take at the places: [(place, factor), ...] for each.

    All pieces resist alike. Where there is only one way, that doesn't matter."""
    groups, out = {}, [None] * len(pieces)
    for k, (a, _) in enumerate(pieces):
        groups.setdefault(joined.of(a), []).append(k)
    for own in groups.values():
        spots = list(dict.fromkeys(p for k in own for p in pieces[k]))
        number = {p: k - 1 for k, p in enumerate(spots)}      # the first one has 0 volts
        n = len(spots) - 1
        matrix = [[0.0] * n for _ in range(n)]
        for k in own:
            a, b = (number[p] for p in pieces[k])
            for i, j in ((a, b), (b, a)):
                if i >= 0:
                    matrix[i][i] += 1
                    if j >= 0:
                        matrix[i][j] -= 1
        order = kernels._factors(matrix)
        columns = {}
        for p in spots:
            if number[p] >= 0:
                columns[p] = [0.0] + kernels._solved(matrix, order, [float(i == number[p]) for i in range(n)])
        for k in own:
            a, b = (number[p] + 1 for p in pieces[k])
            # A part that takes current from a place makes the voltage there lower.
            out[k] = [(p, c[b] * -1 + c[a]) for p, c in columns.items() if p != _GROUND and abs(c[a] - c[b]) > 1e-12]
            out[k] = [(p, -f) for p, f in out[k]]
    return out
