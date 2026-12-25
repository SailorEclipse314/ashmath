"""Equations of physics that can be solved for any of their letters, with units."""

import re

from ..constants import physical
from ..core.functions import pi
from ..core.num import Num
from . import formulas
from .quantities import Quantity, _more_digits, _rounded, kind_of
from .unit_table import NOTHING, dimension, factor, is_offset, read, write

__all__ = ["PhysicsEquation", "physics_equation", "physics_equations"]

_ALL = {}             # ashmath's own equations by name
_TOPICS = []          # their topics

# Letters that stand for a constant if an equation doesn't list them as its own.
CONSTANTS = {
    "g": (physical.standard_gravity, "m/s^2"),
    "G": (physical.gravitational_constant, "N m^2/kg^2"),
    "c": (physical.speed_of_light, "m/s"),
    "h": (physical.planck_constant, "J s"),
    "hbar": (physical.reduced_planck_constant, "J s"),
    "e": (physical.elementary_charge, "C"),
    "k_B": (physical.boltzmann_constant, "J/K"),
    "N_A": (physical.avogadro_constant, "1/mol"),
    "R": (physical.gas_constant, "J/(mol K)"),
    "sigma": (physical.stefan_boltzmann_constant, "W/(m^2 K^4)"),
    "b_wien": (physical.wien_wavelength_constant, "m K"),
    "k_e": (lambda: 1 / (4 * pi() * physical.vacuum_permittivity.value), "N m^2/C^2"),
    "epsilon_0": (physical.vacuum_permittivity, "F/m"),
    "mu_0": (physical.vacuum_permeability, "T m/A"),
    "m_e": (physical.electron_mass, "kg"),
    "m_p": (physical.proton_mass, "kg"),
    "m_n": (physical.neutron_mass, "kg"),
    "a_0": (physical.bohr_radius, "m"),
    "R_inf": (physical.rydberg_constant, "1/m"),
    "mu_B": (physical.bohr_magneton, "J/T"),
}
_ABOUT = {"k_e": "Coulomb constant"}


class _Letter:
    """What one letter of an equation stands for: 'm/s signed: velocity'."""

    def __init__(self, text):
        unit, _, self.about = (part.strip() for part in text.partition(":"))
        self.low, self.high = Num(0), None
        between = re.fullmatch(r"(.*?)\s*(-?[\d.]+) to (-?[\d.]+)", unit)
        if between:
            unit, self.low, self.high = between[1], Num(between[2]), Num(between[3])
        elif unit == "signed" or unit.endswith(" signed"):
            unit, self.low = unit[:-len("signed")].strip(), None
        elif unit == "deg":
            self.high = Num(180)
        self.unit, self.units = unit, read(unit)


class PhysicsEquation:
    """An equation of physics, which can be solved for any of its letters.

    Call it with all letters but one, and it works out that one, with its unit.

    Parameters
    ----------
    formula : str
        The equation in Python's notation, such as ``"K = m*v**2/2"``.
    letters : dict
        For each letter its unit and what it is: ``{"m": "kg: mass", "v": "m/s: speed"}``. Letters
        that aren't here must be constants of nature, such as g, G, c or k_B.
    name : str, optional
        A name.
    about : str, optional
        What the equation says.
    topic : str, optional
        The part of physics it belongs to.

    Raises
    ------
    ValueError
        If the formula can't be read, a letter is missing, or the units of the two sides differ.

    See Also
    --------
    physics_equation : Gets one of ashmath's own equations by its name.
    physics_equations : Finds equations.
    Quantity : Numbers with units.

    Notes
    -----
    Give the values by name, as text with a unit, a Quantity or a physical constant. A plain number
    is taken in the unit that print(equation) shows.

    Constants such as g fill themselves in. Give them to use another value, like ``g="1.62 m/s^2"``
    on the Moon.

    An unknown is taken to be 0 or more, and an angle to be from 0 to 180 degrees. Write
    ``"m/s signed: velocity"`` for one that can be negative, and ``"deg 0 to 90: angle"`` for other
    limits. What you put in may be anything.

    If there are several answers, calling gives the smallest positive one, and .solve gives all.

    .formula, .letters, .name, .about, .topic and .constants say what it is.

    Examples
    --------
    >>> kinetic = physics_equation("kinetic energy")
    >>> kinetic(m="2 kg", v="3 m/s")
    Quantity('9 J')
    >>> kinetic(K="9 J", m="2 kg")
    Quantity('3 m/s')
    >>> kinetic.rearrange("v")
    'v = sqrt(2*K/m)'
    >>> print(kinetic)
    kinetic_energy: K = m*v**2/2
    The energy of something because it moves.
      K  J    kinetic energy
      m  kg   mass
      v  m/s  speed

    One of your own:

    >>> pace = PhysicsEquation("d = v*t", {"d": "km: distance", "v": "km/h: speed", "t": "min: time"})
    >>> pace(d=42, v=12)
    Quantity('210 min')
    """

    def __init__(self, formula, letters, name="", about="", topic=""):
        self._letters = {letter: _Letter(text) for letter, text in letters.items()}
        self._set(formula, name, about, topic)
        self._left, self._right = formulas.read(formula)
        used = formulas.names(self._left) + formulas.names(self._right)
        self._constants = [n for n in dict.fromkeys(used) if n not in self._letters]
        for letter in self._constants:
            if letter not in CONSTANTS:
                raise ValueError(f"say what {letter} is in {formula!r}, like "
                                 f'{{"{letter}": "kg: mass"}}')
        for letter in self._letters:
            if letter not in used:
                raise ValueError(f"{letter} isn't in the formula {formula!r}")
        if topic not in _TOPICS:                          # the tests check ashmath's own
            self._check_units()

    def _set(self, formula, name, about, topic):
        self.formula, self.name, self.about, self.topic = formula, name, about, topic
        self._constants, self._left = [], None

    @property
    def letters(self):
        """What each letter is, as {letter: "unit: description"}."""
        return {letter: f"{x.unit}: {x.about}".strip(": " if not x.unit else "")
                for letter, x in self._letters.items()}

    @property
    def constants(self):
        """The constants of nature in it, as {letter: Quantity}."""
        return {letter: Quantity(_constant(letter), CONSTANTS[letter][1])
                for letter in self._constants}

    def _unit_of(self, letter):
        return self._letters[letter].units if letter in self._letters \
            else read(CONSTANTS[letter][1])

    def _check_units(self):
        """Both sides must have the same unit, whatever the values are."""
        letters = [*self._letters, *self._constants]
        some = {letter: Quantity(Num(k + 2) / (k + 3), "") for k, letter in enumerate(letters)}
        for letter in letters:
            units = {"K" if s[:3] == "deg" and dimension({s: 1}) != NOTHING else s: p
                     for s, p in self._unit_of(letter).items()}
            some[letter] = _with_units(some[letter].value, units)
        sides = [_dimension(formulas.value(side, some)) for side in (self._left, self._right)
                 if side != ("number", Num(0))]
        if sides[0] != sides[-1]:
            raise ValueError(f"the sides of {self.formula!r} have different units")

    # ---- text ----

    def __repr__(self):
        return f"<{self.name}: {self.formula}>" if self.name else f"<{self.formula}>"

    def __str__(self):
        lines = [f"{self.name}: {self.formula}" if self.name else self.formula]
        if self.about:
            lines.append(self.about)
        rows = [(letter, x.unit, x.about) for letter, x in self._letters.items()]
        rows += [(letter, f"{q:.6}", _constant_name(letter)) for letter, q in self.constants.items()]
        wide = [max(len(row[k]) for row in rows) for k in (0, 1)]
        lines += [f"  {a:{wide[0]}}  {b:{wide[1]}}  {c}".rstrip() for a, b, c in rows]
        return "\n".join(lines)

    # ---- solving ----

    def _in_si(self, letter, given):
        """What someone gave for a letter, as a Num in kg, m, s and so on."""
        units = self._unit_of(letter)
        if isinstance(given, str):
            try:
                given = Num(given)
            except ValueError:
                given = Quantity(given)
        elif isinstance(given, physical.PhysicalConstant):
            given = Quantity(given)
        if isinstance(given, Quantity):
            if dimension(given._units) != dimension(units):
                raise ValueError(f"{letter} must be in {_unit_name(units)}, not "
                                 f"{given.unit or 'a plain number'}, which is for "
                                 f"{kind_of(given._units)}")
            if letter.startswith("Delta_") and is_offset(given._units):
                return given._value * factor(given._units)       # 5 degC warmer is 5 K warmer
            value = given._in_si()
        else:
            value = _with_units(Num(given), units)._in_si()
        if not (isinstance(value, Num) and value.is_real()):
            raise TypeError(f"{letter} must be a real number")
        return value

    def solve(self, unknown, **values):
        """Every answer for one letter.

        Parameters
        ----------
        unknown : str
            The letter to work out. It can be a constant such as g too.
        **values : str, Quantity, PhysicalConstant or number
            The other letters.

        Returns
        -------
        list of Quantity or Num
            All real answers that fit, the smallest positive one first, then 0, then negative ones.
            Angles are within one turn, and if there are very many, as with waves, you get the
            first ones. It is empty if there are none.

        Raises
        ------
        ValueError
            If a letter is missing or its unit doesn't fit.

        Examples
        --------
        When a ball that is thrown up at 20 m/s is 15 m high, on the way up and down:

        >>> fall = physics_equation("position with constant acceleration")
        >>> for t in fall.solve("t", x="15 m", x_0=0, v_0="20 m/s", a="-9.8 m/s^2"):
        ...     print(f"{t:.4}")
        0.9902 s
        3.091 s
        """
        self._need_formula()
        known = [*self._letters, *self._constants]
        for letter in [unknown, *values]:
            if letter not in known:
                raise ValueError(f"there is no {letter} in {self.formula}. "
                                 f"It has {', '.join(known)}")
        if unknown in values:
            raise ValueError(f"{unknown} is what to work out, so don't give it")
        missing = [n for n in self._letters if n not in values and n != unknown]
        if missing:
            raise ValueError(f"also give {_listed(missing)}, to work out {unknown}")
        low, high = Num(0), None
        units = self._unit_of(unknown)
        with _more_digits():
            digits = Num.precision
            Num.precision = max(digits, 30)
            try:
                numbers = {n: self._in_si(n, values[n]) for n in values}
                for letter in self._constants:
                    if letter not in values and letter != unknown:
                        numbers[letter] = _constant(letter)
                if unknown in self._letters:
                    letter = self._letters[unknown]
                    low, high = (None if end is None else end * factor(units)
                                 for end in (letter.low, letter.high))
                found = formulas.solve(self._left, self._right, unknown, numbers, low, high)
                found = [x / factor(units) for x in found]
            finally:
                Num.precision = digits
        found = {_rounded(x) for x in found}
        found = sorted(found, key=lambda x: (x < 0, x == 0, abs(x)))
        found = [x for k, x in enumerate(found)
                 if not k or abs(x - found[k - 1]) > abs(x) * Num(10) ** (3 - Num.precision)]
        found = found[:10]                                # waves can have endlessly many
        if is_offset(units):
            return [Quantity(x, "K").to(self._letters[unknown].unit) for x in found]
        return [_with_units(x, units) if units else x for x in found]

    def __call__(self, **values):
        self._need_formula()
        missing = [n for n in self._letters if n not in values]
        if len(missing) != 1:
            raise ValueError("leave out one letter, which will be worked out. " + (
                f"Here {_listed(missing)} are missing" if missing else
                "For a constant use .solve, like .solve('g', ...)" if self._constants else
                "Here none is missing"))
        found = self.solve(missing[0], **values)
        if not found:
            raise ValueError(f"no {missing[0]} fits these values in {self.formula}")
        return found[0]

    def rearrange(self, letter):
        """The equation turned around, with one letter alone on the left.

        Parameters
        ----------
        letter : str
            The letter to have on the left.

        Returns
        -------
        str
            The new formula. For a square root it is the positive one.

        Raises
        ------
        ValueError
            If the letter isn't in the equation, or is in it more than once.

        Examples
        --------
        >>> physics_equation("pendulum period").rearrange("L")
        'L = (T/(2*pi()))**2*g'
        """
        self._need_formula()
        left, right = self._left, self._right
        count = (formulas.names(left) + formulas.names(right)).count(letter)
        if count != 1:
            raise ValueError(f"{letter} is in {self.formula} {count} times, so it can't be turned "
                             "around. Use .solve for numbers" if count else
                             f"there is no {letter} in {self.formula}")
        if letter in formulas.names(right):
            left, right = right, left
        return f"{letter} = {formulas.write(formulas.turn_around(left, letter, right)[0])}"

    def _need_formula(self):
        if self._left is None:
            raise ValueError(f"{self.name} is a law about functions, so it can't be solved for a "
                             "letter. Use derivative() or integral() with your own functions"
                             + (", or ElectromagneticField" if self.name.startswith("maxwell") else ""))


class _Law(PhysicsEquation):
    """A law with derivatives or integrals. Maxwell's equations can be used on fields, by a function
    in _work_out, and the others are only to read."""

    _work_out = None

    def __init__(self, formula, letters, name="", about="", topic=""):
        self._letters = {letter: _Letter(text) for letter, text in letters.items()}
        self._set(formula, name, about, topic)
        self._constants = [n for n in re.findall(r"[A-Za-z]\w*", formula)
                           if n in CONSTANTS and n not in letters]

    def __call__(self, **fields):
        if self._work_out is None:
            return super().__call__(**fields)
        found = self._work_out(self.name, fields)       # it is on the object, so without self
        if found is None:
            raise ValueError(f"{self.name} takes fields that are functions of x, y, z and t: E for "
                             "the laws of Gauss and Faraday, B for that of magnetic poles, and B and "
                             "perhaps E for that of Ampere")
        return found


def _with_units(value, units):
    quantity = Quantity(value)
    quantity._units = units
    return quantity


def _dimension(value):
    return dimension(value._units) if isinstance(value, Quantity) else NOTHING


def _unit_name(units):
    return write(units) or "plain numbers"


def _listed(letters):
    return letters[0] if len(letters) == 1 else f"{', '.join(letters[:-1])} and {letters[-1]}"


def _constant(letter):
    """The value of a constant of nature in SI units, as a Num."""
    constant = CONSTANTS[letter][0]
    return constant.value if isinstance(constant, physical.PhysicalConstant) else constant()


def _constant_name(letter):
    return _ABOUT.get(letter) or CONSTANTS[letter][0].name.replace("_", " ")


def topic(name, common):
    """A function that adds equations to a topic. common has letters that many of them use:
    each equation takes the ones that are in it."""
    _TOPICS.append(name)

    def add(name_, formula, about, law=False, **letters):
        words = re.findall(r"[A-Za-z]\w*", formula)
        own = {n: letters.get(n) or common[n] for n in dict.fromkeys(words)
               if n in letters or n in common}
        assert name_ not in _ALL and all(n in own for n in letters), name_
        _ALL[name_] = (_Law if law else PhysicsEquation)(formula, own, name_, about, name)
    return add


def physics_equation(name):
    """Get an equation of physics by its name.

    Parameters
    ----------
    name : str
        The name, such as "kinetic energy". A part of it is enough if only one equation fits.

    Returns
    -------
    PhysicsEquation
        The equation. Call it to work something out, and print it to see its letters.

    Raises
    ------
    ValueError
        If none or several fit. The error lists what is close.

    See Also
    --------
    physics_equations : Lists the equations about something.
    PhysicsEquation : What you can do with one, and how to make your own.

    Examples
    --------
    >>> physics_equation("ohms law")(V="12 V", R="4 ohm")
    Quantity('3 A')
    >>> thin_lens = physics_equation("thin lens")
    >>> thin_lens(f="10 cm", d_o="30 cm").to("cm")
    Quantity('15 cm')
    """
    key = _plain(name).replace(" ", "_")
    if key in _ALL:
        return _ALL[key]
    found = [e for n, e in _ALL.items() if "_" + key in "_" + n] or \
        [e for n, e in _ALL.items() if key in n] or physics_equations(name)
    if len(found) == 1:
        return found[0]
    if not found:
        raise ValueError(f"no equation is called {name!r}. physics_equations() lists all of them")
    some = ", ".join(e.name for e in found[:12]) + (", ..." if len(found) > 12 else "")
    raise ValueError(f"{name!r} could be any of these: {some}")


def _plain(text):
    return re.sub(r"[\s_-]+", " ", text.lower().replace("'", "").replace("’", "")).strip()


def physics_equations(search="", topic=None, letters=()):
    """Find equations of physics.

    Parameters
    ----------
    search : str, optional
        Words from the name, the topic or the description. Without it you get all equations.
    topic : str, optional
        Only equations of this topic, such as "energy" or "circuits".
    letters : list of str, optional
        Only equations that have all these letters.

    Returns
    -------
    list of PhysicsEquation
        The equations that fit. It is empty if there are none.

    Raises
    ------
    ValueError
        If there is no such topic. The error lists the topics.

    See Also
    --------
    physics_equation : Gets one by its name.

    Examples
    --------
    >>> physics_equations("pendulum period")
    [<pendulum_period: T = 2*pi*sqrt(L/g)>, <physical_pendulum_period: T = 2*pi*sqrt(I/(m*g*d))>, <torsion_pendulum_period: T = 2*pi*sqrt(I/kappa)>]
    >>> physics_equations(topic="motion", letters=["v", "v_0", "t"])
    [<velocity_with_constant_acceleration: v = v_0 + a*t>, <position_from_average_velocity: x = x_0 + (v_0 + v)*t/2>]
    >>> len(physics_equations()) > 250
    True
    """
    if topic is not None and topic not in _TOPICS:
        raise ValueError(f"no topic is called {topic!r}. The topics are {', '.join(_TOPICS)}")
    words = _plain(search).split()
    letters = [letters] if isinstance(letters, str) else letters
    return [e for e in _ALL.values()
            if topic in (None, e.topic)
            and all(w in _plain(f"{e.name} {e.topic} {e.about}") for w in words)
            and all(n in e._letters or n in e._constants for n in letters)]
