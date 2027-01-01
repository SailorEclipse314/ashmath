"""The units that ashmath knows, and reading and writing them as text."""

import re

from ..core.fraction import Fraction
from ..core.functions import pi
from ..core.num import Num
from ..constants.physical import astronomical_unit, atomic_mass, parsec, solar_mass

__all__ = []

BASE = ("kg", "m", "s", "A", "K", "mol", "cd")
KINDS = ("mass", "length", "time", "current", "temperature", "amount", "brightness")
NOTHING = (Fraction(0),) * len(BASE)

PREFIXES = {"q": ("quecto", -30), "r": ("ronto", -27), "y": ("yocto", -24), "z": ("zepto", -21),
            "a": ("atto", -18), "f": ("femto", -15), "p": ("pico", -12), "n": ("nano", -9),
            "u": ("micro", -6), "m": ("milli", -3), "c": ("centi", -2), "d": ("deci", -1),
            "da": ("deca", 1), "h": ("hecto", 2), "k": ("kilo", 3), "M": ("mega", 6),
            "G": ("giga", 9), "T": ("tera", 12), "P": ("peta", 15), "E": ("exa", 18),
            "Z": ("zetta", 21), "Y": ("yotta", 24), "R": ("ronna", 27), "Q": ("quetta", 30)}


class Unit:
    """One unit: how large it is in others, and what it measures."""

    def __init__(self, symbol, names, size, others, kind, prefixes):
        self.symbol, self.names, self.kind, self.prefixes = symbol, names, kind, prefixes
        self.size, self.others = size, symbol if symbol in BASE else others
        self.offset = 0               # only for degC and degF: where they start, in kelvins

    def about(self):
        """Such as 'mile, 1609.344 m'."""
        if self.symbol in BASE or not self.others and self.size == "1":
            return self.names[0]
        size = self.size if isinstance(self.size, str) else f"{self.size():.10}"
        return f"{self.names[0]}, {size} {self.others}".rstrip()


UNITS = {}            # by symbol
_NAMES = {}           # every other way to write one: the symbol
_FOUND = {}           # what find() has worked out


def _unit(kind, symbol, names, size="1", others="", prefixes=False):
    names = names.split(", ")
    UNITS[symbol] = Unit(symbol, names, size, others, kind, prefixes)
    for name in names:
        _NAMES[name] = symbol


_unit("length", "m", "meter, metre", prefixes=True)
_unit("mass", "g", "gram, gramme", "0.001", "kg", True)
_unit("time", "s", "second, sec", prefixes=True)
_unit("current", "A", "ampere, amp", prefixes=True)
_unit("temperature", "K", "kelvin", prefixes=True)
_unit("amount", "mol", "mole", prefixes=True)
_unit("brightness", "cd", "candela", prefixes=True)

_unit("length", "in", "inch, inches", "0.0254", "m")
_unit("length", "ft", "foot, feet", "0.3048", "m")
_unit("length", "yd", "yard", "0.9144", "m")
_unit("length", "mi", "mile", "1609.344", "m")
_unit("length", "nmi", "nautical mile, nautical_mile", "1852", "m")
_unit("length", "angstrom", "ångström, Å, Å", "1e-10", "m")
_unit("length", "au", "astronomical unit, AU", lambda: astronomical_unit.value, "m")
_unit("length", "ly", "light year, light_year, lightyear", "9460730472580800", "m")
_unit("length", "pc", "parsec", lambda: parsec.value, "m", True)
_unit("mass", "t", "tonne", "1000", "kg", True)
_unit("mass", "u", "atomic mass unit, amu, dalton, Da", lambda: atomic_mass.value, "kg")
_unit("mass", "Msun", "solar mass, solar_mass, M_sun", lambda: solar_mass.value, "kg")
_unit("mass", "lb", "pound, lbs, lbm", "0.45359237", "kg")
_unit("mass", "oz", "ounce", "0.028349523125", "kg")
_unit("mass", "slug", "slug", lambda: Num("4.4482216152605") / Num("0.3048"), "kg")
_unit("time", "min", "minute", "60", "s")
_unit("time", "h", "hour, hr", "3600", "s")
_unit("time", "day", "day, d", "86400", "s")
_unit("time", "week", "week", "604800", "s")
_unit("time", "yr", "year of 365.25 days, year", "31557600", "s", True)
_unit("angle", "rad", "radian", prefixes=True)
_unit("angle", "deg", "degree, °", lambda: pi() / 180, "rad")
_unit("angle", "arcmin", "arcminute", lambda: pi() / 10800, "rad")
_unit("angle", "arcsec", "arcsecond", lambda: pi() / 648000, "rad", True)
_unit("angle", "rev", "revolution, turn", lambda: 2 * pi(), "rad")
_unit("angle", "sr", "steradian")
_unit("area", "ha", "hectare", "10000", "m^2")
_unit("area", "acre", "acre", "4046.8564224", "m^2")
_unit("area", "b", "barn", "1e-28", "m^2", True)
_unit("volume", "L", "liter, litre, l", "0.001", "m^3", True)
_unit("volume", "gal", "US gallon, gallon", "0.003785411784", "m^3")
_unit("volume", "qt", "US quart, quart", "0.000946352946", "m^3")
_unit("volume", "pint", "US pint", "0.000473176473", "m^3")
_unit("volume", "cup", "US cup", "0.0002365882365", "m^3")
_unit("volume", "floz", "US fluid ounce", "0.0000295735295625", "m^3")
_unit("speed", "mph", "mile per hour", "0.44704", "m/s")
_unit("speed", "kph", "kilometer per hour, kmh", lambda: Num(5) / 18, "m/s")
_unit("speed", "knot", "knot, kn", lambda: Num(1852) / 3600, "m/s")
_unit("speed", "c", "speed of light", "299792458", "m/s")
_unit("frequency", "Hz", "hertz", "1", "1/s", True)
_unit("frequency", "rpm", "revolution per minute", lambda: pi() / 30, "rad/s")
_unit("force", "N", "newton", "1", "kg m/s^2", True)
_unit("force", "dyn", "dyne", "1e-5", "N")
_unit("force", "lbf", "pound of force, pound_force", "4.4482216152605", "N")
_unit("energy", "J", "joule", "1", "N m", True)
_unit("energy", "eV", "electronvolt", "1.602176634e-19", "J", True)
_unit("energy", "cal", "calorie", "4.184", "J", True)
_unit("energy", "Btu", "British thermal unit, BTU", "1055.05585262", "J")
_unit("energy", "Wh", "watt hour", "3600", "J", True)
_unit("energy", "erg", "erg", "1e-7", "J")
_unit("power", "W", "watt", "1", "J/s", True)
_unit("power", "hp", "horsepower", "745.69987158227022", "W")
_unit("pressure", "Pa", "pascal", "1", "N/m^2", True)
_unit("pressure", "bar", "bar", "100000", "Pa", True)
_unit("pressure", "atm", "standard atmosphere, atmosphere", "101325", "Pa")
_unit("pressure", "torr", "torr, Torr", lambda: Num(101325) / 760, "Pa")
_unit("pressure", "mmHg", "millimeter of mercury", "133.322387415", "Pa")
_unit("pressure", "inHg", "inch of mercury", "3386.388640341", "Pa")
_unit("pressure", "psi", "pound per square inch",
      lambda: Num("4.4482216152605") / Num("0.00064516"), "Pa")
_unit("temperature", "degC", "degree Celsius, celsius, Celsius, °C", "1", "K")
_unit("temperature", "degF", "degree Fahrenheit, fahrenheit, Fahrenheit, °F",
      lambda: Num(5) / 9, "K")
_unit("temperature", "degR", "degree Rankine, rankine", lambda: Num(5) / 9, "K")
_unit("charge", "C", "coulomb", "1", "A s", True)
_unit("charge", "Ah", "ampere hour", "3600", "C", True)
_unit("voltage", "V", "volt", "1", "J/C", True)
_unit("resistance", "ohm", "ohm, Ω, Ω", "1", "V/A", True)
_unit("conductance", "S", "siemens", "1", "A/V", True)
_unit("capacitance", "F", "farad", "1", "C/V", True)
_unit("magnetic flux", "Wb", "weber", "1", "V s", True)
_unit("magnetic field", "T", "tesla", "1", "Wb/m^2", True)
_unit("magnetic field", "gauss", "gauss", "0.0001", "T")
_unit("inductance", "H", "henry, henries", "1", "Wb/A", True)
_unit("light", "lm", "lumen", "1", "cd", True)
_unit("light", "lx", "lux", "1", "lm/m^2", True)
_unit("light", "dpt", "diopter, dioptre", "1", "1/m")
_unit("radioactivity", "Bq", "becquerel", "1", "1/s", True)
_unit("radioactivity", "Ci", "curie", "3.7e10", "Bq", True)
_unit("radioactivity", "Gy", "gray", "1", "J/kg", True)
_unit("radioactivity", "Sv", "sievert", "1", "J/kg", True)
_unit("radioactivity", "rem", "rem", "0.01", "Sv", True)
_unit("viscosity", "P", "poise", "0.1", "Pa s", True)
_unit("ratio", "%", "percent", "0.01")
_unit("ratio", "dB", "decibel")

UNITS["degC"].offset = "273.15"
UNITS["degF"].offset = lambda: Num("459.67") * 5 / 9


def is_offset(units):
    """Is this a temperature in degC or degF, which don't start at absolute zero?"""
    return len(units) == 1 and next(iter(units.items())) in (("degC", 1), ("degF", 1))


def find(name):
    """(prefix as a power of ten, Unit, how to write it) for one unit's name."""
    if name in _FOUND:
        return _FOUND[name]
    found = _look_up(name)
    if found is None:
        raise ValueError(f"unknown unit: {name!r}. units() lists all of them")
    _FOUND[name] = found
    return found


def _look_up(name):
    name = name.replace("µ", "u").replace("μ", "u")
    for word in (name, name[:-1] if len(name) > 3 and name.endswith("s") else name):
        symbol = word if word in UNITS else _NAMES.get(word)
        if symbol:
            return 0, UNITS[symbol], symbol
        for short, (long, power) in PREFIXES.items():
            rest = word[len(short):]
            unit = UNITS.get(rest if rest.isascii() else _NAMES.get(rest))      # also kΩ
            if word.startswith(short) and unit and unit.prefixes:
                return power, unit, short + unit.symbol
            rest = _NAMES.get(word[len(long):])
            if word.startswith(long) and rest and UNITS[rest].prefixes:
                return power, UNITS[rest], short + rest
    return None


_DIMENSIONS = {symbol: tuple(Fraction(int(symbol == b)) for b in BASE) for symbol in BASE}


def dimension(units):
    """The powers of kg, m, s, A, K, mol and cd in {symbol: power}."""
    total = NOTHING
    for symbol, power in units.items():
        if symbol not in _DIMENSIONS:
            _DIMENSIONS[symbol] = dimension(read(find(symbol)[1].others))
        total = tuple(a + b * power for a, b in zip(total, _DIMENSIONS[symbol]))
    return total


def power_of(x, power):
    """x to the power of a Fraction."""
    if power.denominator == 1:
        return x ** int(power)
    return x ** (Num(power.numerator) / power.denominator)


def factor(units):
    """How large this unit is, in kg, m, s, A, K, mol and cd."""
    total = Num(1)
    for symbol, power in units.items():
        if symbol in BASE:
            continue
        ten, unit, _ = find(symbol)
        size = Num(unit.size) if isinstance(unit.size, str) else unit.size()
        total *= power_of(size * Num(10) ** ten * factor(read(unit.others)), power)
    return total


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

_SMALL = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_TOKEN = re.compile(r"\s*(?:(\*\*|\^)\s*(\(\s*-?\d+\s*(?:/\s*\d+)?\s*\)|-?\d+)"
                    r"|([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)|(°[CF]?|%|[^\W\d_⁰¹²³⁴⁵⁶⁷⁸⁹]+(?:_[^\W\d_⁰¹²³⁴⁵⁶⁷⁸⁹]+)*)"
                    r"|([*·⋅×/()])|(1)(?!\d))")
_READ = {}


def _tokens(text):
    found, at = [], 0
    text = text.rstrip()
    while at < len(text):
        match = _TOKEN.match(text, at)
        if not match:
            raise ValueError(f"can't read the unit {text!r}")
        _, power, small, name, sign, one = match.groups()
        if power or small:
            power = power.strip("()").replace(" ", "") if power else small.translate(_SMALL)
            try:
                found.append(("power", Fraction(power)))
            except (ValueError, ZeroDivisionError):
                raise ValueError(f"can't read the unit {text!r}") from None
        else:
            found.append(("name", name) if name else ("sign", sign or one))
        at = match.end()
    return found


def read(text):
    """'kg m/s^2' as {'kg': 1, 'm': 1, 's': -2}."""
    if text not in _READ:
        tokens = _tokens(text)
        units, at = _read_product(tokens, 0, text) if tokens else ({}, 0)
        if at < len(tokens):
            raise ValueError(f"can't read the unit {text!r}")
        _READ[text] = units
    return dict(_READ[text])


def _read_product(tokens, at, text):
    total, sign, divided, spelled = {}, 1, False, True
    while True:
        part, at = _read_one(tokens, at, text)
        if divided and sign == 1 and not spelled:
            raise ValueError(f"{text!r} could mean two things. Write parentheses, like J/(kg K)")
        for symbol, power in part.items():
            total[symbol] = total.get(symbol, 0) + sign * power
        divided = divided or sign == -1
        if at == len(tokens) or tokens[at] == ("sign", ")"):
            return {s: p for s, p in total.items() if p}, at
        spelled = tokens[at][0] == "sign" and tokens[at][1] in "*·⋅×/"
        sign = -1 if tokens[at] == ("sign", "/") else 1
        at += spelled


def _read_one(tokens, at, text):
    kind, value = tokens[at] if at < len(tokens) else (None, None)
    at += 1
    if kind == "name":
        part = {find(value)[2]: Fraction(1)}
    elif value == "1":
        part = {}
    elif value == "(":
        part, at = _read_product(tokens, at, text)
        if at == len(tokens):
            raise ValueError(f"a ) is missing in the unit {text!r}")
        at += 1
    else:
        raise ValueError(f"can't read the unit {text!r}")
    if at < len(tokens) and tokens[at][0] == "power":
        part = {s: p * tokens[at][1] for s, p in part.items()}
        at += 1
    return part, at


def write(units):
    """{'kg': 1, 'm': 1, 's': -2} as 'kg m/s^2'."""
    def show(symbol, power):
        if power == 1:
            return symbol
        return f"{symbol}^{power}" if power.denominator == 1 else f"{symbol}^({power})"
    above = [show(s, Fraction(p)) for s, p in units.items() if p > 0]
    below = [show(s, Fraction(-p)) for s, p in units.items() if p < 0]
    if not below:
        return " ".join(above)
    under = " ".join(below)
    return f"{' '.join(above) or '1'}/{under if len(below) == 1 else f'({under})'}"


# The units with a name of their own that .si() uses.
_NAMED = {}
for _symbol in ("N", "J", "W", "Pa", "C", "V", "ohm", "F", "Wb", "T", "H"):
    _NAMED[dimension({_symbol: Fraction(1)})] = _symbol


def si_units(powers):
    """The SI unit for a dimension, as {symbol: power}."""
    if powers in _NAMED:
        return {_NAMED[powers]: Fraction(1)}
    return {symbol: power for symbol, power in zip(BASE, powers) if power}
