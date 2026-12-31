"""Reading and writing numbers with an uncertainty: '9.81 +- 0.02 m/s^2' and '9.81(2) m/s^2'."""

import re

from ..core.arithmetic import _top
from ..core.num import Num
from ..physics.unit_table import read

__all__ = []

_DIGITS = r"(?:\d+\.?\d*|\.\d+)"
_TEN = r"(?:[eE]([+-]?\d+)|\s*[x×*]\s*10\s*(?:\^|\*\*)\s*([+-]?\d+))?"
_SIGN = r"\s*(?:\+-|\+/-|±)\s*"
_BRACKETS = re.compile(rf"\s*([+-]?{_DIGITS})\(({_DIGITS})\){_TEN}(?![\d.(])(.*)", re.S)                         # 9.81(2)e3 m
_BOTH = re.compile(rf"\s*\(\s*([+-]?{_DIGITS}(?:[eE][+-]?\d+)?){_SIGN}({_DIGITS}(?:[eE][+-]?\d+)?)\s*\){_TEN}(.*)", re.S)       # (9.81 +- 0.02)e3 m
_PLAIN = re.compile(rf"\s*([+-]?{_DIGITS}(?:[eE][+-]?\d+)?){_SIGN}({_DIGITS}(?:[eE][+-]?\d+)?)\s*(%)?(?![\d.])(.*)", re.S)       # 9.81 +- 0.02 m


def read_measurement(text):
    """(value, uncertainty, units) of a text, or None if it has no uncertainty."""
    match = _BRACKETS.fullmatch(text)
    if match:
        number, gap, e, ten, unit = match.groups()
        value, off = Num(number), Num(gap)
        if "." not in gap:                                # it counts the last digits
            off *= Num(10) ** -len(number.partition(".")[2])
    else:
        match = _BOTH.fullmatch(text)
        if match:
            number, gap, e, ten, unit = match.groups()
            value, off = Num(number), Num(gap)
        else:
            match = _PLAIN.fullmatch(text)
            if not match:
                return None
            number, gap, percent, unit = match.groups()
            value, off, e, ten = Num(number), Num(gap), None, None
            if percent:
                off = off * abs(value) / 100
    power = e or ten
    if power:
        value, off = value * Num(10) ** int(power), off * Num(10) ** int(power)
    return value, off, read(unit)


def _place(x, digits):
    """The power of ten of the last of so many digits of x, after it is rounded."""
    place = _top(x._re) - digits                          # x is a bit below 10**_top
    lead = abs(x) / Num(10) ** _top(x._re)
    while lead >= 1:                                      # whatever _top counts from
        lead, place = lead / 10, place + 1
    while lead * 10 < 1:
        lead, place = lead * 10, place - 1
    if round(lead * Num(10) ** digits) >= 10 ** digits:   # 0.0996 is 0.10
        place += 1
    return place


def _last_place(gap, digits):
    """The place to round to. "pdg" is the rule of the Particle Data Group."""
    if digits != "pdg":
        if isinstance(digits, bool) or not isinstance(digits, int) or digits < 1:
            raise ValueError('digits must be 1 or more, or "pdg"')
        return _place(gap, digits)
    place = _place(gap, 3)
    return place + (1 if round(gap / Num(10) ** place) < 355 else 2)        # 0.0951 becomes 0.10


def rounded_parts(value, gap, digits=2):
    """(value, uncertainty, power of ten) as texts and a number, rounded to the same place."""
    if not gap:
        return str(value), "0", 0
    place = _last_place(gap, digits)
    top = max(_place(abs(value), 1) if value else place, _place(gap, 1))
    ten = top if top >= 7 or top < -4 or place > 0 and top > 5 else 0
    decimals = max(ten - place, 0)
    scale = Num(10) ** ten
    if place > ten:                                       # 12300 +- 1200
        step = Num(10) ** (place - ten)
        return str(round(value / scale / step) * step), str(round(gap / scale / step) * step), ten
    return f"{value / scale:.{decimals}f}", f"{gap / scale:.{decimals}f}", ten


def shown(value, gap, unit, digits=2, style="+-"):
    """The text of a measurement. style is "+-", "±" or "()"."""
    if style not in ("+-", "±", "()"):
        raise ValueError('style must be "+-", "±" or "()"')
    a, b, ten = rounded_parts(value, gap, digits)
    if not gap:
        return f"{a} {unit}".rstrip()
    if style == "()":
        short = b
        if "." in b and b.startswith("0."):
            short = b[2:].lstrip("0")
        text = f"{a}({short})" + (f"e{ten}" if ten else "")
    else:
        text = f"{a} {style} {b}"
        if ten:
            text = f"({text})e{ten}"
        elif unit:
            text = f"({text})" if unit[0] in "%°" else text
    return f"{text} {unit}".rstrip()
