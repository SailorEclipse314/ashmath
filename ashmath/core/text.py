"""Reading numbers from text and writing them out."""

from .integers import _int_to_str, _str_to_int
from .arithmetic import ZERO, _abs, _cmp, _norm, _round, _top

__all__ = []


def _parse_real(s):
    body = s[1:] if s[:1] in ("+", "-") else s
    mantissa, has_e, exponent = body.partition("e")
    whole, _, fraction = mantissa.partition(".")
    exp_digits = exponent[1:] if exponent[:1] in ("+", "-") else exponent

    def is_digits(text):
        return all(c in "0123456789" for c in text)

    if (not whole + fraction or not is_digits(whole + fraction)
            or not is_digits(exp_digits) or (has_e and not exp_digits)):
        raise ValueError
    m = _str_to_int(whole + fraction)
    return _norm(-m if s[0] == "-" else m, int(exponent or 0) - len(fraction))


def _parse(text):
    """Read '1.5', '-2e10', '3+4i', '3 - 4j', 'i', '(1+2j)' ..."""
    s = " ".join(text.lower().split())
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    for sign in "+-":
        s = s.replace(" " + sign, sign).replace(sign + " ", sign)
    try:
        if s[-1:] not in ("i", "j"):
            return _parse_real(s), ZERO
        s = s[:-1]
        # the imaginary part starts at the last sign that isn't an exponent's
        k = len(s) - 1
        while k > 0 and not (s[k] in "+-" and s[k - 1] != "e"):
            k -= 1
        k = max(k, 0)
        re, im = s[:k], s[k:]
        if im in ("", "+", "-"):
            im += "1"
        return (_parse_real(re) if re else ZERO), _parse_real(im)
    except ValueError:
        raise ValueError(f"not a number: {text!r}") from None


def _show(x):
    m, e = x
    return _show_digits(m < 0, _int_to_str(abs(m)), e)


def _show_digits(negative, s, e):
    """The number with the digits s, times 10**e."""
    if s == "0":
        return "0"
    sign = "-" if negative else ""
    top = len(s) - 1 + e
    if top < -7 or e > max(len(s), 20):               # scientific
        return f"{sign}{s[0]}{'.' + s[1:] if s[1:] else ''}e{top:+d}"
    if e >= 0:
        return sign + s + "0" * e
    s = s.zfill(1 - e)
    return f"{sign}{s[:e]}.{s[e:]}"


def _to_places(x, places):
    """Round to a number of digits after the decimal point."""
    if not x[0]:
        return ZERO
    keep = _top(x) + 1 + places
    if keep < 0:
        return ZERO
    if keep == 0:     # e.g. 0.6 to 0 places: is it past the halfway point?
        past = _cmp(_abs(x), (5, -places - 1)) > 0
        return _norm((1 if x[0] > 0 else -1) if past else 0, -places)
    return _round(x, keep)


def _show_places(x, places):
    m, e = _to_places(x, places)
    s = _int_to_str(abs(m) * 10 ** (e + places)).zfill(places + 1)
    if places:
        s = s[:-places] + "." + s[-places:]
    return ("-" if m < 0 else "") + s


def _join(re, im):
    """Combine the two parts' text as 'a + bi'. re is None to leave it out."""
    sign, im = ("-", im[1:]) if im.startswith("-") else ("+", im)
    im = ("" if im == "1" else im) + "i"
    if re is None:
        return im if sign == "+" else "-" + im
    return f"{re} {sign} {im}"
