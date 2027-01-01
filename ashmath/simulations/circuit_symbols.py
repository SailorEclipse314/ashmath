"""How the parts of a circuit are drawn, as lines."""

from ..core import float_functions as floats

__all__ = []

# Half of the length of each symbol.
_HALF = {"resistor": 0.45, "lamp": 0.27, "capacitor": 0.08, "inductor": 0.48, "battery": 0.08, "source": 0.3, "square": 0.3, "triangle": 0.3,
         "current": 0.3, "switch": 0.35, "button": 0.35, "diode": 0.17, "led": 0.17, "zener": 0.17}


def _circle(r, x=0.0, y=0.0, many=32):
    return [(x + r * floats.cos(2 * floats.pi * k / many), y + r * floats.sin(2 * floats.pi * k / many)) for k in range(many + 1)]


def _lines(kind):
    """The symbol along the x axis, around the middle."""
    h = _HALF[kind]
    if kind == "resistor":
        return [[(-h, 0)] + [(-h + (k + 0.5) * h / 4, 0.15 if k % 2 else -0.15) for k in range(8)] + [(h, 0)]]
    if kind == "lamp":
        d = h * floats.sqrt(0.5)
        return [_circle(h), [(-d, -d), (d, d)], [(-d, d), (d, -d)]]
    if kind == "capacitor":
        return [[(-h, -0.25), (-h, 0.25)], [(h, -0.25), (h, 0.25)]]
    if kind == "inductor":
        r = h / 4
        return [[(-h + r * (2 * k + 1 - floats.cos(floats.pi * j / 10)), r * 1.3 * floats.sin(floats.pi * j / 10)) for k in range(4) for j in range(11)]]
    if kind == "battery":
        return [[(-h, -0.14), (-h, 0.14)], [(h, -0.28), (h, 0.28)], [(h + 0.1, 0.2), (h + 0.22, 0.2)], [(h + 0.16, 0.14), (h + 0.16, 0.26)]]
    if kind == "current":
        return [_circle(h), [(-0.18, 0), (0.18, 0)], [(0.06, 0.1), (0.18, 0), (0.06, -0.1)]]
    if kind == "source":
        return [_circle(h), [(0.18 * (k / 10 - 1), 0.12 * floats.sin(floats.pi * k / 10)) for k in range(21)]]
    if kind == "square":
        return [_circle(h), [(-0.18, 0), (-0.18, 0.11), (0, 0.11), (0, -0.11), (0.18, -0.11), (0.18, 0)]]
    if kind == "triangle":
        return [_circle(h), [(-0.18, 0), (-0.09, 0.12), (0.09, -0.12), (0.18, 0)]]
    lines = [[(-h, 0.18), (-h, -0.18), (h, 0), (-h, 0.18)], [(h, -0.18), (h, 0.18)]]       # diodes
    if kind == "led":
        for x in (-0.05, 0.1):
            lines += [[(x, 0.22), (x + 0.12, 0.38)], [(x + 0.03, 0.36), (x + 0.12, 0.38), (x + 0.12, 0.29)]]
    if kind == "zener":
        lines[1] = [(h - 0.09, -0.22), (h, -0.18), (h, 0.18), (h + 0.09, 0.22)]
    return lines


def _turned(points, a, b, size):
    """From along the x axis to the line from a to b."""
    x, y = b[0] - a[0], b[1] - a[1]
    long = floats.hypot(x, y)
    x, y = x / long * size, y / long * size
    return [((a[0] + b[0]) / 2 + p * x - q * y, (a[1] + b[1]) / 2 + p * y + q * x) for p, q in points]


def symbol(kind, a, b):
    """(leads with the end that each has the voltage of, the lines, where its name goes). The lines of a switch are in a dict: closed or not."""
    long, h = floats.dist(a, b), _HALF[kind]
    size = min(1.0, 0.8 * long)
    one, two = _turned([(-h, 0), (h, 0)], a, b, size)
    leads = [([a, one], a), ([two, b], b)]
    if kind == "switch":
        lines = {True: [_turned([(-h, 0), (h, 0.02)], a, b, size)], False: [_turned([(-h, 0), (h * 0.8, 0.32)], a, b, size)]}
    elif kind == "button":
        lines = {closed: [_turned(line, a, b, size) for line in ([(-h, y), (h, y)], [(0, y), (0, y + 0.2)], [(-0.1, y + 0.2), (0.1, y + 0.2)])]
                 for closed, y in ((True, 0.02), (False, 0.14))}
    else:
        lines = [_turned(line, a, b, size) for line in _lines(kind)]
    # Below a part that lies, and to the right of one that stands.
    lies = abs(b[0] - a[0]) >= abs(b[1] - a[1])
    middle = [(p + q) / 2 for p, q in zip(a, b)]
    at = (middle[0] - 0.4 * size, middle[1] - 0.62 * size) if lies else (middle[0] + 0.32 * size, middle[1] - 0.12)
    return leads, lines, at


def ground(place):
    x, y = place
    return [[(x, y), (x, y - 0.2)]] + [[(x - w, y - 0.2 - d), (x + w, y - 0.2 - d)] for w, d in ((0.24, 0), (0.15, 0.09), (0.06, 0.18))]


def _inside(places):
    """(the middle of the other two, the direction to it from the first)"""
    middle = [(p + q) / 2 for p, q in zip(places[1], places[2])]
    x, y = middle[0] - places[0][0], middle[1] - places[0][1]
    long = floats.hypot(x, y) or 1.0
    return middle, (x / long, y / long), long


def _transistor_points(places):
    """Where the leads of a transistor meet it: the first one, the second one and the third one."""
    (bx, by), c, e = places
    _, (x, y), long = _inside(places)
    bar = (bx + 0.55 * long * x, by + 0.55 * long * y)
    apart = [q - p for p, q in zip(e, c)]
    return bar, tuple(b + 0.14 * v for b, v in zip(bar, apart)), tuple(b - 0.14 * v for b, v in zip(bar, apart)), apart, (x, y)


def transistor(kind, places):
    base, c, e = places
    bar, up, down, apart, (x, y) = _transistor_points(places)
    lines = [[tuple(b + f * v for b, v in zip(bar, apart)) for f in (-0.25, 0.25)]]
    field = kind.endswith("mos")
    if field:                                 # the gate doesn't touch it
        bar = (bar[0] - 0.12 * x, bar[1] - 0.12 * y)
        lines.append([tuple(b + f * v for b, v in zip(bar, apart)) for f in (-0.18, 0.18)])
    # An arrow at the emitter, in the way of the current.
    a, b = (down, e) if kind in ("npn", "nmos") else (e, down)
    dx, dy = b[0] - a[0], b[1] - a[1]
    long = floats.hypot(dx, dy)
    dx, dy = dx / long, dy / long
    f = 0.35 if kind in ("npn", "nmos") else 0.75
    tip = (a[0] + dx * long * f, a[1] + dy * long * f)
    lines.append([(tip[0] - 0.16 * dx + s * 0.1 * dy, tip[1] - 0.16 * dy - s * 0.1 * dx) for s in (1,)] + [tip]
                 + [(tip[0] - 0.16 * dx - 0.1 * dy, tip[1] - 0.16 * dy + 0.1 * dx)])
    at = (bar[0] + 0.3 * x + 0.08, bar[1] + 0.3 * y - 0.12)
    return [([base, bar], base), ([up, c], c), ([down, e], e)], lines, at


def _amplifier_points(places):
    one, two, out = places
    middle = [(p + q) / 2 for p, q in zip(one, two)]
    x, y = out[0] - middle[0], out[1] - middle[1]
    ahead = lambda p, f: (p[0] + f * x, p[1] + f * y)
    return ahead(one, 0.2), ahead(two, 0.2), ahead(middle, 0.85), ahead


def amplifier(kind, places):
    one, two, out = places
    a, b, tip, ahead = _amplifier_points(places)
    wide = [q - p for p, q in zip(a, b)]
    corners = [tuple(p - 0.35 * v for p, v in zip(a, wide)), tuple(p + 0.35 * v for p, v in zip(b, wide))]
    lines = [[corners[0], corners[1], tip, corners[0]]]
    s = 0.08
    for (px, py), plus in ((ahead(one, 0.3), True), (ahead(two, 0.3), False)):
        lines.append([(px - s, py), (px + s, py)])
        if plus:
            lines.append([(px, py - s), (px, py + s)])
    at = (tip[0] - 0.4, tip[1] - 0.55)
    return [([one, a], one), ([two, b], two), ([tip, out], out)], lines, at


def leads_of(kind, places):
    """The ways of the currents through a part."""
    if kind == "amplifier":
        a, b, tip, _ = _amplifier_points(places)
        return [[places[0], a], [places[1], b], [places[2], tip]]
    if len(places) == 3:
        bar, up, down, _, _ = _transistor_points(places)
        return [[places[0], bar], [places[1], up], [places[2], down]]
    return [list(places[k:k + 2]) for k in range(0, len(places), 2)]
