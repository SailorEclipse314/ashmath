"""Points and weights for integrals over the space around a molecule: spheres around each atom, and Becke's way to share the space between."""

from array import array
from functools import lru_cache
from itertools import permutations, product

from ..core import float_functions as floats
from . import integrals

__all__ = []

# Lebedev's points on a sphere: one of each kind, and its weight. The others are its mirrors and its turns.
_SPHERES = {
    50: [((0.0, 0.0, 1.0), 0.0126984126984127), ((0.0, 1.0, 1.0), 0.02257495590828924), ((1.0, 1.0, 1.0), 0.02109375),
         ((0.3015113445777636, 0.3015113445777636, 0.9045340337332909), 0.02017333553791887)],
    110: [((0.0, 0.0, 1.0), 0.003828270494937162), ((1.0, 1.0, 1.0), 0.009793737512487513), ((0.1851156353447362, 0.1851156353447362, 0.9651240350865941), 0.008211737283191111),
          ((0.21595729184584844, 0.6904210483822922, 0.6904210483822922), 0.009942814891178103), ((0.3956894730559419, 0.3956894730559419, 0.8287699812525923), 0.009595471336070962),
          ((0.0, 0.4783690288121502, 0.8781589106040661), 0.009694996361663029)],
    194: [((0.0, 0.0, 1.0), 0.001782340447244611), ((0.0, 1.0, 1.0), 0.005716905949977102), ((1.0, 1.0, 1.0), 0.005573383178848738),
          ((0.3141969941825863, 0.6712973442695226, 0.6712973442695226), 0.005608704082587997), ((0.2892465627575439, 0.2892465627575439, 0.9125090968674737), 0.005158237711805383),
          ((0.4446933178717437, 0.4446933178717437, 0.7774932193147671), 0.005518771467273614), ((0.1299335447650067, 0.1299335447650067, 0.9829723027072532), 0.004106777028169394),
          ((0.0, 0.3457702197611283, 0.9383192181375916), 0.005051846064614808), ((0.159041710538353, 0.525118572443642, 0.8360360154824589), 0.005530248916233094)],
    302: [((0.0, 0.0, 1.0), 0.0008545911725128148), ((1.0, 1.0, 1.0), 0.003599119285025571), ((0.3515640345570105, 0.3515640345570105, 0.8676436245440834), 0.003449788424305883),
          ((0.37103417838482095, 0.6566329410219612, 0.6566329410219612), 0.003604822601419882), ((0.4729054132581005, 0.4729054132581005, 0.7434520429875557), 0.003576729661743367),
          ((0.09618308522614784, 0.09618308522614784, 0.9907056213794081), 0.002352101413689164), ((0.2219645236294178, 0.2219645236294178, 0.9494543172264431), 0.003108953122413675),
          ((0.12923867271051442, 0.7011766416089545, 0.7011766416089545), 0.003650045807677255), ((0.0, 0.2644152887060663, 0.964408914879206), 0.002982344963171804),
          ((0.0, 0.5718955891878961, 0.8203264198277593), 0.00360082093221646), ((0.2510034751770465, 0.5448677372580774, 0.8000727494073951), 0.003571540554273387),
          ((0.1233548532583327, 0.4127724083168531, 0.9024425295330004), 0.00339231220500617)]}

# Slater's radii of atoms (1964) in angstrom, hydrogen to argon.
_SIZES = (0.35, 1.40, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 1.50, 1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 1.80)


@lru_cache(maxsize=None)
def sphere(count):
    """[(x, y, z, weight)] whose weights add up to 1."""
    out = []
    for point, w in _SPHERES[count]:
        size = floats.sqrt(sum(c * c for c in point))
        point = [c / size for c in point]
        for p in sorted(set(permutations(point))):
            out += [(*(s * c for s, c in zip(signs, p)), w) for signs in product(*[(1, -1) if c else (1,) for c in p])]
    return out


@lru_cache(maxsize=None)
def rays(count):
    """[(distance, weight)] from 0 to inf, dense near the nucleus (Treutler and Ahlrichs, 1995)."""
    out = []
    for i in range(count, 0, -1):
        angle = i * floats.pi / (count + 1)
        x = floats.cos(angle)
        away = floats.log(2 / (1 - x))
        r = (1 + x) ** 0.6 / floats.log(2) * away
        slope = (1 + x) ** 0.6 / floats.log(2) * (0.6 / (1 + x) * away + 1 / (1 - x))
        out.append((r, floats.pi / (count + 1) * floats.sin(angle) * slope * r * r * 4 * floats.pi))
    return out


def molecular_grid(places, charges, radial, angular):
    """(points, weights) as bytes, for places in Bohr radii."""
    points, weights, owner = [], [], []
    for atom, (p, z) in enumerate(zip(places, charges)):
        size = _SIZES[z - 1] if z <= len(_SIZES) else 1.3
        for r, w in rays(radial):
            count = angular if r > 0.9 * size else min(angular, 110 if r > 0.45 * size else 50)       # the cloud is round near the nucleus
            for x, y, t, v in sphere(count):
                points.append((p[0] + r * x, p[1] + r * y, p[2] + r * t))
                weights.append(w * v)
                owner.append(atom)
    moves = []
    for a in charges:
        row = []
        for b in charges:
            x, y = (floats.sqrt(_SIZES[z - 1] if z <= len(_SIZES) else 1.3) for z in (a, b))
            u = (x / y - 1) / (x / y + 1)
            row.append(max(-0.5, min(0.5, u / (u * u - 1))))
        moves.append(row)
    points = integrals.to_bytes(points)
    parts = array("d", integrals.shares(points, places, moves, owner))
    keep = [k for k, (w, s) in enumerate(zip(weights, parts)) if w * s > 1e-16]
    x = array("d", points)
    return array("d", [c for k in keep for c in x[3 * k:3 * k + 3]]).tobytes(), array("d", [weights[k] * parts[k] for k in keep]).tobytes()
