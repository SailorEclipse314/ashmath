"""The best shape of a molecule, transition states and vibrations, from the forces on the atoms, and the symmetry of orbitals."""

from ..constants import bohr_radius, hartree_energy
from ..core import float_functions as floats
from ..molecular_physics.molecules import Molecule, MolecularVibrations, _act, _bending, _dot, _unit
from . import integrals
from .basis_sets import ANGSTROM
from .integrals import eigen, turned

__all__ = []

NEWTONS = float(hartree_energy.value) / float(bohr_radius.value) ** 2           # a hartree for each square Bohr radius, in N/m


def _flat(rows):
    return [c for row in rows for c in row]


def moved(molecule, x):
    """The molecule with its atoms at other places, a list of all coordinates in Bohr radii."""
    return Molecule([(s, *[c / ANGSTROM for c in x[3 * i:3 * i + 3]]) for i, s in enumerate(molecule.symbols)], masses=molecule.masses)


def _without_rigid(places, vectors):
    """Takes moving and turning the whole molecule out of some vectors."""
    from ..molecular_physics.molecules import _rigid
    n = len(places)
    middle = [sum(c) / n for c in zip(*places)]
    whole = _rigid([[a - b for a, b in zip(p, middle)] for p in places], [1.0] * n)
    out = []
    for v in vectors:
        for u in whole:
            c = _dot(u, v)
            v = [a - c * b for a, b in zip(v, u)]
        out.append(v)
    return out


def _first_guess(molecule, places):
    """A rough matrix of second derivatives: springs for bonds and angles, as in most molecules."""
    n = 3 * len(places)
    H = [[0.03 * (i == j) for j in range(n)] for i in range(n)]
    bonds = MolecularVibrations._bonds(molecule)
    rows = []
    for i, j in bonds:
        u = _unit([a - b for a, b in zip(places[i], places[j])])
        row = [0.0] * n
        row[3 * i:3 * i + 3], row[3 * j:3 * j + 3] = u, [-c for c in u]
        rows.append((0.45, row))
    for j in range(len(places)):
        near = [b if a == j else a for a, b in bonds if j in (a, b)]
        for x, i in enumerate(near):
            rows += [(0.16, row) for q in near[x + 1:] for row in _bending(places, i, j, q)]
    for k, row in rows:
        for a, x in enumerate(row):
            if x:
                H[a] = [u + k * x * y for u, y in zip(H[a], row)]
    return H


def second_derivatives(mean_field, step=0.005, dipoles=False):
    """The matrix of second derivatives of the energy in hartrees for each square Bohr radius, and the slopes of the dipole in debye for each."""
    x, out, turns = _flat(mean_field.basis._places), [], []
    for k in range(len(x)):
        sides = []
        for sign in (1, -1):
            other = list(x)
            other[k] += sign * step
            sides.append(mean_field._again(moved(mean_field.molecule, other)))
        up, down = (_flat(side._slopes()) for side in sides)
        out.append([(a - b) / (2 * step) for a, b in zip(up, down)])
        if dipoles:
            turns.append([(a - b) / (2 * step) for a, b in zip(sides[0]._dipole(), sides[1]._dipole())])
    return [[(out[i][j] + out[j][i]) / 2 for j in range(len(x))] for i in range(len(x))], turns


def optimized(start, saddle, steps):
    now, longest = start, 0.3
    x, g = _flat(now.basis._places), _flat(now._slopes())
    if len(x) == 3:
        return start
    H = second_derivatives(now)[0] if saddle else _first_guess(now.molecule, now.basis._places)
    follow = None
    for _ in range(steps):
        places = [x[k:k + 3] for k in range(0, len(x), 3)]
        g, = _without_rigid(places, [g])
        if max(map(abs, g)) < 2e-5:
            return now
        values, vectors = eigen(H)
        flat = [floats.sqrt(_dot(v, v)) for v in _without_rigid(places, vectors)]     # 0 for the motion of the whole molecule
        real = [k for k, size in enumerate(flat) if size > 0.1]
        up = None
        if saddle:
            up = real[0] if follow is None else max(real, key=lambda k: abs(_dot(vectors[k], follow)))
            follow = vectors[up]
        step = [0.0] * len(x)
        for k in real:
            slope = _dot(g, vectors[k])
            h = max(abs(values[k]), 0.01)
            # the shift of a rational function with this slope and curvature
            c = -2 * slope / (h + floats.sqrt(h * h + 4 * slope * slope))
            c = -c if k == up else c
            step = [s + c * v for s, v in zip(step, vectors[k])]
        step, = _without_rigid(places, [step])
        size = floats.sqrt(_dot(step, step))
        if size > longest:
            step = [c * longest / size for c in step]
        expected = _dot(g, step) + _dot(step, _act(H, step)) / 2
        new_x = [a + b for a, b in zip(x, step)]
        new = now._again(moved(now.molecule, new_x))
        gain = new._energy - now._energy
        if not saddle and gain > 1e-7 and gain > -0.1 * expected:
            longest = min(size, longest) / 3                                    # too far: try again nearer
            if longest > 1e-5:
                new_g = _flat(new._slopes())
                H = _updated(H, step, [a - b for a, b in zip(new_g, g)], False)
                continue
        elif expected and 0.5 < gain / expected < 1.5:
            longest = min(2 * longest, 0.6)
        new_g = _flat(new._slopes())
        H = _updated(H, step, [a - b for a, b in zip(_without_rigid([new_x[k:k + 3] for k in range(0, len(x), 3)], [new_g])[0], g)], saddle)
        now, x, g = new, new_x, new_g
    raise ArithmeticError("no such shape after so many steps. The molecule may fall apart, or steps= must be larger")


def _updated(H, s, y, saddle):
    """A better matrix of second derivatives after a step s that changed the slopes by y."""
    Hs = _act(H, s)
    if not saddle:                                                             # Broyden, Fletcher, Goldfarb and Shanno
        sy, sHs = _dot(s, y), _dot(s, Hs)
        if sy < 1e-3 * sHs or sHs <= 0:
            return H
        return [[h + a * b / sy - c * d / sHs for h, b, d in zip(row, y, Hs)] for row, a, c in zip(H, y, Hs)]
    r = [a - b for a, b in zip(y, Hs)]                                          # Bofill's mix, which keeps a direction that goes down
    rs, rr, ss = _dot(r, s), _dot(r, r), _dot(s, s)
    if rr < 1e-20 or ss < 1e-20:
        return H
    f = rs * rs / (rr * ss)
    out = []
    for i, row in enumerate(H):
        line = []
        for j, h in enumerate(row):
            one = r[i] * r[j] / rs if abs(rs) > 1e-12 else 0.0
            two = (r[i] * s[j] + s[i] * r[j]) / ss - rs * s[i] * s[j] / (ss * ss)
            line.append(h + f * one + (1 - f) * two)
        out.append(line)
    return out


def vibrations(mean_field):
    molecule = mean_field.molecule
    H, dipoles = second_derivatives(mean_field, dipoles=True)
    out = MolecularVibrations._of(molecule, [[c * NEWTONS for c in row] for row in H])
    # 1 (debye/angstrom)^2 for each atomic mass unit is 42.2561 km/mol
    from .hartree_fock import _shown
    out.intensities = []
    for v in out._vectors:
        way = [c * s for c, s in zip(v, out._scale)]
        out.intensities.append(_shown(42.2561 * sum(_dot(way, [row[k] * ANGSTROM for row in dipoles]) ** 2 for k in range(3)), 6, 1))
    return out


# ----- symmetry of orbitals -----

def _groups(values, count):
    out = []
    for k in range(len(values)):
        if out and values[k] - values[out[-1][-1]] < 1e-5:
            out[-1].append(k)
        elif k >= count:
            break
        else:
            out.append([k])
    return out


def orbital_symmetries(mean_field, count):
    molecule, C = mean_field.molecule, mean_field._C[0]
    group, shells = molecule.point_group, mean_field.basis._shells
    places, m = molecule._centered()
    middle = [_dot(m, c) / sum(m) for c in zip(*molecule.places)]
    if group.name == "K*h":
        raise ValueError("this is an atom: its orbitals are s, p, d and so on")
    # Some places without any symmetry, near the atoms
    spots = [[c + 0.9 * floats.sin(7.3 * i + 2.1 * k + 1.7 * j * j) for k, c in enumerate(p)] for i, p in enumerate(places) for j in range(12)]
    operations = group._operations
    if group.linear:
        axis = _unit(max(places, key=lambda p: _dot(p, p)))
        operations = operations + [_turn(axis, 1.0), _turn(axis, 2.0), _mirror(axis)]
    values = []
    for M in operations:                                                        # the orbitals at the places that come there
        back = turned(M)
        found = integrals.values_at(shells, [[(c + d) * ANGSTROM for c, d in zip(_act(back, p), middle)] for p in spots])
        values.append([[_dot(row, v) for row in C[:count + 12]] for v in found])
    out = []
    for members in _groups(mean_field._values[0], count):
        if members[-1] >= len(values[0][0]):
            out += ["?"] * len(members)
            continue
        here = [[row[k] for k in members] for row in values[0]]
        square = [[_dot(a, b) for b in turned(here)] for a in turned(here)]
        characters = []
        for now in values:
            right = [[_dot(a, [row[k] for row in now]) for k in members] for a in turned(here)]
            characters.append(_trace_of_solution(square, right))
        out += _linear_names(group, characters, len(members)) if group.linear else _names(group, characters)
    return out[:count]


def _trace_of_solution(A, B):
    from .hartree_fock import _solved
    return sum((_solved(A, [row[k] for row in B]) or [0.0] * len(A))[k] for k in range(len(A)))


def _turn(axis, angle):
    c, s = floats.cos(angle), floats.sin(angle)
    x, y, z = axis
    cross = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
    return [[c * (i == j) + s * cross[i][j] + (1 - c) * axis[i] * axis[j] for j in range(3)] for i in range(3)]


def _mirror(axis):
    from ..molecular_physics.molecules import _cross
    n = _unit(_cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.8 else [0.0, 1.0, 0.0]))
    return [[float(i == j) - 2 * n[i] * n[j] for j in range(3)] for i in range(3)]


def _names(group, characters):
    sizes = {name: round(row[0]) for name, row in group._table()}
    names = [name for name, times in group.decompose(characters).items() for _ in range(times * sizes[name])]
    return names if len(names) == round(characters[0]) else ["?"] * round(characters[0])


def _linear_names(group, characters, count):
    """Sigma has the character 1 for every turn by an angle, Pi has 2*cos(angle), Delta 2*cos(2*angle)."""
    *fixed, one, two, mirror = characters
    tail = "" if group.name != "D*h" else "g" if fixed[1] > 0 else "u"
    if count == 1:
        return ["Sigma" + tail + ("+" if mirror > 0 else "-")]
    for m, name in enumerate(("Pi", "Delta", "Phi", "Gamma"), 1):
        if count == 2 and abs(one - 2 * floats.cos(m)) < 0.05 and abs(two - 2 * floats.cos(2 * m)) < 0.05:
            return [name + tail] * 2
    return ["?"] * count
