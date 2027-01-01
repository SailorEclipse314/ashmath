"""The energy and the orbitals of whole atoms: each electron moves in the mean field of the others."""

from functools import lru_cache

from ..core import float_functions as floats
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _rounded
from ..physics.quantities import Quantity
from ..quantum_mechanics.potentials import _float_eigenvalues
from ..representation_theory.angular_momentum import wigner_3j
from .atoms import LETTERS, Atom, ElectronConfiguration

__all__ = ["HartreeFock", "slater_screening"]

_ORDER = 11                             # of the polynomials on each piece


# ----- the radial grid -----

@lru_cache(maxsize=8)
def _lobatto(n):
    """The n + 1 points of Gauss and Lobatto from -1 to 1, their weights, and the matrix for slopes."""
    def legendre(x):
        a, b = 1.0, x
        for k in range(2, n + 1):
            a, b = b, ((2 * k - 1) * x * b - (k - 1) * a) / k
        return b, a
    points = []
    for k in range(n + 1):
        x = -floats.cos(floats.pi * k / n)
        if 0 < k < n:
            for _ in range(60):                                                 # where the slope of P_n is 0
                p, before = legendre(x)
                slope = n * (before - x * p) / (1 - x * x)
                step = slope * (1 - x * x) / (2 * x * slope - n * (n + 1) * p)
                x -= step
                if abs(step) < 1e-16:
                    break
        points.append(x)
    values = [legendre(x)[0] if abs(x) < 1 else (1.0 if x > 0 or n % 2 == 0 else -1.0) for x in points]
    weights = [2 / (n * (n + 1) * v * v) for v in values]
    slopes = [[values[i] / values[j] / (points[i] - points[j]) if i != j else 0.0 for j in range(n + 1)] for i in range(n + 1)]
    for i, row in enumerate(slopes):
        row[i] = -sum(row)
    return points, weights, slopes


class _Grid:
    """Functions of r that are 0 at both ends, by their values at points times the roots of the weights."""

    def __init__(self, charge, far):
        places, size = [0.0], 1.5 / charge
        while places[-1] < far:
            places.append(places[-1] + size)
            size *= 1.6
        self.places = [p * far / places[-1] for p in places]
        points, weights, slopes = _lobatto(_ORDER)
        r, w, pieces = [], [], []
        for a, b in zip(self.places, self.places[1:]):
            half = (b - a) / 2
            first = len(r) - 1 if r else 0
            here = [(a + b) / 2 + half * x for x in points]
            if r:
                w[-1] += half * weights[0]
            else:
                r.append(here[0])
                w.append(half * weights[0])
            r += here[1:]
            w += [half * c for c in weights[1:]]
            pieces.append((first, half))
        n = len(r)
        T = [[0.0] * n for _ in range(n)]                                       # the integrals of slope times slope
        for first, half in pieces:
            for i in range(_ORDER + 1):
                for j in range(_ORDER + 1):
                    T[first + i][first + j] += sum([c * row[i] * row[j] for c, row in zip(weights, slopes)]) / half
        self.r, self.far, self.n = r[1:-1], r[-1], n - 2
        self.w = w[1:-1]
        self.roots = [floats.sqrt(c) for c in self.w]
        self.T = [[T[i + 1][j + 1] / (self.roots[i] * self.roots[j]) for j in range(self.n)] for i in range(self.n)]
        self._greens = {}

    def green(self, k):
        """The matrix G with (G x)(i) = the integral of r_<^k/r_>^(k+1) times a function, whose values times the weights are x."""
        if k not in self._greens:
            A = [[c + (k * (k + 1) / (r * r) if i == j else 0.0) for j, c in enumerate(row)] for i, (row, r) in enumerate(zip(self.T, self.r))]
            right = Matrix([[1.0 if i == j else 0.0 for j in range(self.n)] for i in range(self.n)], fast=True)
            inverse = _solved(A, right)
            scale = [1 / (r * c) for r, c in zip(self.r, self.roots)]
            end = [r ** k / self.far ** (k + 0.5) for r in self.r]
            self._greens[k] = [[(2 * k + 1) * c * a * b + e * f for c, b, f in zip(row, scale, end)] for row, a, e in zip(inverse, scale, end)]
        return self._greens[k]

    def cloud(self, k, a, b):
        """The potential Y^k at the points: of the charge a*b, for its multipole k."""
        x = [p * q for p, q in zip(a, b)]
        return [sum([g * v for g, v in zip(row, x)]) for row in self.green(k)]

    def function(self, c):
        """P(r) between the points, by the polynomial of each piece."""
        points = _lobatto(_ORDER)[0]
        factors = []
        for i, x in enumerate(points):
            w = 1.0
            for j, y in enumerate(points):
                if i != j:
                    w /= x - y
            factors.append(w)
        values = [0.0] + [v / s for v, s in zip(c, self.roots)] + [0.0]
        places = self.places

        def P(r):
            r = float(r)
            if not 0 < r < self.far:
                return 0.0
            k = 0
            while places[k + 1] < r:
                k += 1
            x = (2 * r - places[k] - places[k + 1]) / (places[k + 1] - places[k])
            here, up, down = values[k * _ORDER:(k + 1) * _ORDER + 1], 0.0, 0.0
            for y, w, v in zip(points, factors, here):
                if x == y:
                    return v
                up += w * v / (x - y)
                down += w / (x - y)
            return up / down
        return P


def _solved(A, right):
    return [[float(c) for c in row] for row in solve(Matrix(A, fast=True), right)._as_floats().rows()]


def _dot(x, y):
    return sum([a * b for a, b in zip(x, y)])


# ----- which integrals are in the energy -----

@lru_cache(maxsize=None)
def _three(a, k, b):
    return float(wigner_3j(a, k, b, 0, 0, 0)) ** 2


@lru_cache(maxsize=None)
def _gaunt(k, l, m, p, q):
    """The coefficient c^k(l m, p q) of Condon and Shortley."""
    sign = -1 if m % 2 else 1
    return sign * floats.sqrt((2 * l + 1) * (2 * p + 1)) * float(wigner_3j(l, k, p, 0, 0, 0)) * float(wigner_3j(l, k, p, -m, m - q, q))


def _mean_coefficients(shells):
    """{(a, b, k): (factor of F^k, factor of G^k)} for the mean energy of a configuration, a <= b."""
    out = {}
    for i, (_, l, q) in enumerate(shells):
        out[i, i, 0] = (q * (q - 1) / 2, 0.0)
        for k in range(2, 2 * l + 1, 2):
            out[i, i, k] = (-q * (q - 1) / 2 * (2 * l + 1) / (4 * l + 1) * _three(l, k, l), 0.0)
        for j in range(i + 1, len(shells)):
            _, p, c = shells[j]
            out[i, j, 0] = (q * c, 0.0)
            for k in range(abs(l - p), l + p + 1, 2):
                direct = out.get((i, j, k), (0.0, 0.0))[0]
                out[i, j, k] = (direct, -q * c / 2 * _three(l, k, p))
    return out


def _hund_coefficients(shells):
    """The same for the term with the largest S, and then the largest L. Each open shell fills up with spins up first."""
    out = _mean_coefficients(shells)
    opened = [i for i, (_, l, q) in enumerate(shells) if q < 4 * l + 2]
    places = {}
    for i in opened:
        _, l, q = shells[i]
        ms = list(range(l, -l - 1, -1))
        places[i] = [(m, 1) for m in ms[:min(q, len(ms))]] + [(m, -1) for m in ms[:max(q - len(ms), 0)]]
    for i in opened:
        for j in opened:
            if j < i:
                continue
            l, p = shells[i][1], shells[j][1]
            for k in range(l + p + 1):
                direct = exchange = 0.0
                for x, (m, s) in enumerate(places[i]):
                    for y, (q, t) in enumerate(places[j]):
                        if i == j and y <= x:
                            continue
                        direct += _gaunt(k, l, m, l, m) * _gaunt(k, p, q, p, q)
                        if s == t:
                            exchange -= _gaunt(k, l, m, p, q) ** 2
                value = (direct + exchange, 0.0) if i == j else (direct, exchange)
                if abs(value[0]) + abs(value[1]) > 1e-14:
                    out[i, j, k] = value
                else:
                    out.pop((i, j, k), None)
    return out


class HartreeFock:
    """An atom by the method of Hartree and Fock: each electron moves in the mean field of the nucleus and all others.

    Parameters
    ----------
    atom : Atom, str or int
        The atom or ion: an `Atom`, or what it takes, such as "Ne", "Fe3+" or 10.
    configuration : ElectronConfiguration or str, optional
        Other orbitals than the lowest ones, for an excited atom.
    term : str, optional
        "lowest" for the term by Hund's rules, with the largest S and L, or "mean" for the mean of all terms of the configuration.

    Raises
    ------
    ValueError
        If the configuration is empty, or term isn't known.
    ArithmeticError
        If the orbitals don't settle down, such as for an ion that can't hold all of its electrons.

    See Also
    --------
    Atom : The configurations.
    RadialPotential : One particle in any potential.
    HydrogenAtom : One electron, exactly.

    Notes
    -----
    The best product of orbitals, made antisymmetric, gives about 99% of the energy. What is missing, because the electrons also get out of each other's
    way one by one, is called the correlation energy. Relativity isn't in it either, which matters from about 30 protons on. Everything is in atomic units: lengths
    in Bohr radii and energies in hartrees of 27.2 eV. The energy has about 9 digits. Orbitals are polynomials on pieces of r that get longer.

    Examples
    --------
    >>> helium = HartreeFock("He")
    >>> round(helium.energy, 6)                                         # measured: -2.9037
    -2.86168
    >>> round(helium.orbital_energies["1s"], 6), round(helium.ionization_energy().value, 2)         # measured: 24.59 eV
    (-0.917956, 24.98)
    >>> neon = HartreeFock("Ne")
    >>> round(neon.energy, 5), round(neon.mean_radius("2p"), 4)
    (-128.5471, 0.9653)
    """

    def __init__(self, atom, configuration=None, term="lowest"):
        self.atom = atom if isinstance(atom, Atom) else Atom(atom)
        self.configuration = self.atom.configuration if configuration is None else ElectronConfiguration(configuration)
        if term not in ("lowest", "mean"):
            raise ValueError('term must be "lowest" or "mean"')
        self.term, self._shells = term, [(n, l, q) for (n, l), q in self.configuration._shells.items()]
        if not self._shells:
            raise ValueError("there are no electrons")
        self._factors = (_hund_coefficients if term == "lowest" else _mean_coefficients)(self._shells)
        left = self.atom.number - self.configuration.electrons + 1
        outer = max(n for n, _, _ in self._shells)
        self._grid = _Grid(self.atom.number, 50.0 / max(left, 0.8) * max(1.0, outer * outer / 36))
        self._solve()

    def __repr__(self):
        return f"<{self.atom} with {self.configuration}: {self.energy} hartrees>"

    # ----- finding the orbitals -----

    def _guess(self):
        """Orbitals in a potential where the nucleus looks smaller from farther away."""
        Z, N = self.atom.number, self.configuration.electrons
        size = 0.8853 / Z ** (1 / 3) if N > 1 else 1.0
        V = []
        for r in self._grid.r:
            x = r / size
            inside = 1 / (1 + 0.6 * x + 0.3 * x * x) if x < 1e6 else 0.0
            V.append(-(Z - (N - 1) * (1 - inside)) / r)
        self._P = [None] * len(self._shells)
        for l, members in self._blocks.items():
            H = self._kinetic(l)
            for i, v in enumerate(V):
                H[i][i] += v
            for i, vector in zip(members, self._lowest(H, len(members))):
                self._P[i] = vector

    def _kinetic(self, l):
        return [[c / 2 + (l * (l + 1) / (2 * r * r) if i == j else 0.0) for j, c in enumerate(row)] for i, (row, r) in enumerate(zip(self._grid.T, self._grid.r))]

    def _lowest(self, H, count, old=None):
        """The eigenvectors with the lowest eigenvalues."""
        if old is None:
            values = _float_eigenvalues(H)[:count]
        else:
            values = old
        out = []
        for k, value in enumerate(values):
            A = [list(row) for row in H]
            shift = value + 1e-7 * (1 + abs(value))
            for i in range(len(A)):
                A[i][i] -= shift
            A = Matrix(A, fast=True)
            x = [1.0 / (1 + i % 7) for i in range(len(H))]
            for _ in range(3):
                x = [float(c) for c in solve(A, Vector(x))]
                for y in out:
                    c = _dot(x, y)
                    x = [a - c * b for a, b in zip(x, y)]
                size = floats.sqrt(_dot(x, x))
                x = [c / size for c in x]
            first = next(c for c in x if abs(c) > 1e-6)
            out.append([-c for c in x] if first < 0 else x)
        return out

    def _applied(self):
        """For each shell: the Fock operator times its orbital, and what it says about the energy."""
        grid, P, Z = self._grid, self._P, self.atom.number
        fields = [[-Z / r for r in grid.r] for _ in P]                          # the local part for each shell
        others = [[0.0] * grid.n for _ in P]                                     # the exchange with other shells
        self._exchange = [[] for _ in P]
        for (a, b, k), (direct, exchange) in self._factors.items():
            qa, qb = self._shells[a][2], self._shells[b][2]
            if direct:
                for x, y, q in ((a, b, qa), (b, a, qb)):
                    Y = self._cloud(k, y, y)
                    c = direct / q
                    fields[x] = [u + c * v for u, v in zip(fields[x], Y)]
            if exchange:
                Y = self._cloud(k, a, b)
                for x, y, q in ((a, b, qa), (b, a, qb)):
                    others[x] = [u + exchange / q * v * p for u, v, p in zip(others[x], Y, P[y])]
                    self._exchange[x].append((k, y, exchange / q))
        out, alone = [], []
        for i, (_, l, _) in enumerate(self._shells):
            moved = [_dot(row, P[i]) for row in self._moving[l]]
            out.append([t + v * p + e for t, v, p, e in zip(moved, fields[i], P[i], others[i])])
            alone.append(_dot(P[i], moved) - sum([Z / r * p * p for r, p in zip(grid.r, P[i])]))
        return fields, out, alone

    def _cloud(self, k, a, b):
        key = k, min(a, b), max(a, b)
        if key not in self._clouds:
            self._clouds[key] = self._grid.cloud(k, self._P[a], self._P[b])
        return self._clouds[key]

    def _solve(self):
        grid = self._grid
        self._blocks, self._moving = {}, {}
        for i, (_, l, _) in enumerate(self._shells):
            self._blocks.setdefault(l, []).append(i)
        for l in self._blocks:
            self._moving[l] = self._kinetic(l)
        self._clouds = {}
        self._guess()
        old_energy, last = None, {}
        for step in range(300):
            self._clouds = {}
            fields, applied, alone = self._applied()
            eps = [_dot(p, f) for p, f in zip(self._P, applied)]
            energy = sum(q * (e + a) for (_, _, q), e, a in zip(self._shells, eps, alone)) / 2
            change, new = 0.0, {}
            for l, members in self._blocks.items():
                H, gap = self._effective(l, members, fields, applied, eps)
                change = max(change, gap)
                new[l] = H
            if old_energy is not None and abs(energy - old_energy) < 1e-11 * abs(energy) and change < 1e-8 * max(1.0, abs(energy)):
                break
            mixing = (0.5 if step < 3 or step % 2 else 0.9) if step < 25 else 0.4 if step < 70 else 0.15
            for l, members in self._blocks.items():
                H = new[l]
                if l in last:
                    H = [[mixing * a + (1 - mixing) * b for a, b in zip(x, y)] for x, y in zip(H, last[l])]
                last[l] = H
                for i, vector in zip(members, self._lowest(H, len(members))):
                    self._P[i] = vector
            old_energy = energy
        else:
            raise ArithmeticError("the orbitals don't settle down. Maybe this ion can't hold so many electrons")
        self.steps = step
        self.energy = _rounded(Num(energy), 9)
        self.orbital_energies = {f"{n}{LETTERS[l]}": _rounded(Num(e), 8) for (n, l, _), e in zip(self._shells, eps)}
        self._alone = alone
        if max(eps) > 0:
            raise ArithmeticError("this ion can't hold so many electrons")

    def _effective(self, l, members, fields, applied, eps):
        """One matrix whose lowest eigenvectors are all orbitals with this l, when everything has settled down, and how far it is from that."""
        grid, P = self._grid, self._P
        outer = members[-1]
        F = [list(row) for row in self._moving[l]]
        for i, v in enumerate(fields[outer]):
            F[i][i] += v
        for k, y, c in self._exchange[outer]:
            G, p = grid.green(k), P[y]
            for i, row in enumerate(F):
                s = c * p[i]
                if s:
                    F[i] = [a + s * g * q for a, g, q in zip(row, G[i], p)]
        # Q F Q + Q f p^T + p f^T Q + the block of the orbitals themselves, where Q takes the orbitals away.
        n = grid.n
        FP = [[_dot(row, P[i]) for row in F] for i in members]
        inner = [[_dot(P[j], f) for j in members] for f in FP]
        add = []                                                                # pairs (x, y): x y^T + y x^T
        gap = 0.0
        for a, i in enumerate(members):
            own = applied[i]
            into = [_dot(P[j], own) for j in members]
            rest = own
            for c, j in zip(into, members):
                rest = [u - c * v for u, v in zip(rest, P[j])]
            gap = max(gap, floats.sqrt(_dot(rest, rest)))
            # takes F's own part away, and puts the right one there
            half = [-f for f in FP[a]]
            for b, j in enumerate(members):
                half = [u + inner[a][b] / 2 * v for u, v in zip(half, P[j])]
            half = [u + v for u, v in zip(half, rest)]
            for b, j in enumerate(members):
                if b == a:
                    c = eps[i] / 2
                elif b < a:
                    qa, qb = self._shells[i][2], self._shells[j][2]
                    x, y = into[b], _dot(P[i], applied[j])
                    c = (qa * x - qb * y) / (qa - qb) if qa != qb else (x + y) / 2
                    gap = max(gap, abs(qa * x - qb * y) / max(qa, qb)) if qa != qb else gap
                else:
                    continue
                half = [u + c * v for u, v in zip(half, P[j])]
            add.append((half, P[i]))
        for i in range(n):
            row = F[i]
            for x, y in add:
                a, b = x[i], y[i]
                row = [u + a * q + b * p for u, p, q in zip(row, x, y)]
            F[i] = row
        return F, gap

    # ----- what comes out -----

    def _index(self, shell):
        names = list(self.orbital_energies)
        if shell not in names:
            raise ValueError(f"the shells are {', '.join(names)}")
        return names.index(shell)

    def radial(self, shell):
        """The radial function R(r) of a shell such as "2p", as a function of one number. The integral of ``R^2*r^2`` is 1."""
        P = self._grid.function(self._P[self._index(shell)])

        def R(r):
            r = max(float(r), 1e-9)
            return _rounded(Num(P(r) / r), 9)
        return R

    def density(self, r):
        """How many electrons there are for each unit of volume, at a distance from the nucleus, as a mean over all directions.

        >>> round(HartreeFock("He").density(0), 3)
        3.596
        """
        r = max(float(r), 1e-9)
        total = sum(q * (self._grid.function(p)(r) / r) ** 2 for (_, _, q), p in zip(self._shells, self._P))
        return _rounded(Num(total / (4 * floats.pi)), 8)

    def mean_radius(self, shell, power=1):
        """The mean of r, or of another power of it, for an electron in a shell."""
        p = self._P[self._index(shell)]
        return _rounded(Num(sum([c * c * r ** power for c, r in zip(p, self._grid.r)])), 8)

    def ionization_energy(self, shell=None):
        """The energy to take an electron out of a shell, or the outermost one, by Koopmans' theorem: as if the others stayed as they are."""
        from ..constants import hartree_energy
        energy = max(self.orbital_energies.values()) if shell is None else self.orbital_energies[list(self.orbital_energies)[self._index(shell)]]
        return Quantity(-energy * hartree_energy.value, "J").to("eV")

    def kinetic_energy(self):
        """The mean energy of the motion. By the virial theorem it's minus the whole energy.

        >>> atom = HartreeFock("Be")
        >>> round(atom.kinetic_energy() + atom.energy, 6)
        0
        """
        total = 0.0
        for (_, l, q), p in zip(self._shells, self._P):
            total += q * _dot(p, [_dot(row, p) for row in self._moving[l]])
        return _rounded(Num(total), 8)

    def slater_integral(self, k, a, b, c=None, d=None):
        """Slater's integral R^k(a b, c d) of four shells. With two it is F^k(a, b), the repulsion of two clouds.

        >>> round(HartreeFock("He").slater_integral(0, "1s", "1s"), 6)
        1.025769
        """
        a, b = self._index(a), self._index(b)
        c, d = (a, b) if c is None else (self._index(c), self._index(d))
        cloud = self._grid.cloud(k, self._P[b], self._P[d])
        return _rounded(Num(sum([v * x * y for v, x, y in zip(cloud, self._P[a], self._P[c])])), 8)


def slater_screening(atom, shell=None):
    """How much of the nucleus an electron sees, by Slater's rules from 1930.

    Parameters
    ----------
    atom : Atom, str or int
        The atom or ion.
    shell : str, optional
        Such as "3d". Without it, the outermost one.

    Returns
    -------
    Num
        The effective charge of the nucleus.

    Raises
    ------
    ValueError
        If the atom has no electrons in this shell.

    See Also
    --------
    HartreeFock : The orbitals themselves.

    Notes
    -----
    Each other electron takes away 0.35 if it's in the same group (s and p of one n belong together), 0.30 in the group 1s, and 1 if it's farther in. For an s or p
    electron those with n one lower count 0.85.

    Examples
    --------
    >>> slater_screening("Zn", "4s"), slater_screening("Zn", "3d")
    (4.35, 8.85)
    """
    atom = atom if isinstance(atom, Atom) else Atom(atom)
    shells = atom.configuration._shells
    names = {f"{n}{LETTERS[l]}": (n, l) for n, l in shells}
    if not shells or shell is not None and shell not in names:
        raise ValueError("there are no electrons in this shell")
    n, l = max(shells) if shell is None else names[shell]
    group = (n, max(l, 1))
    total = Num(atom.number)
    for (m, k), count in shells.items():
        other = (m, max(k, 1))
        if other == group:
            total -= (count - (1 if (m, k) == (n, l) else 0)) * Num("0.3" if n == 1 else "0.35")
        elif other < group:
            total -= count * (Num("0.85") if l < 2 and m == n - 1 else Num(1))
    return total
