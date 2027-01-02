"""Chains and gases on a line that Bethe's way solves exactly, also large and endless ones."""

from ..core import float_functions as floats
from ..core.functions import acosh, atan, cosh, pi, sinh
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..stochastic_processes.chances import _count_of, _positive_number

__all__ = ["BetheState", "bethe_spin_ring", "bethe_bose_gas", "hubbard_chain_energy", "hubbard_chain_gap"]


class BetheState:
    """An exact state of many particles on a ring, from Bethe's equations. `bethe_spin_ring` and `bethe_bose_gas` make them.

    See Also
    --------
    bethe_spin_ring, bethe_bose_gas : Make them.

    Examples
    --------
    >>> state = bethe_spin_ring(4)
    >>> state.energy, state.numbers
    (-2, [-0.5, 0.5])
    >>> [round(x, 10) for x in state.roots]
    [-0.2886751346, 0.2886751346]
    """

    def __init__(self, energy, momentum, roots, numbers, what):
        self._energy, self._momentum, self._roots, self._numbers, self._what = energy, momentum, roots, numbers, what

    @property
    def energy(self):
        """The energy, to Num.precision digits at the time when it was made."""
        return self._energy

    @property
    def momentum(self):
        """The momentum of all particles together, in units of hbar."""
        return self._momentum

    @property
    def roots(self):
        """The solutions of Bethe's equations: one rapidity for each spin that is flipped, or one wave number for each particle."""
        return list(self._roots)

    @property
    def numbers(self):
        """The quantum numbers: different whole or half numbers."""
        return list(self._numbers)

    def __repr__(self):
        return f"<BetheState: {self._what}, energy {round(self._energy, 10)}>"


def _solved(A, b):
    """x with A x = b, for a few floats."""
    n = len(b)
    A = [row + [x] for row, x in zip(A, b)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(A[i][k]))
        A[k], A[p] = A[p], A[k]
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            if f:
                A[i][k:] = [x - f * y for x, y in zip(A[i][k:], A[k][k:])]
    for k in range(n - 1, -1, -1):
        b[k] = (A[k][n] - sum(A[k][j] * b[j] for j in range(k + 1, n))) / A[k][k]
    return b


def _roots(rest, slopes, x):
    """The zero of rest, which has one value for each unknown. Floats find it, and then every round adds about 12 digits."""
    for _ in range(200):
        r = rest(x, floats.atan)
        step = _solved(slopes(x), list(r))
        size, old = max(map(abs, r)), x
        for _ in range(40):                                      # shorter steps if the full one is too far
            x = [a - d for a, d in zip(old, step)]
            if max(map(abs, rest(x, floats.atan))) <= size or size < 1e-12:
                break
            step = [d / 2 for d in step]
        if max(abs(d) for d in step) < 1e-13 * (1 + max(map(abs, x))):
            break
    else:
        raise ArithmeticError("Bethe's equations didn't settle")
    A, old, x = slopes(x), Num.precision, [Num(a) for a in x]
    Num.precision = old + 10
    try:
        for _ in range(old):
            r = rest(x, atan)
            top = max(map(abs, r))
            if top:
                step = _solved([list(row) for row in A], [float(a / top) for a in r])
                x = [a - Num(d) * top for a, d in zip(x, step)]
            if top < Num(10) ** (-old - 4):
                break
    finally:
        Num.precision = old
    return x


def _carefully(work):
    old = Num.precision
    Num.precision = old + 10
    try:
        value = work()
    finally:
        Num.precision = old
    return value + 0


def _numbers_for(numbers, count, half):
    """The quantum numbers, by default those of the lowest state."""
    if numbers is None:
        shift = int(half != (count % 2 == 0))                  # on rings with an odd number of spins they can't lie around 0
        return [Num(2 * k - count + 1 + shift) / 2 for k in range(count)]
    numbers = sorted(_real(x, "a quantum number") for x in numbers)
    if len(numbers) != count or any(2 * x != int(2 * x) or (int(2 * x) % 2 != 0) != half for x in numbers) or any(a == b for a, b in zip(numbers, numbers[1:])):
        raise ValueError(f"this needs {count} different {'halves of odd' if half else 'whole'} numbers")
    return numbers


def bethe_spin_ring(sites, flipped=None, coupling=1, numbers=None):
    """A ring of spins 1/2 with the energy coupling*(sum of S_i . S_(i+1)), solved by Bethe (1931).

    Parameters
    ----------
    sites : int
        How many spins, 3 or more.
    flipped : int, optional
        How many point down, from 0 to half of them. By default half of them, which has the lowest energy of all.
    coupling : number, optional
        Above 0 for an antiferromagnet.
    numbers : list, optional
        The quantum numbers of another state. They are different, halves of odd numbers if sites - flipped is even and whole otherwise, and at most (sites - flipped - 1)/2 in size.
        By default those closest to 0, which give the lowest energy for this number of flipped spins. If sites is odd, there are two such states, and you
        get the one with the larger numbers.

    Returns
    -------
    BetheState
        With as many digits as Num.precision, and for hundreds of spins.

    Raises
    ------
    ValueError
        If the numbers don't fit.

    See Also
    --------
    SpinModel.heisenberg : All states of short rings.

    Notes
    -----
    Only the states with real roots are here. Others have bound spins, with complex roots. An endless chain has the energy 1/4 - ln(2) for each spin.

    Examples
    --------
    >>> bethe_spin_ring(6).energy
    -2.8027756377319946465596106337352479731256482869226
    >>> round(bethe_spin_ring(100).energy/100, 8), round(0.25 - ln(2), 8)
    (-0.44322957, -0.44314718)
    """
    N = _count_of(sites, "sites", 3)
    M, J = N // 2 if flipped is None else _count_of(flipped, "flipped"), _real(coupling, "the coupling")
    if 2 * M > N:
        raise ValueError("at most half of the spins can be flipped. The others are the same states upside down")
    numbers = _numbers_for(numbers, M, (N - M) % 2 == 0)
    if any(2 * abs(x) > N - M - 1 for x in numbers):
        raise ValueError(f"the numbers must be from {Num(1 + M - N) / 2} to {Num(N - M - 1) / 2}")
    roots = []
    if M:
        half = [float(x) for x in numbers]

        def rest(x, arctan):
            own, turn = (half, floats.pi) if arctan is floats.atan else (numbers, pi())
            return [N * arctan(2 * a) - turn * k - sum([arctan(a - b) for b in x]) for a, k in zip(x, own)]

        def slopes(x):
            A = [[1 / (1 + (a - b) ** 2) for b in x] for a in x]
            for k, a in enumerate(x):
                A[k][k] += 2 * N / (1 + 4 * a * a) - sum(1 / (1 + (a - b) ** 2) for b in x)
            return A
        roots = _roots(rest, slopes, [floats.tan(floats.pi * k / N) / 2 for k in half])
    energy = _carefully(lambda: J * (Num(N) / 4 - sum(2 / (1 + 4 * x * x) for x in roots)))
    steps = (N * M - int(2 * sum(numbers))) % (2 * N)             # each flipped spin adds pi - 2*atan(2*root)
    return BetheState(energy, steps * pi() / N, [x + 0 for x in roots], numbers, f"{N} spins, {M} flipped")


def bethe_bose_gas(count, length, strength, numbers=None):
    """Bosons on a ring that push each other when they meet, solved by Lieb and Liniger (1963).

    The energy is the sum of k^2 for each boson, in units of hbar^2/(2m), and 2*strength*delta(x_i - x_k) for each pair.

    Parameters
    ----------
    count : int
        How many bosons.
    length : number
        The length of the ring.
    strength : number
        How strongly they push, above 0.
    numbers : list, optional
        The quantum numbers of another state: different, whole if count is odd, and halves of odd numbers otherwise. By default those of the lowest state.

    Returns
    -------
    BetheState
        With as many digits as Num.precision.

    Raises
    ------
    ValueError
        If the numbers don't fit, or the strength isn't above 0.

    See Also
    --------
    BoseHubbardModel : On a lattice.
    QuantumGas : Without forces, at a temperature.

    Notes
    -----
    If they push very strongly, no two are ever at the same place, and the energy becomes that of free fermions (Girardeau, 1960). These equations have exactly one solution for each choice
    of numbers, and that gives all states.

    Examples
    --------
    >>> [round(bethe_bose_gas(3, 1, c).energy, 6) for c in ("0.01", 1, 1000)]
    [0.05995, 5.545118, 78.017849]
    >>> round(8*pi()**2, 6)
    78.956835
    """
    n, L, c = _count_of(count, "count", 1), _positive_number(length, "the length"), _positive_number(strength, "the strength")
    numbers = _numbers_for(numbers, n, n % 2 == 0)
    own, l, s = [float(x) for x in numbers], float(L), float(c)

    def rest(k, arctan):
        few = arctan is floats.atan
        N, turn, R, d = (own, floats.pi, l, s) if few else (numbers, pi(), L, c)
        return [a * R / 2 - turn * m + sum([arctan((a - b) / d) for b in k]) for a, m in zip(k, N)]

    def slopes(k):
        A = [[-s / (s * s + (a - b) ** 2) for b in k] for a in k]
        for i, a in enumerate(k):
            A[i][i] += l / 2 + sum(s / (s * s + (a - b) ** 2) for b in k)
        return A
    # weak forces: the roots are close together, about as the zeros of Hermite's polynomials
    roots = _roots(rest, slopes, [2 * floats.pi * m / (l + 2 * n / s) for m in own])
    return BetheState(_carefully(lambda: sum(k * k for k in roots)), 2 * pi() * sum(numbers) / L, [k + 0 for k in roots], numbers, f"{n} bosons")


def _bessels(x):
    """J_0(x) * J_1(x)."""
    if x < 40:
        from ..quantum_mechanics.grids import bessels
        a, b = bessels(x, 2)
        return a * b
    both = 2 / (floats.pi * x)
    for v in (0, 4):                                           # Hankel's series for large x
        p, q, term = 0.0, 0.0, 1.0
        for k in range(12):
            if k % 2:
                q += term * (-1) ** (k // 2)
            else:
                p += term * (-1) ** (k // 2)
            term *= (v - (2 * k + 1) ** 2) / ((k + 1) * 8 * x)
        turn = x - floats.pi / 4 - (floats.pi / 2 if v else 0)
        both *= p * floats.cos(turn) - q * floats.sin(turn)
    return both


def hubbard_chain_energy(interaction, hopping=1):
    """The lowest energy of an endless Hubbard chain with one electron for each place, by Lieb and Wu (1968).

    Parameters
    ----------
    interaction : number
        U, the energy of two electrons on one place. 0 or more.
    hopping : number, optional
        t, the energy of a hop.

    Returns
    -------
    Num
        The energy for each place: -4*t*(integral of J_0(w)*J_1(w)/(w*(1 + exp(w*U/(2*t)))) over w from 0 on), with 12 digits.

    See Also
    --------
    HubbardModel : Short chains.
    hubbard_chain_gap : What it costs to move an electron.

    Examples
    --------
    >>> hubbard_chain_energy(4), hubbard_chain_energy(0), round(-4/pi(), 11)
    (-0.573729367898, -1.27323954474, -1.27323954474)
    >>> round(HubbardModel(6, 1, 4, up=3, down=3).ground_energy / 6, 9)          # a short ring isn't far from it
    -0.61145103
    """
    from ..phonon_theory.vibrations import _gauss
    U, t = _positive_number(interaction, "the interaction", True), _positive_number(hopping, "the hopping")
    u = float(U / t) / 2
    if u < 1e-3:                                               # the first terms for weak forces, as the integral gets long
        zeta3 = 1.2020569031595942
        e = -4 / floats.pi + u / 2 - 7 * zeta3 / (2 * floats.pi ** 3) * u * u / 2
    else:
        total, a, end = 0.0, 0.0, 36 / u
        while a < end:
            b = min(a + min(2.0, max(0.5, a), 4 / u), end)
            for x, weight in _gauss(16):
                w = (a + b + (b - a) * x) / 2
                total += weight * (b - a) / 2 * _bessels(w) / (w * (1 + floats.exp(w * u)))
            a = b
        e = -4 * total
    return _rounded(Num(e), 12) * t


def hubbard_chain_gap(interaction, hopping=1):
    """What it costs to take an electron from one endless Hubbard chain with one electron for each place and put it into another, by Ovchinnikov (1969).

    Parameters
    ----------
    interaction : number
        U, the energy of two electrons on one place. Above 0.
    hopping : number, optional
        t, the energy of a hop.

    Returns
    -------
    Num
        The gap: 16*t^2/U times the integral of sqrt(y^2 - 1)/sinh(2*pi*t*y/U) over y from 1 on, to Num.precision digits. It's above 0 for each U, so the chain is always an insulator.

    See Also
    --------
    HubbardModel.charge_gap : In short chains.
    hubbard_chain_energy : The energy.

    Examples
    --------
    >>> [round(hubbard_chain_gap(U), 8) for U in (1, 4, 100)]
    [0.00502673, 1.28672702, 96.05544456]
    """
    U, t = _positive_number(interaction, "the interaction"), _positive_number(hopping, "the hopping")
    old = Num.precision
    Num.precision = old + 10
    try:
        # with y = cosh(s) it's smooth and falls very fast, so equal steps are as good as anything
        a = 2 * pi() * t / U
        step = pi() ** 2 / (Num(old + 8) * Num("2.302585"))
        top = acosh(1 + (Num(old + 8) * Num("2.4") + 10) / a)
        total = sum(sinh(s) ** 2 / sinh(a * cosh(s)) for k in range(1, int(top / step) + 2) for s in [k * step])
        value = 16 * t * t / U * step * total
    finally:
        Num.precision = old
    return value + 0
