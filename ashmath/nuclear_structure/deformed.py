"""Orbits in nuclei that are longer or flatter than a ball (Nilsson, 1955)."""

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_quantum_chemistry.integrals import eigen
from ..nuclear_physics.nuclides import Nuclide
from .orbits import half

__all__ = ["NilssonModel", "NilssonOrbit"]

# (kappa, mu) for each shell N (Bengtsson and Ragnarsson, 1985)
_USUAL = {"p": ((0.120, 0), (0.120, 0), (0.105, 0), (0.090, 0.30), (0.065, 0.57), (0.060, 0.65), (0.054, 0.69), (0.054, 0.69), (0.054, 0.69)),
          "n": ((0.120, 0), (0.120, 0), (0.105, 0), (0.090, 0.25), (0.070, 0.39), (0.062, 0.43), (0.062, 0.34), (0.062, 0.26), (0.062, 0.26))}


class NilssonOrbit:
    """One orbit in a deformed nucleus. Two particles fit, that go around in opposite directions.

    Attributes
    ----------
    energy : Num
        In units of hbar*omega, the quantum of the round oscillator.
    name : str
        Such as "5/2+[642]": the part of the spin along the axis, the parity, and [N n_z Lambda], which it has if the nucleus is very long.

    See Also
    --------
    NilssonModel : Where it comes from.

    Examples
    --------
    >>> NilssonModel().levels(0.2, 4)[0]
    NilssonOrbit('1/2+[000]', 1.51)
    """

    def __init__(self, energy, N, n_z, Lambda, omega):
        self.energy, self.N, self.n_z, self.Lambda, self._omega = _rounded(Num(energy), 10), N, n_z, Lambda, omega

    @property
    def omega(self):
        """The part of the spin along the axis."""
        return Num(self._omega) / 2

    @property
    def parity(self):
        """1 or -1."""
        return -1 if self.N % 2 else 1

    @property
    def name(self):
        """Its name, such as "5/2+[642]"."""
        return f"{half(self._omega)}{'+' if self.parity > 0 else '-'}[{self.N}{self.n_z}{self.Lambda}]"

    def __repr__(self):
        return f"NilssonOrbit({self.name!r}, {float(self.energy):.3g})"


class NilssonModel:
    """Protons or neutrons in an oscillator that is stretched along one axis, with forces that depend on the spin.

    Parameters
    ----------
    kind : {"n", "p"}, optional
        Neutrons or protons, for the usual numbers below.
    kappa, mu : number, optional
        How strong the two forces are, the same for all shells. By default they are those of Bengtsson and Ragnarsson (1985), which differ from shell to shell.

    Raises
    ------
    ValueError
        If the kind is another one.

    See Also
    --------
    WoodsSaxonNucleus : Round nuclei, in MeV.
    RotatingNucleus : What deformed nuclei do as a whole.

    Notes
    -----
    The energy is ``hbar*omega*(N + 3/2 - 2/3*epsilon*rho^2*P2 - kappa*(2*l.s + mu*(l^2 - <l^2>)))``, where omega grows a little with the deformation, so that the volume stays
    the same. A nucleus with epsilon = 0.25 is about 30 % longer than wide, and below 0 it's flat. In MeV, hbar*omega is about 41/A^(1/3). Shells with different N don't mix here.

    Examples
    --------
    The last neutron of ytterbium-173, and the last proton of holmium-165:

    >>> NilssonModel("n").last_orbit(103, 0.28).name, NilssonModel("p").last_orbit(67, 0.28).name
    ('5/2-[512]', '7/2-[523]')
    """

    def __init__(self, kind="n", kappa=None, mu=None):
        if kind not in ("n", "p"):
            raise ValueError('the kind must be "n" or "p"')
        self.kind = kind
        self._kappa = None if kappa is None else float(_real(kappa, "kappa"))
        self._mu = None if mu is None else float(_real(mu, "mu"))

    def __repr__(self):
        return f"NilssonModel({self.kind!r})"

    def _strengths(self, N):
        kappa, mu = _USUAL[self.kind][min(N, 8)]
        return kappa if self._kappa is None else self._kappa, mu if self._mu is None else self._mu

    def _block(self, N, omega, e):
        """The energies for one shell and one spin along the axis, the lowest first, without the change of omega."""
        kappa, mu = self._strengths(N)
        states = [(l, (omega - s) // 2, s) for s in (1, -1) for l in range(N % 2, N + 1, 2) if abs(omega - s) // 2 <= l]
        H = [[0.0] * len(states) for _ in states]
        for a, (l, m, s) in enumerate(states):
            H[a][a] = N + 1.5 - kappa * (m * s + mu * (l * (l + 1) - N * (N + 3) / 2))
            for b, (k, q, t) in enumerate(states):
                if (q, t) == (m, s):
                    square = N + 1.5 if k == l else floats.sqrt((N - min(k, l)) * (N + min(k, l) + 3)) if abs(k - l) == 2 else 0.0
                    H[a][b] -= 2 / 3 * e * square * _angular(l, k, m)
                elif k == l and abs(q - m) == 1 and q + t / 2 == m + s / 2:
                    low = min(q, m)
                    H[a][b] -= kappa * floats.sqrt((l - low) * (l + low + 1))
        return eigen(H)[0]

    def levels(self, epsilon, shells=7):
        """All orbits of the shells N = 0 ... `shells`, the lowest first.

        Parameters
        ----------
        epsilon : number
            The deformation. Above 0 the nucleus is long, and below 0 flat.
        shells : int, optional
            The highest N.

        Returns
        -------
        list of NilssonOrbit
            With their names.

        Raises
        ------
        ValueError
            If the deformation isn't between -0.9 and 0.9.

        Examples
        --------
        >>> [orbit.name for orbit in NilssonModel("p").levels(0.3, 3)[:7]]
        ['1/2+[000]', '1/2-[110]', '3/2-[101]', '1/2-[101]', '1/2+[220]', '3/2+[211]', '5/2+[202]']
        """
        e = float(_real(epsilon, "the deformation"))
        if not abs(e) < 0.9:
            raise ValueError("the deformation must be between -0.9 and 0.9")
        scale = ((1 + e / 3) ** 2 * (1 - 2 * e / 3)) ** (-1 / 3)
        out = []
        for N in range(int(shells) + 1):
            for omega in range(1, 2 * N + 2, 2):
                # for each n_z there is one Lambda = Omega - 1/2 or Omega + 1/2 with the right parity. Orbits with the same N and Omega never cross.
                names = []
                for n_z in range(N, -1, -1):
                    for m in ((omega - 1) // 2, (omega + 1) // 2):
                        if m <= N - n_z and (N - n_z - m) % 2 == 0:
                            names.append((n_z, m))
                for E, (n_z, m) in zip(self._block(N, omega, e), names):
                    out.append(NilssonOrbit(scale * E, N, n_z, m, omega))
        return sorted(out, key=lambda o: o.energy)

    def last_orbit(self, count, epsilon):
        """Where the last one of so many protons or neutrons is.

        Close to each other there are often several orbits, and small forces that aren't in here decide which one is filled first.

        >>> NilssonModel("p").last_orbit(63, 0.28).name                         # europium-153
        '5/2+[413]'
        """
        return self.levels(epsilon, 8)[(int(count) + 1) // 2 - 1]

    def spacing(self, nuclide):
        """hbar*omega for a nucleus: 41/A^(1/3) MeV, and a bit more or less if it has more neutrons.

        >>> f"{NilssonModel('n').spacing('U-238'):.3}"
        '7.12 MeV'
        """
        from ..nuclear_physics.units import shown
        x = Nuclide(nuclide)
        part = Num(x.N - x.Z) / (3 * x.A)
        return shown(41 / Num(x.A).root(3) * (1 + part if self.kind == "n" else 1 - part))


def _angular(l, k, m):
    """The mean of the Legendre polynomial P2 between two spherical harmonics, with signs so that it fits to positive radial parts."""
    if l == k:
        return (l * (l + 1) - 3 * m * m) / ((2 * l - 1) * (2 * l + 3))
    if abs(l - k) != 2:
        return 0.0
    l = min(l, k)
    return 1.5 * floats.sqrt(((l + 1) ** 2 - m * m) * ((l + 2) ** 2 - m * m) / ((2 * l + 1) * (2 * l + 5))) / (2 * l + 3)
