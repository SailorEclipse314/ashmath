"""Electron configurations, and the terms and levels that they give."""

import re

from ..core.num import Num
from ..core.fraction import Fraction
from ..stochastic_processes.chances import _count_of

__all__ = ["Atom", "ElectronConfiguration", "TermSymbol", "lande_g"]

_ELEMENTS = """H hydrogen He helium Li lithium Be beryllium B boron C carbon N nitrogen O oxygen F fluorine Ne neon Na sodium Mg magnesium
Al aluminium Si silicon P phosphorus S sulfur Cl chlorine Ar argon K potassium Ca calcium Sc scandium Ti titanium V vanadium Cr chromium
Mn manganese Fe iron Co cobalt Ni nickel Cu copper Zn zinc Ga gallium Ge germanium As arsenic Se selenium Br bromine Kr krypton
Rb rubidium Sr strontium Y yttrium Zr zirconium Nb niobium Mo molybdenum Tc technetium Ru ruthenium Rh rhodium Pd palladium Ag silver
Cd cadmium In indium Sn tin Sb antimony Te tellurium I iodine Xe xenon Cs caesium Ba barium La lanthanum Ce cerium Pr praseodymium
Nd neodymium Pm promethium Sm samarium Eu europium Gd gadolinium Tb terbium Dy dysprosium Ho holmium Er erbium Tm thulium Yb ytterbium
Lu lutetium Hf hafnium Ta tantalum W tungsten Re rhenium Os osmium Ir iridium Pt platinum Au gold Hg mercury Tl thallium Pb lead
Bi bismuth Po polonium At astatine Rn radon Fr francium Ra radium Ac actinium Th thorium Pa protactinium U uranium Np neptunium
Pu plutonium Am americium Cm curium Bk berkelium Cf californium Es einsteinium Fm fermium Md mendelevium No nobelium Lr lawrencium
Rf rutherfordium Db dubnium Sg seaborgium Bh bohrium Hs hassium Mt meitnerium Ds darmstadtium Rg roentgenium Cn copernicium Nh nihonium
Fl flerovium Mc moscovium Lv livermorium Ts tennessine Og oganesson""".split()
SYMBOLS, NAMES = _ELEMENTS[::2], _ELEMENTS[1::2]
LETTERS = "spdfghiklmnoqrtuv"
_ORDER = sorted(((n, l) for n in range(1, 9) for l in range(min(n, 4))), key=lambda s: (sum(s), s[0]))       # Madelung's rule
# Where the lowest state of an atom breaks the rule: the electrons outside of the last noble gas.
_EXCEPTIONS = {"Cr": "3d5 4s1", "Cu": "3d10 4s1", "Nb": "4d4 5s1", "Mo": "4d5 5s1", "Ru": "4d7 5s1", "Rh": "4d8 5s1", "Pd": "4d10",
               "Ag": "4d10 5s1", "La": "5d1 6s2", "Ce": "4f1 5d1 6s2", "Gd": "4f7 5d1 6s2", "Pt": "4f14 5d9 6s1", "Au": "4f14 5d10 6s1",
               "Ac": "6d1 7s2", "Th": "6d2 7s2", "Pa": "5f2 6d1 7s2", "U": "5f3 6d1 7s2", "Np": "5f4 6d1 7s2", "Cm": "5f7 6d1 7s2",
               "Lr": "5f14 7s2 7p1"}
_NOBLE = {"He": 2, "Ne": 10, "Ar": 18, "Kr": 36, "Xe": 54, "Rn": 86}


def _filled(count):
    """{(n, l): electrons} by Madelung's rule."""
    out = {}
    for n, l in _ORDER:
        if not count:
            break
        out[n, l] = min(count, 4 * l + 2)
        count -= out[n, l]
    return out


def _half(x):
    """A whole number for twice a number such as 1, 0.5 or "3/2"."""
    twice = Fraction(str(x)) * 2 if isinstance(x, (str, float)) else Fraction(x) * 2 if isinstance(x, int) else Num(x) * 2
    if twice != int(twice):
        raise ValueError(f"{x} isn't a whole number or half of one")
    return int(twice)


def _shown(twice):
    return str(twice // 2) if twice % 2 == 0 else f"{twice}/2"


def _value(twice):
    return Num(twice) / 2


class TermSymbol:
    """A term or a level of an atom, such as "3P" or "2P3/2": its total spin S, orbital angular momentum L, and maybe J.

    Parameters
    ----------
    symbol : str
        2S + 1, the letter for L (S, P, D, F, G, H, I, K, ...), and J if it's a single level. An "o" at the end, as in "2P3/2o", means odd parity.

    Raises
    ------
    ValueError
        If it can't be read, or S and L don't give this J.

    See Also
    --------
    ElectronConfiguration.terms : All terms of a configuration.
    allowed_transition : Between which levels light goes.

    Examples
    --------
    >>> level = TermSymbol("2P3/2")
    >>> level.S, level.L, level.J, level.degeneracy
    (0.5, 1, 1.5, 4)
    >>> round(level.lande_g(), 12)                               # 4/3, if a spin counts exactly twice
    1.333333333333
    >>> TermSymbol("3P").levels()
    [TermSymbol('3P0'), TermSymbol('3P1'), TermSymbol('3P2')]
    """

    def __init__(self, symbol):
        found = re.fullmatch(r"\s*(\d+)\s*([A-Z])\s*(\d+(?:/2)?)?\s*(o|\*|°)?\s*", str(symbol))
        if not found or found[2] == "J" or found[2].lower() not in LETTERS:
            raise ValueError(f"{symbol!r} isn't a term symbol like 3P or 2P3/2")
        self._set(int(found[1]) - 1, LETTERS.index(found[2].lower()), None if found[3] is None else _half(found[3]), bool(found[4]))

    def _set(self, s, l, j, odd):
        """With twice the spin and twice J."""
        if s < 0 or j is not None and not (abs(2 * l - s) <= j <= 2 * l + s and (j - s) % 2 == 0):
            raise ValueError("there is no such level: J goes from |L - S| to L + S in steps of 1")
        self._s, self._l, self._j, self.odd = s, l, j, odd
        return self

    @classmethod
    def _of(cls, s, l, j=None, odd=False):
        return cls.__new__(cls)._set(s, l, j, odd)

    @property
    def S(self):
        """The total spin."""
        return _value(self._s)

    @property
    def L(self):
        """The total orbital angular momentum."""
        return Num(self._l)

    @property
    def J(self):
        """The total angular momentum, or None for a term with several levels."""
        return None if self._j is None else _value(self._j)

    @property
    def degeneracy(self):
        """How many states it has."""
        return (self._s + 1) * (2 * self._l + 1) if self._j is None else self._j + 1

    def levels(self):
        """Its levels, one for each J."""
        if self._j is not None:
            return [self]
        return [TermSymbol._of(self._s, self._l, j, self.odd) for j in range(abs(2 * self._l - self._s), 2 * self._l + self._s + 1, 2)]

    def lande_g(self, g_spin=2):
        """Lande's factor g: in a weak magnetic field B the states of this level are g*mu_B*B apart."""
        if self._j is None:
            raise ValueError("this needs a level with a J, such as 2P3/2")
        return lande_g(self.J, self.L, self.S, g_spin=g_spin)

    def spin_orbit_energy(self, constant=1):
        """The energy of the level by Lande's rule: constant*(J(J + 1) - L(L + 1) - S(S + 1))/2.

        >>> [level.spin_orbit_energy() for level in TermSymbol("3P").levels()]          # the steps are 1 : 2
        [-2, -1, 1]
        """
        if self._j is None:
            raise ValueError("this needs a level with a J, such as 2P3/2")
        return Num(constant) * (self.J * (self.J + 1) - self.L * (self.L + 1) - self.S * (self.S + 1)) / 2

    def _key(self):
        return self._s, self._l, self._j, self.odd

    def __eq__(self, other):
        return self._key() == other._key() if isinstance(other, TermSymbol) else NotImplemented

    def __hash__(self):
        return hash(self._key())

    def __str__(self):
        letter = LETTERS[self._l].upper() if self._l < len(LETTERS) else f"[{self._l}]"
        return f"{self._s + 1}{letter}{'' if self._j is None else _shown(self._j)}{'o' if self.odd else ''}"

    def __repr__(self):
        return f"TermSymbol({str(self)!r})"


def lande_g(J, L, S, g_orbit=1, g_spin=2):
    """Lande's factor for a total angular momentum J that is made of L and S.

    Parameters
    ----------
    J, L, S : number or str
        The angular momenta: whole numbers or halves.
    g_orbit, g_spin : number, optional
        The factors of the two parts. ``g_spin=-electron_g_factor.value`` is the measured one. For the whole atom with its nucleus, use F, J, I
        for J, L, S, with their own factors.

    Returns
    -------
    Num
        ``g_orbit*(J(J+1) + L(L+1) - S(S+1))/(2J(J+1)) + g_spin*(J(J+1) - L(L+1) + S(S+1))/(2J(J+1))``, or 0 for J = 0.

    Raises
    ------
    ValueError
        If L and S can't give J.

    See Also
    --------
    CoupledLevels : Also for strong fields.

    Examples
    --------
    >>> lande_g("1/2", 0, "1/2"), round(lande_g("1/2", 1, "1/2"), 12)
    (2, 0.666666666667)
    """
    j, l, s = (_half(x) for x in (J, L, S))
    if min(j, l, s) < 0 or not abs(l - s) <= j <= l + s or (l + s - j) % 2:
        raise ValueError("L and S can't give this J")
    if not j:
        return Num(0)
    J, L, S = (_value(x) for x in (j, l, s))
    a, b, c = J * (J + 1), L * (L + 1), S * (S + 1)
    return (Num(g_orbit) * (a + b - c) + Num(g_spin) * (a - b + c)) / (2 * a)


def _shell_terms(l, count):
    """{(2S, L): how often} for some electrons in one shell, by counting the states with each M_L and M_S."""
    if count > 2 * l + 1:
        count = 4 * l + 2 - count
    one = {(0, 0): 1}                                     # {(M_L, electrons): ways} with spins up
    for m in range(-l, l + 1):
        new = dict(one)
        for (total, n), ways in one.items():
            if n < count:
                new[total + m, n + 1] = new.get((total + m, n + 1), 0) + ways
        one = new
    table = {}
    for (a, up), x in one.items():
        for (b, down), y in one.items():
            if up + down == count:
                table[up - down, a + b] = table.get((up - down, a + b), 0) + x * y
    return _terms_of(table)


def _terms_of(table):
    """{(2S, L): how often} from {(2*M_S, M_L): states}."""
    def at(s, l):
        return table.get((s, l), 0)
    out = {}
    for s, l in table:
        if s >= 0 and l >= 0:
            n = at(s, l) - at(s + 2, l) - at(s, l + 1) + at(s + 2, l + 1)
            if n:
                out[s, l] = n
    return out


class ElectronConfiguration:
    """Which orbitals of an atom have how many electrons.

    Parameters
    ----------
    text : str or dict
        Such as "1s2 2s2 2p3" or "[Ar] 3d6 4s2", where [Ar] stands for the electrons of argon. A shell without a number has one electron. Or a
        dict such as ``{"1s": 2}``.

    Raises
    ------
    ValueError
        If it can't be read, or a shell has too many electrons.

    See Also
    --------
    Atom : With the lowest configuration of each element.
    HartreeFock : The energy and the orbitals.

    Notes
    -----
    Electrons in full shells have no angular momentum together. In others L and S can add up in several ways, and each is a term. Hund's rules say
    which one is lowest: the largest S, then the largest L, and then the smallest J, or the largest one if the shell is more than half full.

    Examples
    --------
    >>> carbon = ElectronConfiguration("1s2 2s2 2p2")
    >>> carbon.electrons, carbon.terms()
    (6, {TermSymbol('3P'): 1, TermSymbol('1D'): 1, TermSymbol('1S'): 1})
    >>> carbon.ground_level()
    TermSymbol('3P0')
    >>> ElectronConfiguration("3d2").terms()
    {TermSymbol('3F'): 1, TermSymbol('3P'): 1, TermSymbol('1G'): 1, TermSymbol('1D'): 1, TermSymbol('1S'): 1}
    """

    def __init__(self, text):
        if isinstance(text, ElectronConfiguration):
            self._shells = dict(text._shells)
            return
        shells = {}
        if isinstance(text, dict):
            text = " ".join(f"{shell}^{count}" for shell, count in text.items() if count)
        words = text.replace(".", " ").split()
        for word in words:
            core = re.fullmatch(r"\[(\w+)\]", word)
            if core and core[1] in _NOBLE and not shells:
                shells.update(_filled(_NOBLE[core[1]]))
                continue
            found = re.fullmatch(r"(\d)([a-z])(?:\^?\{?(\d+)\}?)?", word)
            if not found or found[2] not in LETTERS:
                raise ValueError(f"{word!r} isn't a shell like 2p4, or a noble gas like [Ar]")
            n, l, count = int(found[1]), LETTERS.index(found[2]), int(found[3] or 1)
            if l >= n:
                raise ValueError(f"there is no shell {n}{found[2]}")
            shells[n, l] = shells.get((n, l), 0) + count
            if shells[n, l] > 4 * l + 2:
                raise ValueError(f"only {4 * l + 2} electrons fit into {n}{found[2]}")
        self._shells = {s: c for s, c in sorted(shells.items()) if c}

    @classmethod
    def _of(cls, shells):
        made = cls.__new__(cls)
        made._shells = {s: c for s, c in sorted(shells.items()) if c}
        return made

    @property
    def shells(self):
        """The electrons of each shell, such as {"1s": 2, "2s": 1}."""
        return {f"{n}{LETTERS[l]}": c for (n, l), c in self._shells.items()}

    @property
    def electrons(self):
        """How many electrons there are."""
        return sum(self._shells.values())

    @property
    def parity(self):
        """1 if the wave function stays the same when all places are mirrored at the nucleus, and -1 if it changes its sign."""
        return -1 if sum(l * c for (_, l), c in self._shells.items()) % 2 else 1

    def _open(self):
        return [(n, l, c) for (n, l), c in self._shells.items() if c < 4 * l + 2]

    def terms(self):
        """All terms, as {term: how often it comes}, in the order of Hund's rules.

        >>> ElectronConfiguration("2p1 3p1").terms()[TermSymbol("3S")]
        1
        """
        found = {(0, 0): 1}
        for _, l, count in self._open():
            new = {}
            for (s, L), ways in found.items():
                for (t, K), more in _shell_terms(l, count).items():
                    for S in range(abs(s - t), s + t + 1, 2):
                        for M in range(abs(L - K), L + K + 1):
                            new[S, M] = new.get((S, M), 0) + ways * more
            found = new
        return {TermSymbol._of(s, l, None, self.parity < 0): n for (s, l), n in sorted(found.items(), key=lambda t: (-t[0][0], -t[0][1]))}

    def degeneracy(self):
        """How many states it has in all.

        >>> ElectronConfiguration("2p3").degeneracy()
        20
        """
        out = 1
        for (_, l), count in self._shells.items():
            for k in range(count):
                out = out * (4 * l + 2 - k) // (k + 1)
        return out

    def ground_level(self):
        """The lowest level by Hund's rules. For two open shells they are only a good guess."""
        shells = self._open()
        term = next(iter(self.terms()))
        small, large = abs(2 * term._l - term._s), 2 * term._l + term._s
        if len(shells) == 1:
            _, l, count = shells[0]
            return TermSymbol._of(term._s, term._l, small if count <= 2 * l + 1 else large, term.odd)
        l, count = max(((l, c) for _, l, c in shells), default=(0, 0))
        return TermSymbol._of(term._s, term._l, small if count <= 2 * l + 1 else large, term.odd)

    def unpaired(self):
        """How many spins have no partner in the lowest term: twice its S."""
        return next(iter(self.terms()))._s

    def ionized(self, charge=1):
        """Without the outermost electrons, those with the largest n and then the largest l.

        >>> Atom("Fe").configuration.ionized(2)
        ElectronConfiguration('[Ar] 3d6')
        """
        charge, left = _count_of(charge, "the charge"), dict(self._shells)
        if charge > self.electrons:
            raise ValueError("there aren't so many electrons")
        for _ in range(charge):
            outer = max(s for s, c in left.items() if c)
            left[outer] -= 1
        return ElectronConfiguration._of(left)

    def __eq__(self, other):
        return self._shells == other._shells if isinstance(other, ElectronConfiguration) else NotImplemented

    def __hash__(self):
        return hash(tuple(self._shells.items()))

    def __str__(self):
        left, out = dict(self._shells), []
        for name, count in sorted(_NOBLE.items(), key=lambda g: -g[1]):
            core = _filled(count)
            if all(left.get(s) == c for s, c in core.items()) and len(left) > len(core):
                out.append(f"[{name}]")
                for s in core:
                    del left[s]
                break
        return " ".join(out + [f"{n}{LETTERS[l]}{c}" for (n, l), c in left.items()])

    def __repr__(self):
        return f"ElectronConfiguration({str(self)!r})"


class Atom:
    """An atom or an ion, with its electrons in the lowest state.

    Parameters
    ----------
    element : str or int
        The symbol, the English name, or the number of protons. A charge can be in the symbol: "Fe3+", "O2-", "Na+".
    charge : int, optional
        How many electrons are missing. Below 0 there are more than protons.

    Raises
    ------
    ValueError
        If there is no such element.

    See Also
    --------
    HartreeFock : Its energy and orbitals.
    RydbergAtom : The levels of the outermost electron.

    Notes
    -----
    The configurations are the measured ones, which break the usual order for 20 elements, such as chromium. Above 103 protons they
    follow the usual order. An ion loses its outermost electrons, those with the largest n. That is right for nearly all.

    Examples
    --------
    >>> iron = Atom("Fe")
    >>> iron.number, iron.name, iron.configuration
    (26, 'iron', ElectronConfiguration('[Ar] 3d6 4s2'))
    >>> iron.ground_level(), Atom("Fe3+").ground_level()
    (TermSymbol('5D4'), TermSymbol('6S5/2'))
    """

    def __init__(self, element, charge=0):
        if isinstance(element, str):
            found = re.fullmatch(r"([A-Za-z]+)(?:(\d*)([+-]))?", element.strip())
            if found and found[3]:
                charge = int(found[2] or 1) * (1 if found[3] == "+" else -1)
            name = found[1] if found else ""
            if name in SYMBOLS:
                number = SYMBOLS.index(name) + 1
            elif name.lower() in NAMES:
                number = NAMES.index(name.lower()) + 1
            else:
                raise ValueError(f"there is no element {element!r}")
        else:
            number = _count_of(element, "the number of protons", 1)
            if number > len(SYMBOLS):
                raise ValueError(f"only {len(SYMBOLS)} elements are known")
        if isinstance(charge, bool) or not isinstance(charge, int) or charge > number:
            raise ValueError("the charge must be a whole number, not above the number of protons")
        self.number, self.charge = number, charge
        self.symbol, self.name = SYMBOLS[number - 1], NAMES[number - 1]
        self.configuration = self._lowest()

    def _lowest(self):
        if self.charge < 0:
            return ElectronConfiguration._of(_filled(self.number - self.charge))
        if self.symbol in _EXCEPTIONS:
            core = max((count, name) for name, count in _NOBLE.items() if count < self.number)[1]
            neutral = ElectronConfiguration(f"[{core}] {_EXCEPTIONS[self.symbol]}")
        else:
            neutral = ElectronConfiguration._of(_filled(self.number))
        return neutral.ionized(self.charge) if self.charge else neutral

    @property
    def electrons(self):
        """How many electrons it has."""
        return self.number - self.charge

    def ground_level(self):
        """The term symbol of the lowest level. For a few atoms with two open shells it's the one of Hund's rules and not the measured one."""
        known = {"Ce": "1G4o", "Nb": "6D1/2", "Pa": "4K11/2", "U": "5L6o", "Np": "6L11/2", "La": "2D3/2", "Gd": "9D2o", "Cm": "9D2o", "Pt": "3D3"}
        return TermSymbol(known[self.symbol]) if not self.charge and self.symbol in known else self.configuration.ground_level()

    def __str__(self):
        size = abs(self.charge)
        return self.symbol + ("" if not size else ("" if size == 1 else str(size)) + ("+" if self.charge > 0 else "-"))

    def __repr__(self):
        return f"Atom({str(self)!r})"
