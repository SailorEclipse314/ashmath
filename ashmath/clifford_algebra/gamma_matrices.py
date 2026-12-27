"""Matrices that multiply like directions: those of Pauli, Dirac, Weyl and Majorana, and for any number of dimensions."""

from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.precision import _whole_number
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.decompositions import kron

__all__ = ["pauli_matrices", "gamma_matrices", "chirality_matrix", "charge_conjugation_matrix", "spinor_kinds"]


def pauli_matrices():
    """The three Pauli matrices.

    Returns
    -------
    list of Matrix
        s_x, s_y and s_z.

    See Also
    --------
    gamma_matrices : The same for other dimensions and for spacetime.
    spin_matrices : For any spin.

    Examples
    --------
    >>> x, y, z = pauli_matrices()
    >>> y
    Matrix([[0, -i],
            [i,  0]])
    >>> x @ y == I*z
    True
    """
    return [Matrix([[0, 1], [1, 0]]), Matrix([[0, -I], [I, 0]]), Matrix([[1, 0], [0, -1]])]


def _hermitian_gammas(n):
    """n matrices that anticommute, with the square 1 (Jordan and Wigner's method). For an odd n the last one is the product of the others."""
    x, y, z = pauli_matrices()
    pairs, out = n // 2, []
    for k in range(pairs):
        for s in (x, y):
            M = Matrix([[1]])
            for part in [z] * k + [s] + [Matrix.identity(2)] * (pairs - k - 1):
                M = kron(M, part)
            out.append(M)
    if n % 2:
        M = Matrix([[1]])
        for _ in range(pairs):
            M = kron(M, z)
        out.append(M)
    return out


def _of_blocks(a, b, c, d):
    return Matrix([list(r) + list(s) for r, s in zip(a.entries, b.entries)] + [list(r) + list(s) for r, s in zip(c.entries, d.entries)])


def _same_matrix(A, B, digits=20):
    """Are they the same, up to rounding errors?"""
    small = Num(10) ** (digits - Num.precision) * max([Num(1)] + [abs(c) for row in B.entries for c in row])
    return all(abs(a - b) <= small for r, s in zip(A.entries, B.entries) for a, b in zip(r, s))


def _square_signs(gammas):
    """The matrices, which must anticommute, and their squares, 1 or -1."""
    gammas = [_matrix_of(g) for g in gammas]
    if not gammas or any(g.shape != gammas[0].shape or g.shape[0] != g.shape[1] for g in gammas):
        raise ValueError("this needs square matrices of the same size")
    one, signs = Matrix.identity(gammas[0].shape[0]), []
    for g in gammas:
        square = g @ g
        sign = 1 if square[0, 0].real > 0 else -1
        if not _same_matrix(square, one * sign):
            raise ValueError("the square of each matrix must be 1 or -1")
        signs.append(sign)
    for i, g in enumerate(gammas):
        for h in gammas[:i]:
            if not _same_matrix(g @ h, h @ g * -1):
                raise ValueError("these matrices don't anticommute")
    return gammas, signs


def _real_basis(gammas):
    """A matrix U such that U^-1 g U is real for all these Jordan-Wigner matrices, or None if there is none. U^H U is a number."""
    size = gammas[0].shape[0]
    one = Matrix.identity(size)
    real = [g for g in gammas if all(c.is_real() for row in g.entries for c in row)]
    imaginary = [g for g in gammas if not any(g is h for h in real)]
    for some in (imaginary, real):                       # v -> C conjugate(v) must commute with all of them, and its square be 1
        C = one
        for g in some:
            C = C @ g
        if C @ Matrix([[c.conjugate() for c in row] for row in C.entries]) != one:
            continue
        if any(C @ Matrix([[c.conjugate() for c in row] for row in g.entries]) != g @ C for g in gammas):
            continue
        columns, done = [], set()
        for i in range(size):                            # C takes each unit vector to a number times another one
            if i in done:
                continue
            j = next(j for j in range(size) if C[j, i])
            c = C[j, i]
            done |= {i, j}
            e, f = [Num(0)] * size, [Num(0)] * size
            if i == j:
                e[i] = Num(1) if c == 1 else I if c == -1 else (1 + c)
                columns.append(e)
            else:
                e[i], e[j] = Num(1), c
                f[i], f[j] = I, -I * c
                columns += [e, f]
        return Matrix(list(zip(*columns)))
    return None


def _turned(gammas, U):
    """U^-1 g U, where the numbers are known to be 0, 1, -1, i or -i."""
    size = (U.H @ U)[0, 0]
    out = []
    for g in gammas:
        M = U.H @ g @ U / size
        out.append(Matrix([[Num(round(c.real), round(c.imag)) for c in row] for row in M.entries]))
    return out


def _from_dirac(basis):
    """The matrix that takes a spinor in the Dirac basis to another one, times the square root of 2."""
    y, one = pauli_matrices()[1], Matrix.identity(2)
    return _of_blocks(one, one * -1, one, one) if basis == "weyl" else _of_blocks(one, y, y, one * -1)


def gamma_matrices(p=1, q=3, basis=None):
    """Matrices that anticommute, with the squares 1 and -1.

    Parameters
    ----------
    p : int, optional
        How many have the square 1.
    q : int, optional
        How many have the square -1. They come after the others.
    basis : {"dirac", "weyl", "majorana", "real"}, optional
        For spacetime, (1, 3) or (3, 1), the first three are the usual ones, and "dirac" is what you get without it. "real" gives real matrices in any dimension
        where there are some of the smallest size.

    Returns
    -------
    list of Matrix
        The p + q matrices, with 2^(n/2) rows for an even n = p + q, and 2^((n - 1)/2) for an odd one. Those with the square 1 are Hermitian, and
        the others i times a Hermitian matrix.

    Raises
    ------
    ValueError
        If there is no such basis.

    See Also
    --------
    CliffordAlgebra : The same without matrices.
    dirac_spinor, slash : What to do with them.
    spinor_kinds : In which dimensions there are real ones.

    Notes
    -----
    For p = 1 and q = 3 these are the gamma matrices with an upper index, g^0, ..., g^3. For p = 3 and q = 1 they are -i times those, with
    time last.

    Examples
    --------
    >>> g = gamma_matrices()
    >>> g[0]
    Matrix([[1, 0,  0,  0],
            [0, 1,  0,  0],
            [0, 0, -1,  0],
            [0, 0,  0, -1]])
    >>> all(g[i] @ g[j] == -g[j] @ g[i] for i in range(4) for j in range(i))
    True

    Ten dimensions, as in string theory, with real numbers:

    >>> g = gamma_matrices(9, 1, basis="real")
    >>> len(g), g[0].shape, all(c.is_real() for M in g for row in M.entries for c in row)
    (10, (32, 32), True)
    """
    p, q = _whole_number(p, "gamma_matrices"), _whole_number(q, "gamma_matrices")
    if p < 0 or q < 0 or not p + q:
        raise ValueError("this needs at least one direction")
    if basis is not None and basis not in ("dirac", "weyl", "majorana", "real"):
        raise ValueError("the basis must be 'dirac', 'weyl', 'majorana' or 'real'")
    if (p, q) in ((1, 3), (3, 1)) and basis != "real":
        zero, one = Matrix.zeros(2), Matrix.identity(2)
        gammas = [_of_blocks(one, zero, zero, one * -1)] + [_of_blocks(zero, s, s * -1, zero) for s in pauli_matrices()]
        if basis in ("weyl", "majorana"):
            gammas = _turned(gammas, _from_dirac(basis).H)
        return gammas if p == 1 else [g * -I for g in gammas[1:] + gammas[:1]]
    if basis not in (None, "real"):
        raise ValueError(f"{basis!r} is a basis for spacetime, (1, 3) or (3, 1)")
    gammas = _hermitian_gammas(p + q)
    gammas = gammas[:p] + [g * I for g in gammas[p:]]
    if basis == "real":
        U = _real_basis(gammas)
        if U is None:
            raise ValueError(f"there are no real matrices of this size for ({p}, {q}): p - q must be 0, 1 or 2 more than a multiple of 8")
        gammas = _turned(gammas, U)
    return gammas


def chirality_matrix(gammas=None):
    """The matrix that tells left from right, like g5.

    Parameters
    ----------
    gammas : list of Matrix, optional
        An even number of gamma matrices. Without it they are those of spacetime.

    Returns
    -------
    Matrix
        Their product, times i if its square would be -1. So its square is 1, and it anticommutes with each of them.

    Raises
    ------
    ValueError
        If there is an odd number of matrices, or they don't anticommute.

    See Also
    --------
    gamma_matrices : The matrices.
    CliffordAlgebra.pseudoscalar : The product without matrices.

    Notes
    -----
    (1 + g5)/2 and (1 - g5)/2 cut a spinor into its right-handed and its left-handed half.

    Examples
    --------
    >>> chirality_matrix(gamma_matrices(1, 3, "weyl"))
    Matrix([[-1,  0, 0, 0],
            [ 0, -1, 0, 0],
            [ 0,  0, 1, 0],
            [ 0,  0, 0, 1]])
    """
    gammas, signs = _square_signs(gamma_matrices() if gammas is None else gammas)
    if len(gammas) % 2:
        raise ValueError("left and right only exist for an even number of dimensions")
    product = gammas[0]
    for g in gammas[1:]:
        product = product @ g
    n = len(gammas)
    square = (-1) ** (n * (n - 1) // 2) * (-1) ** signs.count(-1)
    return product if square == 1 else product * I


def _intertwiner(gammas, targets, signs):
    """A matrix C with C g = t C for each g and its target t, or None."""
    n = gammas[0].shape[0]
    for i in range(n):
        for j in range(n):
            X = Matrix([[int((i, j) == (a, b)) for b in range(n)] for a in range(n)])
            for g, t, s in zip(gammas, targets, signs):      # X -> t X g^-1 undoes itself, and these maps commute
                X = X + t @ X @ g * s
            if any(abs(c) > Num("0.001") for row in X.entries for c in row):
                return X
    return None


def charge_conjugation_matrix(gammas=None, sign=-1):
    """The matrix C with C g C^-1 = -g^T for each gamma matrix g. It turns particles into antiparticles.

    Parameters
    ----------
    gammas : list of Matrix, optional
        The matrices. Without it they are those of spacetime.
    sign : {-1, 1}, optional
        With 1 it is the matrix with C g C^-1 = +g^T.

    Returns
    -------
    Matrix
        A unitary C. C times any number of size 1 does the same.

    Raises
    ------
    ValueError
        If there is no such matrix, which happens in odd dimensions for one of the signs.

    See Also
    --------
    gamma_matrices : The matrices.
    dirac_spinor : Antiparticles.

    Notes
    -----
    If psi is a solution of the Dirac equation for a charge, C^-1 (conjugate(psi) g0)^T is one for the opposite charge.

    Examples
    --------
    >>> g = gamma_matrices()
    >>> C = charge_conjugation_matrix(g)
    >>> all(C @ M == -M.T @ C for M in g), C.T == -C
    (True, True)
    """
    if sign not in (1, -1):
        raise ValueError("the sign must be 1 or -1")
    gammas, signs = _square_signs(gamma_matrices() if gammas is None else gammas)
    C = _intertwiner(gammas, [g.T * sign for g in gammas], signs)
    if C is None:
        raise ValueError(f"no matrix turns these into {'-' if sign < 0 else ''}their transposes")
    size = (C.H @ C).trace().real / C.shape[0]
    C = C / sqrt(size)
    first = next(c for row in C.entries for c in row if abs(c) > Num("0.001"))
    return C * (abs(first) / first)


def spinor_kinds(p, q=0):
    """The kinds of spinors in a space, and how many real numbers each one has.

    Parameters
    ----------
    p, q : int
        The number of directions with the square 1 and -1. Which one is time doesn't matter.

    Returns
    -------
    dict
        {"Dirac": ..., "Weyl": ..., "Majorana": ..., "Majorana-Weyl": ..., "smallest": ...}, where kinds that don't exist are left out. "smallest" is the size of
        the smallest representation of the rotations, over the real numbers.

    See Also
    --------
    gamma_matrices : With basis="real", the matrices for Majorana spinors.
    CliffordAlgebra.describe : The algebra behind it.

    Notes
    -----
    Weyl spinors are left-handed or right-handed, and exist for an even p + q. Majorana spinors are their own antiparticles: they can be
    written with real numbers. That depends only on p - q modulo 8. Majorana spinors that only exist without mass are counted too.

    Examples
    --------
    >>> spinor_kinds(1, 3)
    {'Dirac': 8, 'Weyl': 4, 'Majorana': 4, 'smallest': 4}

    Both at once is only possible in 2, 10, 18, ... dimensions, if one of them is time:

    >>> [n for n in range(2, 20) if "Majorana-Weyl" in spinor_kinds(1, n - 1)]
    [2, 10, 18]
    """
    from .geometric_numbers import _matrix_kind
    p, q = _whole_number(p, "spinor_kinds"), _whole_number(q, "spinor_kinds")
    if p < 0 or q < 0 or not p + q:
        raise ValueError("this needs at least one direction")
    n, kind = p + q, (p - q) % 8
    dirac = 2 * 2 ** (n // 2)
    out = {"Dirac": dirac}
    if n % 2 == 0:
        out["Weyl"] = dirac // 2
    if kind in (0, 1, 2, 6, 7):
        out["Majorana"] = dirac // 2
    if kind == 0:
        out["Majorana-Weyl"] = dirac // 4
    k, letter, _ = _matrix_kind(p, q - 1) if q else _matrix_kind(0, p - 1)
    out["smallest"] = k * {"R": 1, "C": 2, "H": 4}[letter]
    return out
