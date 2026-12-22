# ashmath

Arbitrary-precision math in pure Python, with no dependencies.

    from ashmath import *

    Num("0.1") + Num("0.2")                      # 0.3
    derivative(lambda x: x**2 * sin(x))          # lambda x: x**2*cos(x) + 2*x*sin(x)
    integral(0, pi(), sin)                       # 2
    nsum(lambda n: 1/n**2, 1, inf)               # pi**2/6
    Num.precision = 100                          # work with 100 digits

## Install

From this folder:

    pip install -e .

`-e` means changes you make to the files take effect right away.
Without installing, `import ashmath` works from any script in this folder.

## The C++ core

Installing also builds `ashmath._native`, a C++ core written from scratch in
`cpp/`. So far it holds one piece, `BigInt`: whole numbers of any size, stored
in base 10**19. The rest of ashmath doesn't use it yet.

    from ashmath._native import BigInt

    BigInt(2) ** 200 // 7

On Windows, building needs the free
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
with "Desktop development with C++" ticked. Without a compiler, ashmath still
installs, but as Python only. After changing a file in `cpp/`, run
`pip install -e .` again.

## Folders

| Folder | Contents |
|---|---|
| `core` | Num, elementary functions, formulas, Vector, Matrix, Polynomial |
| `linear_algebra` | rank, spans, eigenvalues, decompositions |
| `calculus` | derivatives, integrals, roots, vector calculus, sums, limits |
| `differential_equations` | ODEs, boundary value problems, PDEs |
| `number_theory` | primes, number theory functions, number sequences |
| `special` | gamma, zeta, Bessel, elliptic and other special functions |

`ashmath_summary.txt` lists every function.

## Adding a function

1. Write it in the file where it belongs.
2. Add its name to `__all__` at the top of that file.
3. Add it to the import and to `__all__` in that folder's `__init__.py`.

For a new file, also add it to the list at the bottom of `ashmath/__init__.py`.

If two files need each other, put one of the imports inside the function
that uses it.

## Tests

    python tests/test_ashmath.py
    python tests/test_bigint.py             # needs the C++ core
