"""A tour of ashmath. Run: python examples/demo.py"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ashmath import *

print("1/3           =", Num(1) / 3)
print("0.1 + 0.2     =", Num("0.1") + Num("0.2"))
print("2 ** 200      =", Num(2) ** 200)
print("sqrt(2)       =", Num(2).sqrt())
print("sqrt(-4)      =", Num(-4).sqrt())
print("(3+4i)(1-2i)  =", Num("3+4i") * Num("1-2i"))
print("(3+4i)(3-4i)  =", Num("3+4i") * Num("3-4i"))
print("i * i         =", I * I)
print("e ** (i*pi)   =", (I * Num.pi()).exp())
Num.precision = 100
print("pi, 100 digits =", Num.pi())
Num.precision = 50
f = lambda x: x ** 2 * sin(x)
print("derivative of x**2*sin(x):", derivative(f))
print("  at x = 2:", derivative(f)(2))
print("second derivative of tan:", derivative(tan, 2))
print("integral of sin from 0 to pi:", integral(0, pi(), sin))
print("integral of exp(-x**2) from 0 to 1, 40 digits:",
      integral(0, 1, lambda x: exp(-x ** 2), precision=40))
print("double integral of x*y, 0<x<1, 0<y<x:",
      integral([0, 0], [1, lambda x: x], lambda x, y: x * y, n=2))
g = lambda x, y: x ** 2 * y + sin(x * y)
print("partial of x**2*y + sin(x*y) by x:", partial(g, "x"))
print("mixed partial, by x then y:", partial(g, "x", "y"))
print("contour integral of 1/z around the unit circle:",
      contour_integral(lambda z: 1 / z, circle(0, 1)))
v, w = Vector(1, 2, 3), Vector(4, 5, 6)
print("dot and cross of", v, "and", w, ":", dot(v, w), cross(v, w))
helix = Vector(cos, sin, lambda t: t)
print("velocity of the helix", helix, ":", derivative(helix))
print("its speed:", abs(derivative(helix)))
F = VectorField(lambda x, y: -y, lambda x, y: x)
print("work done by", F, "around the unit circle:",
      line_integral(F, Vector(cos, sin), 0, 2 * pi()))
print("laplacian of 1/r in 3D:",
      laplacian(lambda x, y, z: 1 / sqrt(x ** 2 + y ** 2 + z ** 2)))
print("directional derivative of x**2*y toward (3, 4):",
      directional_derivative(lambda x, y: x ** 2 * y, Vector(3, 4)))
print("solution of y'' = -y, y(0) = 1, y'(0) = 0:", solve_ode(lambda t, y, dy: -y, 0, [1, 0]))
sol = solve_ode(lambda t, y: y ** 2 - t, 0, Num("0.5"))
print("nonlinear y' = y**2 - t, y(0) = 0.5, at t = 1:", sol(1))
bvp = solve_bvp(lambda t, y, dy: -exp(y), 0, 1, left=[0, None], right=[0, None])
print("boundary value problem y'' = -exp(y), y(0) = y(1) = 0, at t = 0.5:", bvp(Num("0.5")))
heat = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1), boundary={"all": 0},
                 initial=lambda x: sin(pi() * x))
print("heat equation:", heat)
M = Matrix([[2, 1], [1, 2]])
print("eigenvalues and eigenvectors of", M, ":", eigenvectors(M))
print("null space of [[1, 2, 3], [2, 4, 6]]:", null_space(Matrix([[1, 2, 3], [2, 4, 6]])))
print("primes up to 50:", sieve(50))
print("factorint(2**64 + 1):", factorint(2 ** 64 + 1), " isprime(2**61 - 1):", isprime(2 ** 61 - 1),
      " primepi(10**9):", primepi(10 ** 9))
print("sigma(12), phi(36), mu(30), p(100):", divisor_sigma(12), totient(36), mobius(30), partition(100))
print("gamma(1/2) =", gamma(Num("0.5")), " Barnes G(1/2) =", barnes_g(Num("0.5")))
print("2F1(1, 1; 2; 1/2) = 2 ln 2:", hyper([1, 1], [2], Num("0.5")))
print("Meijer G for ln(1 + z) at z = 3:", meijerg([[1, 1], []], [[1], [0]], 3))
print("Lambert W(1):", lambertw(1), " agm(1, sqrt(2)):", agm(1, sqrt(2)))
print("Bessel J0(1):", besselj(0, 1))
print("zeta(2):", zeta(2), " Z(10):", siegelz(10))
print("Li2(1/2):", polylog(2, Num("0.5")), " Catalan:", dirichlet_beta(2))
print("eta(1):", dirichlet_eta(1), " L(1, chi mod 3):", dirichlet_l(1, [0, 1, -1]))
print("zeta(2, 1/2):", hurwitz_zeta(2, Num("0.5")), " Phi(1/2, 2, 1):", lerchphi(Num("0.5"), 2, 1))
print("erf(1):", erf(1), " erfc(10):", erfc(10))
print("Ei(1):", ei(1), " li(10**6):", li(10**6))
print("Si(pi):", si(pi()), " Ci(1):", ci(1))
print("Ai(0):", airyai(0), " Bi'(1):", airybi(1, derivative=1))
print("K(1/2):", ellipk(Num("0.5")), " E(1/2):", ellipe(Num("0.5")))
print("sn(1 | 1/2):", ellipfun("sn", 1, Num("0.5")), " theta_3(0, 1/2):", jtheta(3, 0, Num("0.5")))
print("eta(i):", dedekind_eta(I), " j(i):", jinvariant(I), " tau(12):", ramanujan_tau(12))
print("legendre(4):", legendre(4), " hermite(4):", hermite(4), " P_4(1/2):", legendre(4, Num("0.5")))
print("Y_2^1(1, 2):", spherharm(2, 1, 1, 2))
print("Gauss-Hermite, x**4 e**(-x**2):", gauss_quadrature(lambda x: x ** 4, 5, "hermite"))
print("B_10:", bernfrac(10), " E_10:", eulernum(10), " s(5,2):", stirling1(5, 2), " S(5,2):", stirling2(5, 2))
print("gamma_1:", stieltjes(1), " bernpoly(3):", bernpoly(3))
print("sum of 1/n**2:", nsum(lambda n: 1 / n**2, 1, inf), " Wallis product:", nprod(lambda n: 4*n**2 / (4*n**2 - 1), 1, inf))
print("limit of (1 + 1/n)**n:", limit(lambda n: (1 + 1/n)**n, inf))
print("root of cos(x) = x:", find_root(lambda x: cos(x) - x, 1))
print("root of x**3 - x - 1 between 1 and 2:",
      find_root(lambda x: x ** 3 - x - 1, (1, 2)))
sphere = Metric(lambda theta, phi, R: [R**2, R**2 * sin(theta)**2])
print("curvature of a sphere of radius R:", sphere.scalar_curvature())
print(sphere.christoffel())
print("the group of x**4 - 2:", galois_group(lambda x: x**4 - 2).describe())
print("character table of S4:")
print(symmetric_group(4).character_table())
print("x**4 + 1 modulo 5:", factor(lambda x: x**4 + 1, GF(5)))
print("ways to scramble a Rubik's cube:", rubiks_cube_group().order())
print("i*j and j*i:", quaternion(0, 1) * quaternion(0, 0, 1), quaternion(0, 0, 1) * quaternion(0, 1))
print("Dynkin diagram of E8:")
print(RootSystem("E8").dynkin_diagram())
