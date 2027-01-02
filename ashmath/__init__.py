"""
ashmath - arbitrary-precision math in pure Python.

Real and complex numbers with any number of digits, linear algebra,
calculus, differential equations, calculus of variations, number theory, special functions,
large numbers, statistics, probability, measurements with uncertainties, data tables, fit reports and design of experiments, curve fitting, integral transforms, tensor calculus, multilinear algebra, exterior calculus,
Euclidean, affine, projective, non-Euclidean and metric geometry, abstract algebra, topology, logic, graph theory, ordinals, surreal numbers, automata, computability, proofs from axioms, guessing theorems, nonclassical logic, type theory, higher-order logic, interactive proofs, a library of formal mathematics, formal verification of systems and programs, measure theory, functional analysis, operator theory, spectral theory,
Banach and C*-algebras, Fourier analysis with wavelets, distribution theory, numerical algebra with sparse matrices, automatic differentiation, fast algorithms such as multigrid and tensor trains, discrete mathematics, asymptotic analysis and perturbation methods, integral equations and Green's functions, matrix groups, Lie theory, Grassmann algebra, Clifford algebras and spinors, representation theory, commutative algebra, optimization theory, dynamical systems, approximation theory, stochastic processes, Itô calculus, Monte Carlo methods, sums of divergent series, integro-differential equations, stochastic, delay and functional differential equations, finite elements and finite volumes, differential-algebraic equations, symplectic geometry, enumerative combinatorics, Clifford theory, high-precision mathematics, quantum mechanics, atomic and molecular physics, spectroscopy, molecular quantum chemistry, chemical physics, nuclear physics, nuclear structure theory, solid-state physics, band theory, phonon theory, condensed matter physics, quantum many-body theory, physics with units, analytical and celestial mechanics, thermodynamics, statistical mechanics, electromagnetism, optics, waves and sound, fluid mechanics, aerodynamics, elasticity, continuum mechanics, plasma physics, magnetohydrodynamics, special and general relativity, plots and simulations in the browser, all cores and graphics cards, the mathematics of splitting up work, and mathematical and physical constants.
Written from scratch on top of Python's built-in int. No outside packages.

    >>> from ashmath import Num, I
    >>> Num(1) / 3
    0.33333333333333333333333333333333333333333333333333
    >>> print(Num("3+4i") * Num("3-4i"))     # imaginary part is zero, so it's hidden
    25
    >>> from ashmath import *
    >>> sqrt(Num(-4))                        # same as Num(-4).sqrt()
    2i
    >>> derivative(lambda x: x**2 * sin(x))
    lambda x: x**2*cos(x) + 2*x*sin(x)
    >>> derivative(lambda x: x**2 * sin(x))(2)   # its value at 2
    1.9726023611141572335938065456439306117450168014894
    >>> partial(lambda x, y: x**2 * y, "x")      # partial derivative
    lambda x, y: 2*x*y
    >>> integral(0, pi(), sin)                   # definite integral
    2
    >>> integral(-inf, inf, lambda x: exp(-x**2))   # to infinity, also I*inf
    1.77245385090552
    >>> antiderivative(lambda x: x * exp(x))     # indefinite integral
    lambda x: exp(x)*(x - 1)
    >>> contour_integral(lambda z: 1/z, circle(0, 1))
    6.28318530717959i
    >>> find_root(lambda x: x**2 - 2, 1)          # where f(x) = 0
    1.4142135623730950488016887242096980785696718753769
    >>> minimize(lambda x: x**2 - 4*x, 1)         # the lowest point
    Extremum(x=2, value=-4)
    >>> find_root(lambda x, y: [x + y - 3, x*y - 2], [0, 5])   # several equations
    Vector(1, 2)
    >>> taylor(sin)                               # Taylor polynomials
    lambda x: x - x**3/6 + x**5/120
    >>> power_series(lambda x: x/sin(x))          # exact, and with no last term
    1 + x**2/6 + 7*x**4/360 + 31*x**6/15120 + 127*x**8/604800 + 73*x**10/3421440 + ...
    >>> a = UnknownFunction("a")                  # a function that isn't chosen yet
    >>> derivative(lambda t: a(t)**2)
    lambda t: 2*a(t)*derivative(a)(t)
    >>> exact_sum(lambda k: k**2)                 # 1 + 4 + 9 + ... + n**2
    lambda n: n*(n + 1)*(2*n + 1)/6
    >>> cross(Vector(1, 2, 3), Vector(4, 5, 6))
    Vector(-3, 6, -3)
    >>> derivative(Vector(cos, sin, lambda t: t))  # vector functions
    lambda t: Vector(-sin(t), cos(t), 1)
    >>> F = VectorField(lambda x, y: -y, lambda x, y: x)
    >>> line_integral(F, Vector(cos, sin), 0, 2*pi())   # work around a circle
    6.28318530717959
    >>> solve_ode(lambda t, y, dy: -y, 0, [1, 0])   # y'' = -y, y(0)=1, y'(0)=0
    <solution of an equation of order 2: y = lambda t: cos(t)>
    >>> solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1), boundary={"all": 0},
    ...           initial=lambda x: sin(pi()*x))          # heat equation
    <solution of the heat equation in t, x, by Fourier series: u = lambda t, x: exp(-pi()**2*t)*sin(pi()*x)>
    >>> asymptotic_series(lambda x: sqrt(x**2 + x), terms=3)     # for large x
    x + 1/2 - 1/(8*x) + O(1/x**2)
    >>> solve_volterra(lambda s, t: t - s, lambda s: s)      # an integral equation
    <solution f(s) = sin(s)>
    >>> solve_dde(lambda t, y, late: -late, 1, 0, 1)(1.5)     # y'(t) = -y(t - 1), which reacts late
    -0.375
    >>> FiniteElements(TriangleMesh.of([(0, 0), (2, 0), (0, 1)]), source=1).solve()(0.5, 0.25) < 0.1     # any shape
    True
    >>> solve_dae(lambda t, x, z, dx, dz: [dx - z, x + z - 1], 0, [0])(1)     # x' = z, where x + z must stay 1
    Vector(0.632120558828558, 0.367879441171442)
    >>> green_function(lambda D: -D**2)                      # a string that is pushed at s
    <Green's function of x and s: x*(1 - s) for x < s, (1 - x)*s for x > s>
    >>> solve_recurrence(lambda a, n: 2*a(n-1) + 1, [0])     # a sequence as a formula
    lambda n: 2**n - 1
    >>> Distribution(abs).derivative(2)                # everything has a derivative
    <distribution of x: 2*delta(x)>
    >>> conjugate_gradient(SparseMatrix.grid_laplacian(3), [1, 0, 1]).x     # large systems step by step
    Vector(1, 1, 1)
    >>> value_and_gradient(lambda x, y: x**2*y + sin(y), 3, 0)      # all slopes at once, also through solvers
    (0, (0, 10))
    >>> Multigrid(SparseMatrix.grid_laplacian(30, 30, fast=True))    # fast algorithms for large problems
    <multigrid with 5 levels: 900, 450, 119, 31, 8 rows>
    >>> y = UnknownFunction("y")                       # calculus of variations
    >>> euler_lagrange(lambda x: derivative(y)(x)**2 + y(x)**2)     # what must be 0
    lambda x: 2*(y(x) - derivative(y, 2)(x))
    >>> eigenvectors(Matrix([[2, 1], [1, 2]]))         # linear algebra
    [(1, 1, [Vector(-1, 1)]), (3, 1, [Vector(1, 1)])]
    >>> SesquilinearForm([[1, 2*I], [-2*I, 1]]).signature()      # with complex numbers
    (1, 1, 0)
    >>> factorint(360), isprime(2**61 - 1), primepi(10**9)   # primes
    ({2: 3, 3: 2, 5: 1}, True, 50847534)
    >>> continued_fraction(tan)                             # continued fractions, partitions
    x/(1 - x**2/(3 - x**2/(5 - x**2/(7 - x**2/(9 + ...)))))
    >>> partitions(6, distinct=True)
    [(6,), (5, 1), (4, 2), (3, 2, 1)]
    >>> gamma(Num("0.5"))                                   # special functions
    1.7724538509055160272981674833411451827975494561224
    >>> hyper([1, 1], [2], Num("0.5"))                    # 2F1 = 2 ln 2
    1.3862943611198906188344642429163531361510002687205
    >>> tetration(3, 3), LargeNumber("3^^^4") < graham_number()   # large numbers
    (7625597484987, True)
    >>> omega + 1 > 1 + omega == omega, Cardinal("aleph_0") < Cardinal("c")       # ordinals and cardinals
    (True, True)
    >>> Surreal("w") - 1 < Surreal("w"), Surreal.between(0, 1/Surreal("w"))         # surreal numbers
    (True, Surreal('1/2*w^(-1)'))
    >>> FiniteAutomaton.divisible_by(3, base=2).regex()      # automata, regular expressions, grammars
    RegularExpression('(0|1(01*0)*1)*')
    >>> busy_beaver(4).run().steps                          # Turing machines and other ways to compute
    107
    >>> convert_notation(graham_number(), "beaf")
    <between {3, 65, 1, 2} and {3, 66, 1, 2}>
    >>> q = q_series()                                    # q-series: this sum is a product
    >>> QProduct(q_sum(lambda n: q**(n**2)/q_pochhammer(q, q, n)))
    1/(q_pochhammer(q, q**5)*q_pochhammer(q**4, q**5))
    >>> golden_ratio()                                     # constants
    1.6180339887498948482045868343656381177203091798058
    >>> electron_mass                                      # physical ones in SI units
    <electron_mass: 9.1093837139e-31 +- 2.8e-40 kg>
    >>> t_test([5, 6, 7, 9], mean=4).p_value               # statistics
    0.048566856559801038684899754819433772876404414901101
    >>> X, Y = RandomVariable.normal(0, 3), RandomVariable.normal(1, 4)      # probability
    >>> probability(X + Y > 6)
    0.1586552539314570514147674543679620775220870332734
    >>> interpolate([0, 1, 2], [1, 3, 7])                 # the curve through points
    x**2 + x + 1
    >>> pade(exp, 2, 2)                                   # Pade approximants
    lambda x: (x**2 + 6*x + 12)/(x**2 - 6*x + 12)
    >>> Measurement("5.00 +- 0.02 V")/Measurement("0.100 +- 0.003 A")      # uncertainties go along
    Measurement('50.0 +- 1.5 V/A')
    >>> Table({"kind": ["a", "b", "a"], "x [m]": [1, 2, 4]}).group("kind").summary(mean=("x", "mean"))      # tables with units, also from files
    kind  mean [m]
    a          2.5
    b            2
    >>> fit_report(1, [1, 2, 3, 4], [2.1, 3.9, 6.2, 7.8], y_errors=0.2)      # how sure is a fit?
    <fit: c0 = 0.15 +- 0.24, c1 = 1.940 +- 0.089>
    >>> laplace_transform(sin, 2)                         # transforms
    0.2
    >>> laplace_transform(sin)                            # and their formulas
    lambda s: 1/(s**2 + 1)
    >>> Interval(1, 2) * Interval(-3, 5)                  # sure to hold the true answer
    Interval('-6', '10')
    >>> proven_roots(lambda x: x**2 - 4, -5, 5)            # all of them, with proof
    ProvenRoots(proven=[Interval('-2'), Interval('2')], possible=[])
    >>> sphere = Metric(lambda theta, phi, r: [r**2, r**2 * sin(theta)**2])   # tensor calculus
    >>> sphere.scalar_curvature()
    lambda theta, phi, r: 2/r**2
    >>> tensor_rank(Tensor([[[0, 1], [1, 0]], [[1, 0], [0, 0]]]))    # multilinear algebra
    3
    >>> potential(DifferentialForm(lambda x, y: [2*x*y, x**2]))      # exterior calculus
    lambda x, y: x**2*y
    >>> galois_group(lambda x: x**4 - 2).describe()       # abstract algebra
    'D4'
    >>> factor(lambda x: x**4 + 1, GF(5))
    (1, [(x**2 + 2, 1), (x**2 + 3, 1)])
    >>> MatrixGroup("SU(2)").average(lambda A: A.trace()**4)     # matrix groups
    2
    >>> V = highest_weight_representation("G2", 1, 0)      # Lie theory
    >>> (V * V).decompose()
    {(2, 0): 1, (0, 1): 1, (1, 0): 1, (0, 0): 1}
    >>> a, b = GrassmannAlgebra("a b").generators()        # numbers that change sign when you swap them
    >>> b*a, (1 + 2*a*b).sqrt()
    (-a*b, 1 + a*b)
    >>> x, y, z = CliffordAlgebra(3, names="x y z").generators()     # vectors with a product that turns things
    >>> (1 - x*y).turn(x + z)
    y + z
    >>> [V.dimension for V in irreducible_representations(symmetric_group(4))]      # matrices of groups
    [1, 1, 2, 3, 3]
    >>> x, y, z = PolynomialRing(QQ, "x", "y", "z").variables        # what a set of equations consists of
    >>> Ideal(x.ring, x*z - y**2, x**3 - y*z).minimal_primes()
    [(x, y), (x**3 - y*z, x**2*y - z**2, y**2 - x*z)]
    >>> linear_program("3*x + 2*y", ["x + y <= 4", "x + 3*y <= 6", "x <= 3"], maximize=True).value       # the most you can get
    11
    >>> DynamicalSystem(lambda x, v: [v, -x - v/2]).fixed_point(1, 1).kind       # what happens in the long run
    'stable spiral'
    >>> best_polynomial(exp, 2)                           # as close as a parabola can be
    <best polynomial of degree 2 on [-1, 1], error 0.0450174>
    >>> MarkovChain([["0.9", "0.1"], ["0.5", "0.5"]], ["sun", "rain"]).stationary()      # what chance does step by step
    {'sun': Fraction(5, 6), 'rain': Fraction(1, 6)}
    >>> ItoProcess.brownian(0, 1).ito(lambda W: W**3)     # Itô calculus: the rule for derivatives, with chance
    <dY = 3*X dt + 3*X**2 dW>
    >>> monte_carlo_integral(lambda x, y, z: exp(-x*y*z), *[(0, 1)]*3, seed=1)        # integrals from random points
    <0.8912123 +- 0.0000063 from 65536 points>
    >>> summability(lambda n: (-1)**n*(n + 1))            # 1 - 2 + 3 - 4 + ...
    <diverges, but has the sum 0.25 by (C, 2), Abel, Euler, Borel>
    >>> solve_ide(lambda t, y, z: 1 - z, 1, 0, 0)         # y' = 1 - z, where z is the integral of y
    <solution y(t) = sin(t)>
    >>> SymplecticManifold.sphere().darboux_coordinates()       # areas on a sphere depend only on the height
    [(lambda theta, phi: phi, lambda theta, phi: cos(theta))]
    >>> CombinatorialClass.recursive(lambda T: CombinatorialClass() * T.multisets()).counts(9)      # trees with a root
    [0, 1, 1, 2, 4, 9, 20, 48, 115]
    >>> CliffordTheory(symmetric_group(4), alternating_group(4)).split(2)       # a character on a normal subgroup
    <<character 2 0 0 2 -1> is 1 times the sum of 2 characters of degree 1>
    >>> identify(nsum(lambda n: 1/n**2, 1, inf))          # a formula from 50 digits
    'pi()**2/6'
    >>> HydrogenAtom().state(1).mean(lambda r: r, 0)          # quantum mechanics: an electron is 1.5 Bohr radii away on average
    1.5
    >>> HubbardModel(2, 1, 4, up=1, down=1).energies()     # electrons that push each other
    [-0.8284271247, 0, 4, 4.828427125]
    >>> DiatomicOrbitals("O2").unpaired                       # atoms, molecules and their spectra: a magnet attracts oxygen
    2
    >>> SimplicialComplex.klein_bottle().homology()       # topology
    [ZZ, ZZ x C2, 0]
    >>> RealSet("[0, 1)", 2).closure()
    RealSet('[0, 1]', '{2}')
    >>> Proposition("p and (p -> q)").entails("q")          # logic
    True
    >>> Graph.petersen().chromatic_number()                # graph theory
    3
    >>> Theory.groups().prove("e", "forall x: inv(x)*(x*x) = x")      # proofs, checked step by step
    <theorem e: ∀x: inv(x)*(x*x) = x>
    >>> solve_conditions("x + y = 7 and x - y > 2 and y > 1", integers="x, y")      # conditions about numbers
    {'x': 5, 'y': 2}
    >>> ModalFormula("[]p -> [][]p").logics()              # what must be, and what is known
    ('K4', 'D4', 'S4', 'GL', 'K45', 'KD45', 'S5')
    >>> Theory.peano().start_proof("z", "forall n: 0 + n = n").do("induction n")     # one step at a time
    <proof of z, 2 goals left>
    1. ⊢ 0 + 0 = 0
    2. n
       h1: 0 + n = n
       ⊢ 0 + s(n) = s(n)
    >>> formal_theorem("infinitely many primes")           # a library of theorems with checked proofs
    <theorem infinitely many primes in numbers: ∀n: ∃p: prime(p) ∧ n < p>
    >>> TypeTheory().check("λn. refl", "(n : Nat) -> 0 + n = n")     # proofs as programs
    True
    >>> HigherOrderLogic().prove("Cantor", "not exists f : i -> i -> o. forall S. exists x. f x = S")      # proofs about sets and functions
    <theorem Cantor: ¬(∃f : i -> i -> o. ∀S : i -> o. ∃x : i. f x = S)>
    >>> Program('''
    ... def total(n):
    ...     requires n >= 0
    ...     ensures 2*result = n*(n + 1)
    ...     s = 0
    ...     for k in range(n + 1):
    ...         s += k
    ...     return s
    ... ''').verify().is_right                             # proofs that a program is right
    True
    >>> lights = TransitionSystem("red", [("red", "green"), ("green", "green"), ("green", "red")], {"red": ["red"]})
    >>> lights.holds("AG EF red"), lights.holds("G F red")                 # it can always get red again, but it doesn't have to
    (True, False)
    >>> cantor_measure()((0, Num(1)/3))                    # measure theory
    0.5
    >>> LebesgueSpace(4, "[0, 16]").norm(lambda x: 1)      # functional analysis
    2
    >>> toeplitz_operator({1: 1, -1: 1}).norm()            # operator theory
    2
    >>> SchrodingerOperator(lambda x: x**2).eigenvalues(3) # spectral theory
    [1, 3, 5]
    >>> CStarAlgebra(Matrix([[0, 1, 0], [0, 0, 0], [0, 0, 5]]))            # C*-algebras
    <C*-algebra M_2(C) + C>
    >>> GeneralizedFunction(cos).fourier_transform()       # Fourier analysis
    <generalized function of w: pi()*delta(w - 1) + pi()*delta(w + 1)>
    >>> Quantity("90 km/h").to("m/s")                      # physics, with units
    Quantity('25 m/s')
    >>> physics_equation("kinetic energy")(K="9 J", m="2 kg")
    Quantity('3 m/s')
    >>> theta = UnknownFunction("theta", "t")              # mechanics, from the energies
    >>> Lagrangian(lambda t, g: derivative(theta)(t)**2/2 + g*cos(theta(t))).accelerations()
    {'theta': lambda t, g: -g*sin(theta(t))}
    >>> f"{Orbit('1 au', around='sun').period.to('day'):.6}"      # orbits, planets, spaceflight
    '365.257 day'
    >>> van_der_waals_gas(a=3, b=1, R=1).critical_point().V     # thermodynamics
    3
    >>> EnergyLevels([0, 1]).formula("energy")             # statistical mechanics
    lambda T: 1/(exp(1/T) + 1)
    >>> PotentialFlow.cylinder(speed=1, radius=1).velocity(0, 1)      # fluids
    Vector(2, 0)
    >>> Stress([[80, 30], [30, 0]], "MPa").max_shear       # elasticity
    Quantity('50 MPa')
    >>> HyperelasticMaterial.neo_hookean("0.4 MPa").pull(2).to("MPa")      # continuum mechanics
    Quantity('1.4 MPa')
    >>> f"{StandardAir('11 km').T:.5}"                     # aerodynamics
    '216.77 K'
    >>> f"{Plasma('1e20 1/m^3', '10 keV').debye_length.to('um'):.4}"       # plasma physics
    '74.34 um'
    >>> f"{MagnetizedFluid(1000, '1 bar', '1 T').alfven_speed:.4}"         # magnetohydrodynamics
    '28.21 m/s'
    >>> kerr_spacetime().is_vacuum()                       # general relativity
    True
    >>> f"{BlackHole('10 Msun').horizon.to('km'):.4}"
    '29.53 km'
    >>> electron_mass*speed_of_light**2 > Quantity("510 keV")              # constants have units
    True
    >>> parallel_map(zeta, [2, 4])           # any function on all cores
    [1.6449340668482264364724151666460251892189499012068, 1.0823232337111381915160036965411679027747509519187]
    >>> amdahl_speedup("0.05", 100) < 17     # what is gained by splitting up work
    True
    >>> FloatArray.spread(0, 1, 11).sum()    # many floats at once, also on a graphics card
    5.5
    >>> Num.precision = 100                  # significant digits, default 50

How it works
    A real number is a pair (m, e) of ints meaning m * 10**e.
    A Num holds two of those pairs: the real part and the imaginary part.

Good to know
    * Results are rounded to Num.precision significant digits, except that
      +, -, * and ** on whole numbers stay exact, as they do for int
      (up to MAX_EXACT digits).
    * Floats are read the way they print, so Num(0.1) is exactly 0.1.
      For more digits than a float holds, pass a string: Num("0.1234...").
"""

# The order matters: each folder may use the ones before it. (Where a file
# needs something from a later one, it imports it inside the function.)
from . import core, number_theory, linear_algebra, calculus, special, ordinal_theory, surreal_numbers, large_numbers, constants, differential_equations, statistics, probability_theory, fitting, transforms, tensors, variations, geometry, abstract_algebra, topology, logic, graph_theory, automata_theory, computability_theory, proof_system, nonclassical_logic, type_theory, higher_order_logic, interactive_proofs, formal_mathematics, formal_verification, measure_theory, functional_analysis, operator_theory, spectral_theory, operator_algebras, fourier_analysis, distribution_theory, numerical_algebra, automatic_differentiation, fast_algorithms, discrete_mathematics, asymptotic_analysis, integral_equations, matrix_groups, lie_theory, grassmann_algebra, clifford_algebra, representation_theory, commutative_algebra, optimization_theory, dynamical_systems, approximation_theory, stochastic_processes, stochastic_calculus, monte_carlo, summability_theory, integro_differential_equations, delay_differential_equations, functional_differential_equations, stochastic_differential_equations, numerical_pdes, differential_algebraic_equations, symplectic_geometry, enumerative_combinatorics, clifford_theory, high_precision, quantum_mechanics, physics, atomic_physics, molecular_physics, spectroscopy, molecular_quantum_chemistry, chemical_physics, nuclear_physics, nuclear_structure, solid_state_physics, band_theory, phonon_theory, condensed_matter, many_body, error_propagation, relativity, plotting, data_tables, scientists_toolbox, simulations, parallel_computing, distributed_mathematics
from .core import *
from .number_theory import *
from .linear_algebra import *
from .calculus import *
from .special import *
from .ordinal_theory import *
from .surreal_numbers import *
from .large_numbers import *
from .constants import *
from .differential_equations import *
from .statistics import *
from .probability_theory import *
from .fitting import *
from .transforms import *
from .tensors import *
from .variations import *
from .geometry import *
from .abstract_algebra import *
from .topology import *
from .logic import *
from .graph_theory import *
from .automata_theory import *
from .computability_theory import *
from .proof_system import *
from .nonclassical_logic import *
from .type_theory import *
from .higher_order_logic import *
from .interactive_proofs import *
from .formal_mathematics import *
from .formal_verification import *
from .measure_theory import *
from .functional_analysis import *
from .operator_theory import *
from .spectral_theory import *
from .operator_algebras import *
from .fourier_analysis import *
from .distribution_theory import *
from .numerical_algebra import *
from .automatic_differentiation import *
from .fast_algorithms import *
from .discrete_mathematics import *
from .asymptotic_analysis import *
from .integral_equations import *
from .matrix_groups import *
from .lie_theory import *
from .grassmann_algebra import *
from .clifford_algebra import *
from .representation_theory import *
from .commutative_algebra import *
from .optimization_theory import *
from .dynamical_systems import *
from .approximation_theory import *
from .stochastic_processes import *
from .stochastic_calculus import *
from .monte_carlo import *
from .summability_theory import *
from .integro_differential_equations import *
from .delay_differential_equations import *
from .functional_differential_equations import *
from .stochastic_differential_equations import *
from .numerical_pdes import *
from .differential_algebraic_equations import *
from .symplectic_geometry import *
from .enumerative_combinatorics import *
from .clifford_theory import *
from .high_precision import *
from .quantum_mechanics import *
from .atomic_physics import *
from .molecular_physics import *
from .spectroscopy import *
from .molecular_quantum_chemistry import *
from .chemical_physics import *
from .nuclear_physics import *
from .nuclear_structure import *
from .solid_state_physics import *
from .band_theory import *
from .phonon_theory import *
from .condensed_matter import *
from .many_body import *
from .physics import *
from .error_propagation import *
from .relativity import *
from .plotting import *
from .data_tables import *
from .scientists_toolbox import *
from .simulations import *
from .parallel_computing import *
from .distributed_mathematics import *
from .knowledge import *
from .conjectures import *

# What use_floats() switches. Inside ashmath, files import each other's functions without this layer.
_switched = parallel_computing.float_mode._layers((core, linear_algebra, calculus, special, constants, differential_equations, statistics, probability_theory, fitting, transforms), globals())

__version__ = "0.1.0"

__all__ = core.__all__ + number_theory.__all__ + linear_algebra.__all__ + calculus.__all__ + special.__all__ + ordinal_theory.__all__ + surreal_numbers.__all__ + large_numbers.__all__ + constants.__all__ + differential_equations.__all__ + statistics.__all__ + probability_theory.__all__ + fitting.__all__ + transforms.__all__ + tensors.__all__ + variations.__all__ + geometry.__all__ + abstract_algebra.__all__ + topology.__all__ + logic.__all__ + graph_theory.__all__ + automata_theory.__all__ + computability_theory.__all__ + proof_system.__all__ + nonclassical_logic.__all__ + type_theory.__all__ + higher_order_logic.__all__ + interactive_proofs.__all__ + formal_mathematics.__all__ + formal_verification.__all__ + measure_theory.__all__ + functional_analysis.__all__ + operator_theory.__all__ + spectral_theory.__all__ + operator_algebras.__all__ + fourier_analysis.__all__ + distribution_theory.__all__ + numerical_algebra.__all__ + automatic_differentiation.__all__ + fast_algorithms.__all__ + discrete_mathematics.__all__ + asymptotic_analysis.__all__ + integral_equations.__all__ + matrix_groups.__all__ + lie_theory.__all__ + grassmann_algebra.__all__ + clifford_algebra.__all__ + representation_theory.__all__ + commutative_algebra.__all__ + optimization_theory.__all__ + dynamical_systems.__all__ + approximation_theory.__all__ + stochastic_processes.__all__ + stochastic_calculus.__all__ + monte_carlo.__all__ + summability_theory.__all__ + integro_differential_equations.__all__ + delay_differential_equations.__all__ + functional_differential_equations.__all__ + stochastic_differential_equations.__all__ + numerical_pdes.__all__ + differential_algebraic_equations.__all__ + symplectic_geometry.__all__ + enumerative_combinatorics.__all__ + clifford_theory.__all__ + high_precision.__all__ + quantum_mechanics.__all__ + physics.__all__ + atomic_physics.__all__ + molecular_physics.__all__ + spectroscopy.__all__ + molecular_quantum_chemistry.__all__ + chemical_physics.__all__ + nuclear_physics.__all__ + nuclear_structure.__all__ + solid_state_physics.__all__ + band_theory.__all__ + phonon_theory.__all__ + condensed_matter.__all__ + many_body.__all__ + error_propagation.__all__ + relativity.__all__ + plotting.__all__ + data_tables.__all__ + scientists_toolbox.__all__ + simulations.__all__ + parallel_computing.__all__ + distributed_mathematics.__all__ + knowledge.__all__ + conjectures.__all__

for _module in (
    core.integers,
    core.state,
    core.arithmetic,
    core.constants,
    core.text,
    core.number,
    core.num,
    core.functions,
    core.interval,
    core.complex_interval,
    core.taylor,
    core.steps,
    core.dual,
    core.expressions,
    core.slopes,
    core.precision,
    core.compiled,
    core.floats,
    core.vector,
    core.matrix,
    core.polynomial,
    number_theory.primes,
    number_theory.arithmetic_functions,
    number_theory.sequences,
    number_theory.combinatorics,
    number_theory.roots_and_fractions,
    number_theory.bases,
    number_theory.partition_theory,
    linear_algebra.row_reduction,
    linear_algebra.subspaces,
    linear_algebra.linear_maps,
    linear_algebra.forms,
    linear_algebra.complex_structures,
    linear_algebra.eigen,
    linear_algebra.orthogonality,
    linear_algebra.decompositions,
    calculus.derivatives,
    calculus.integrals,
    calculus.roots,
    calculus.fractions,
    calculus.waves,
    calculus.antiderivatives,
    calculus.contours,
    calculus.vector_calculus,
    calculus.series,
    calculus.limits,
    calculus.exact_sums,
    calculus.differences,
    calculus.taylor_series,
    calculus.power_series,
    calculus.umbral,
    calculus.fractional,
    calculus.piecewise,
    calculus.function_fractions,
    calculus.optimization,
    calculus.quadrature,
    calculus.proofs,
    calculus.complex_analysis,
    special.gamma_family,
    special.hypergeometric,
    special.bessel,
    special.lambert_agm,
    special.mittag,
    special.zeta_family,
    special.zeta_zeros,
    special.error_functions,
    special.exponential_integrals,
    special.theta_modular,
    special.q_functions,
    special.q_identities,
    special.elliptic,
    special.orthogonal,
    ordinal_theory.ordinals,
    ordinal_theory.cardinals,
    ordinal_theory.hierarchies,
    ordinal_theory.goodstein,
    ordinal_theory.hydras,
    surreal_numbers.surreals,
    large_numbers.large_number,
    large_numbers.functions,
    large_numbers.converting,
    constants.mathematical,
    constants.physical,
    differential_equations.chebyshev,
    differential_equations.ode_engines,
    differential_equations.ode_exact,
    differential_equations.ode,
    differential_equations.fde,
    differential_equations.bvp,
    differential_equations.pde_series,
    differential_equations.pde,
    statistics.descriptive,
    statistics.drawn,
    statistics.distributions,
    statistics.samples,
    statistics.hypothesis,
    statistics.rank_tests,
    statistics.regression,
    fitting.interpolation,
    fitting.curves,
    fitting.pade,
    transforms.half_line,
    transforms.formulas,
    transforms.integral_transforms,
    transforms.fourier_series,
    transforms.fft,
    tensors.polynomials,
    tensors.quotients,
    tensors.tensor,
    tensors.multilinear,
    tensors.ranks,
    tensors.fields,
    tensors.metric,
    tensors.killing,
    variations.euler_lagrange,
    variations.symmetries,
    variations.extremals,
    geometry.curves,
    geometry.surfaces,
    geometry.forms,
    geometry.meshes,
    geometry.spaces,
    geometry.euclidean,
    geometry.conics,
    geometry.affine,
    geometry.projective,
    geometry.geodesics,
    geometry.metric_spaces,
    abstract_algebra.modular,
    abstract_algebra.rings,
    abstract_algebra.polynomial_rings,
    abstract_algebra.factoring,
    abstract_algebra.many_variables,
    abstract_algebra.ideals,
    abstract_algebra.fields,
    abstract_algebra.quadratic,
    abstract_algebra.integer_matrices,
    abstract_algebra.permutations,
    abstract_algebra.groups,
    abstract_algebra.permutation_groups,
    abstract_algebra.named_groups,
    abstract_algebra.presentations,
    abstract_algebra.characters,
    abstract_algebra.galois,
    abstract_algebra.young,
    abstract_algebra.cayley_dickson,
    abstract_algebra.hypercomplex,
    abstract_algebra.number_systems,
    abstract_algebra.quaternion_matrices,
    abstract_algebra.dual_quaternions,
    abstract_algebra.root_systems,
    abstract_algebra.lie_algebras,
    topology.homology,
    topology.fundamental_group,
    topology.complexes,
    topology.finite_spaces,
    topology.real_sets,
    logic.solver,
    logic.propositions,
    logic.sets,
    logic.relations,
    logic.orders,
    logic.first_order,
    logic.structures,
    logic.models,
    logic.dense_orders,
    logic.conditions,
    logic.set_theory,
    graph_theory.networks,
    graph_theory.graphs,
    graph_theory.directed,
    physics.quantities,
    physics.equations,
    physics.lagrangian,
    physics.hamiltonian,
    physics.central_force,
    physics.rigid_body,
    physics.orbits,
    physics.solar_system,
    physics.many_bodies,
    physics.potentials,
    physics.engines,
    physics.energy_levels,
    physics.quantum_gases,
    physics.ising,
    plotting.sliders,
    plotting.drawing,
    plotting.coordinates,
    plotting.axes,
    plotting.layers,
    plotting.levels,
    plotting.flows,
    plotting.complex_plane,
    plotting.statistics,
    plotting.pdes,
    plotting.plot,
):
    for _name, _value in vars(_module).items():
        if not _name.startswith("__"):
            core.state.LIBRARY[_name] = _value
for _name in physics.__all__:             # its files have helpers with ordinary names
    core.state.LIBRARY[_name] = getattr(physics, _name)
for _folder in (probability_theory, automata_theory, computability_theory, proof_system, nonclassical_logic, type_theory, higher_order_logic, interactive_proofs, formal_mathematics, formal_verification, knowledge, conjectures, measure_theory, functional_analysis, operator_theory, spectral_theory, operator_algebras, fourier_analysis, distribution_theory, numerical_algebra, automatic_differentiation, fast_algorithms, discrete_mathematics, asymptotic_analysis, integral_equations, matrix_groups, lie_theory, grassmann_algebra, clifford_algebra, representation_theory, commutative_algebra, optimization_theory, dynamical_systems, approximation_theory, stochastic_processes, stochastic_calculus, monte_carlo, summability_theory, integro_differential_equations, delay_differential_equations, functional_differential_equations, stochastic_differential_equations, numerical_pdes, differential_algebraic_equations, symplectic_geometry, enumerative_combinatorics, clifford_theory, high_precision, quantum_mechanics, atomic_physics, molecular_physics, spectroscopy, molecular_quantum_chemistry, chemical_physics, nuclear_physics, nuclear_structure, solid_state_physics, band_theory, phonon_theory, condensed_matter, many_body):
    for _name in _folder.__all__:
        core.state.LIBRARY[_name] = getattr(_folder, _name)
for _name in relativity.__all__:
    core.state.LIBRARY[_name] = getattr(relativity, _name)
for _name in simulations.__all__:
    core.state.LIBRARY[_name] = getattr(simulations, _name)
for _folder in (error_propagation, data_tables, scientists_toolbox, parallel_computing, distributed_mathematics):
    for _name in _folder.__all__:
        core.state.LIBRARY[_name] = getattr(_folder, _name)
core.state.LIBRARY.update(_switched)
del _folder, _module, _name, _value, _switched
