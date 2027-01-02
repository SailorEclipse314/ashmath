# ashmath

Arbitrary-precision math in pure Python, with no dependencies.

    from ashmath import *

    Num("0.1") + Num("0.2")                      # 0.3
    derivative(lambda x: x**2 * sin(x))          # lambda x: x**2*cos(x) + 2*x*sin(x)
    integral(0, pi(), sin)                       # 2
    integral(-inf, inf, lambda x: exp(-x**2))    # sqrt(pi). I*inf works too
    antiderivative(lambda x: x * exp(x))         # lambda x: exp(x)*(x - 1)
    exact_sum(lambda k: k**2)                    # lambda n: n*(n + 1)*(2*n + 1)/6, for 1 + 4 + 9 + ... + n**2
    difference(lambda x: x**3)                   # lambda x: 3*x**2 + 3*x + 1, which is f(x + 1) - f(x)
    umbral(lambda B: (B + 1)**5 - B**5, bernfrac)    # 0: Bernoulli numbers in place of powers of B
    fractional_derivative(lambda x: x**2, 0.5)       # lambda x: 8*x*sqrt(x)/(3*sqrt(pi())), half a derivative
    solve_fde(lambda t, y: -y, 0.5, 0, 1).formula    # lambda t: mittag_leffler(-sqrt(t), 0.5): D^0.5 y = -y
    power_series(lambda x: x/(exp(x) - 1))       # 1 - x/2 + x**2/12 - ..., exact, and as long as you like
    a = UnknownFunction("a")                     # a function you haven't chosen yet
    derivative(lambda t: a(t)**2)                # lambda t: 2*a(t)*derivative(a)(t)
    euler_lagrange(lambda t: derivative(a)(t)**2 - a(t)**2)     # lambda t: -2*(derivative(a, 2)(t) + a(t))
    noether(lambda t: derivative(a)(t)**2 - a(t)**2, t=1)       # what stays the same: the energy
    extremal(lambda x: sqrt(1 + derivative(a)(x)**2), 0, 1, 0, 2)   # the shortest path from (0, 0) to (1, 2)
    continued_fraction(tan)                      # x/(1 - x**2/(3 - x**2/(5 - ...)))
    pell(61)                                     # (1766319049, 226153980): x**2 - 61*y**2 = 1
    partition(100, distinct=True)                # 444793 ways to write 100 as a sum of different numbers
    q = q_series()                               # q-series, exact and without a last term
    QProduct(q_sum(lambda n: q**(n**2)/q_pochhammer(q, q, n)))   # finds the product that this sum is equal to
    q_binomial(4, 2)                             # q**4 + q**3 + 2*q**2 + q + 1
    find_congruences(partition_series())         # [(5, 4, 5), (7, 5, 7), (11, 6, 11)]: 5 divides p(5n + 4), ...
    t_test(xs, ys).p_value                       # hypothesis tests
    X, Y = RandomVariable.normal(0, 3), RandomVariable.exponential(2)    # random variables to calculate with
    probability(X + Y > 6, given=X > 1)          # 0.29809..., and X.given(X + Y == 1).mean()
    posterior(RandomVariable.uniform(), [1, 1, 0, 1], "coin")            # beta(4, 2): Bayes's theorem
    SesquilinearForm([[1, 2*I], [-2*I, 1]]).signature()                  # (1, 1, 0): complex linear algebra
    curve_fit(lambda x, a, b: a*exp(b*x), xs, ys, [1, 1])    # the best a and b
    laplace_transform(sin)                       # lambda s: 1/(s**2 + 1)
    nsum(lambda n: 1/n**2, 1, inf)               # pi**2/6
    sin(Interval(1, 2))                          # [0.84147..., 1], sure to hold the answer
    proven_roots(lambda x: x**2 - 2, -5, 5)      # both roots, and proof there are no others
    proven_zeros(lambda z: exp(z) - z, circle(0, 10))   # all 4 complex zeros, with proof
    proven_zeros(zeta, ComplexInterval(Interval(0, 1), Interval(1, 30)))   # its first 3 zeros there
    Metric(lambda u, v: [1, sin(u)**2]).scalar_curvature()   # lambda u, v: 2, the curvature of a sphere
    Curve(lambda t, a: [a*cos(t), a*sin(t), t]).torsion()    # lambda t, a: 1/(a**2 + 1)
    hyperbolic_space().distance([0, 1], [0, 2])  # ln(2), and spheres, surfaces, differential forms
    Triangle((0, 0), (4, 0), (0, 3)).incircle()  # Circle((1, 1), 1), and conics, planes, spheres, ...
    HyperbolicPlane().tiling(7, 3)               # affine, projective, non-Euclidean and metric geometry
    symmetric_group(4).character_table()         # groups, their subgroups and representations
    galois_group(lambda x: x**4 - 2)             # D4
    factor(lambda x: x**4 + 1, GF(5))            # (x**2 + 2)*(x**2 + 3), modulo 5
    simple_lie_algebra("G2").killing_form()      # Lie algebras, root systems, octonions, ...
    MatrixGroup("SO(3)").random()                # a random rotation; also SU(n), Sp(n), Lorentz transformations, averages
    highest_weight_representation("G2", 1, 0)    # matrices of representations; branching, products of exponentials
    branching_rule("A4", (0, 1, 0, 0), remove=3) # <A2 x A1 x U(1): (3, 2)[-1] + (3*, 1)[4] + (1, 1)[-6]>
    a, b = GrassmannAlgebra("a b").generators()  # b*a is -a*b: functions, derivatives and integrals of such numbers
    x, y, z = CliffordAlgebra(3).generators()    # x*x is 1 and y*x is -x*y: products of vectors that turn things
    gamma_matrices(9, 1, basis="real")           # ten real 32 x 32 matrices; also spinors in any number of dimensions
    irreducible_representations(symmetric_group(4))[4](g)    # the matrices of representations, exactly
    clebsch_gordan(2, 1, 3, 2, 1, 3)             # 1: adding spins, also Wigner's 3j, 6j, 9j and D
    R.ideal(x*z - y**2, x**3 - y*z).minimal_primes()    # the line and the curve that these equations describe
    linear_program("3*x + 2*y", ["x + y <= 4", "x <= 3", "y >= 0"], maximize=True)    # <best value 11 at x = 3, y = 1>
    DynamicalSystem.van_der_pol().limit_cycle(1, 0)     # <stable limit cycle with period 6.66329>, and chaos, bifurcations
    best_polynomial(sin, 5, 0, pi()/2)           # the polynomial with the smallest error, 0.00000707
    MarkovChain.gamblers_ruin(10).hitting_chances(10)[3]    # 3/10 exactly, and queues, walks, families, hidden Markov models
    ItoProcess.geometric().ito(ln)               # <dY = (mu - sigma**2/2) dt + sigma dW>, and solutions, averages, densities
    monte_carlo_integral(lambda x, y: exp(-x*y), (0, 1), (0, 1), seed=1)    # <0.7966110 +- 0.0000083 from 65536 points>
    summability(lambda n: (-1)**n*(n + 1))       # <diverges, but has the sum 0.25 by (C, 2), Abel, Euler, Borel>
    solve_ide(lambda t, y, z: 1 - z, 1, 0, 0)    # <solution y(t) = sin(t)> of y' = 1 - (integral of y), or numbers
    solve_sde(ItoProcess(lambda t, x: x - x**3, "0.5"), 10, start=0, error="0.001", seed=1)   # a random path with a known error, and jumps, fits to data
    solve_dde(lambda t, y, late: -late, 1, 0, 1)(1.5)   # -0.375, for y'(t) = -y(t - 1)
    DelaySystem(0, {1: -1}).stable_delays()      # up to pi/2: how late a reaction may be before the swings grow
    solve_functional(lambda t, y: -y.integral(t - 1, t), 0, 1)(3)   # an integral over the past, or earlier slopes, or the future
    FiniteElements(TriangleMesh.of([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]), source=1).solve(error=0.01)   # heat, waves, drums of any shape
    ConservationLaw.gas().riemann([1, 0, 1], ["0.125", 0, "0.1"])   # <fan from -1.1832*t to -0.070273*t, contact at 0.92745*t, shock at 1.7522*t>
    solve_dae(lambda t, x, z, dx, dz: [dx - z, x + z - 1], 0, [0])(1)   # x' = z, where x + z must stay 1
    DAE(lambda t, x, y, L, dx, dy, dL, ddx, ddy, ddL: [ddx + L*x, ddy + L*y + 9.81, x**2 + y**2 - 1])   # a pendulum: index 3, 2 free starting values
    SymplecticManifold.sphere().darboux_coordinates()   # phi and cos(theta), and moment maps, reduction, polytopes
    pattern_inventory(dihedral_group(6), ["r", "b"])    # r**6 + r**5*b + 3*r**4*b**2 + ...: bracelets, and trees, paths, tilings
    CliffordTheory(G, N).split(chi)              # how a character of G splits on a normal subgroup N, and the way back up
    identify(nsum(lambda n: 1/n**2, 1, inf))     # 'pi()**2/6': what a number could be, from its digits
    HydrogenAtom().state(1).mean(lambda r: r, 0) # 1.5 Bohr radii: wave functions, spins, scattering, equal particles, sums over paths
    HartreeFock("Ne").energy                      # -128.5471 hartrees: atoms, molecules and their spectra
    TightBinding.material("Si").gap(8)           # <BandGap: 1.1713, indirect>: bands of crystals, their vibrations, semiconductors
    HubbardModel(6, 1, 4, up=3, down=3).ground_energy    # -3.668706179: many particles with forces, magnets, Green's functions
    split_complex(1, 2) * split_complex(3, 4)    # 11 + 10j, and dual, bicomplex or your own hypercomplex numbers
    NumberSystem(max, min, range(4)).describe()  # commutative semiring: your own rules for + and *, and their laws
    Base(3, {"T": -1, "0": 0, "1": 1}).write(5)  # 1TT: any base, with your own digits
    SimplicialComplex.klein_bottle().homology()  # [ZZ, ZZ x C2, 0], and other shapes and surfaces
    FiniteSpace([1, 2], [[], [1], [1, 2]]).is_hausdorff()    # False, and other point-set topology
    RealSet("[0, 1)", "(1, 2]").closure()        # [0, 2]
    Proposition("p and (p -> q)").entails("q")   # True: logic, with truth tables and a SAT solver
    Relation([(1, 2), (2, 3)]).transitive_closure()    # adds (1, 3); also orders and equivalence classes
    Poset.divisors(60).width()                   # 4: partial orders, and p.draw shows their Hasse diagrams
    Graph.petersen().chromatic_number()          # 3: graph theory, with paths, flows, matchings, colors and symmetries
    DirectedGraph([(1, 2, 3), (2, 3, 5)]).distance(1, 3)     # 8: edges can have directions and weights
    Graph([(1, 1), (1, 2), (1, 2)]).euler_path()     # [1, 1, 2, 1]: loops and double edges work too
    omega**veblen(1, 0) == veblen(1, 0)          # True: ordinals, also epsilon_0 and far beyond
    Surreal("w/2 - 1") < Surreal("w")            # True: surreal numbers, with infinite and infinitely small ones
    RegularExpression("(a|b)*abb").automaton().minimal()     # 4 states: automata, regular expressions and grammars
    busy_beaver(4).run().steps                   # 107: Turing machines, lambda calculus and other ways to compute
    ModalFormula("[]p -> [][]p").logics()        # ('K4', 'D4', 'S4', ...): what must be, what is known, and other logics
    IntuitionisticFormula("p and q -> q").proof()    # \p q x. second x: proofs that are programs
    TypeTheory().type("add 1 (add 2 empty)")     # Vector Nat 2: types that can say anything, also what a proof proves
    HigherOrderLogic().prove("Cantor", "not exists f : i -> i -> o. forall S. exists x. f x = S")    # proofs about sets and functions
    ParaconsistentLogic("LP").entails(["p", "not p"], "q")    # False: a contradiction that doesn't prove everything
    Structure(range(5), {"*": lambda a, b: a*b % 5}).holds("forall x: x = 0 or exists y: x*y = 1")    # True
    find_model(["forall x, y: x*y = y*x -> x = y"], 2)    # a structure where axioms hold, or None
    print(zfc_axiom("pairing"))                  # the axioms of set theory, in words and as formulas
    Theory.groups().prove("t", "forall x: inv(x)*(x*x) = x")    # theorems with proofs that are checked, from axioms such as ZFC or your own
    Theory.peano().prove("c", "forall m, n: m + n = n + m")    # ashmath finds the proof, with the inductions that it needs
    Theory.peano().start_proof("z", "forall n: 0 + n = n").do("induction n")    # or prove it yourself, one step at a time, and see what is left
    print(formal_theorem("infinitely many primes"))    # a library of theorems from logic to spaces, each with a proof that is checked
    Theory.integers().prove("gap", "forall x, y: x < y -> 2*x + 1 < 2*y")    # proofs about numbers that can calculate
    decide_arithmetic("forall n: exists k: n = 2*k or n = 2*k + 1")    # True: every statement with + and < has an answer
    print(Program("def f(n):\n    requires n > 0\n    ensures result > n\n    return n + n").verify())    # f is right: for all inputs, also with loops
    TransitionSystem(0, [(0, 1), (1, 0)], {"home": [0]}).holds("G F home")    # True: what always happens in a system with states
    knowledge_graph().needs("spectral theorem")    # everything that ashmath knows, as a graph: search it, and see what depends on what
    conjecture_laws(Theory.groups())             # guesses laws from examples, throws out false ones, and proves the rest
    conjecture_formula([1, 2, 4, 7, 11, 16, 22, 29])    # a(n) = (n**2 + n + 2)/2
    RewriteSystem(Theory.groups()).complete().same("inv(x*y)", "inv(y)*inv(x)")    # True: decides what is equal in all groups
    solve_conditions("x + y = 7 and x - y > 2 and y > 1", integers=True)    # {'x': 5, 'y': 2}, or None if there are none
    p = Plot(); p.function(sin); p.show()        # a plot in your browser, in 2D or 3D, with sliders
    GravitySimulation.solar_system().show()      # a simulation in your browser: planets, wind, water, light, circuits, cloth, cracks
    CustomSimulation(["m*x'' = -k*x"], {"x": "1 m"}, m="2 kg", k=("8 N/m", 0, 20)).show()      # your own equations, with units
    tetration(3, 3)                              # 7625597484987, a tower of three 3s; real numbers work too
    LargeNumber("3^^^4") < graham_number()       # True: numbers too large to write out, compared for sure
    LargeNumber("E100#^#^#100") < LargeNumber("f_{e_0}(6)")    # True: Cascading-E, arrays of any dimension, up to the Veblen function
    convert_notation("E100#100", "beaf")         # about {10, 101.30103, 2}: Hyper-E, BEAF, arrows, fast-growing hierarchy
    parallel_map(lambda n: factorint(2**n - 1), range(1, 120))    # any function on all cores of the processor
    FloatArray.random(10**7).apply(lambda x: exp(-x*x)).mean()    # millions of floats at once; after use_device("gpu"), on a graphics card
    golden_ratio(), feigenbaum_delta()           # 35 mathematical constants, to any number of digits
    electron_mass * speed_of_light**2            # 8.187e-14 kg m^2/s^2: 104 physical constants, with their units
    (electron_mass * speed_of_light**2).to("keV")    # 511 keV; electron_mass.value is the plain number in SI units
    Quantity("90 km/h").to("m/s")                # 25 m/s: numbers with units
    integral(0, Quantity("3 s"), lambda t: Quantity("9.8 m/s^2")*t)    # 44.1 m: derivatives and integrals too
    physics_equation("kinetic energy")(K="9 J", m="2 kg")    # 3 m/s: 1287 equations of physics, solved for any letter
    theta = UnknownFunction("theta", "t")        # Lagrangian and Hamiltonian mechanics, from the energies
    Lagrangian(lambda t, g: derivative(theta)(t)**2/2 + g*cos(theta(t))).accelerations()    # theta'' = -g*sin(theta(t))
    RigidBody([1, 2, 3]).spin([0, 1, 0.001])     # how a tennis racket flips over
    Orbit("6790 km", around="earth").period      # celestial mechanics: orbits, transfers, planets, many bodies
    celestial_body("mars").distance_to("earth", "2026-12-25")    # where the planets are
    ElectromagneticField(E, B).obeys_maxwell()   # Maxwell's equations for your own fields; solve_maxwell solves them
    phase_matching("BBO", "1064 nm")["angle"]    # 22.8 deg: lenses, thin films, laser beams, nonlinear optics, sound
    ideal_gas("1 mol").state(T="300 K", p="1 bar").S      # thermodynamics: any state from two of its values
    EnergyLevels.oscillator("0.2 eV").energy("300 K")     # statistical mechanics, from energy levels
    PotentialFlow.cylinder(1, 1).velocity(0, 1)  # Vector(2, 0): flows around cylinders and wings, boundary layers
    Beam(4, {0: "pin", 4: "pin"}).load("8 kN", at=2).max_moment    # 8 kN m at 2 m: beams, stress, strain, materials
    HyperelasticMaterial.gent("0.4 MPa", 50).pull(3)     # continuum mechanics: large deformations and rubber
    StandardAir("11 km").T                       # 216.77 K: the atmosphere, shock waves, airfoils, wings, flight
    Airfoil.naca("2412").lift_coefficient(4)     # 0.739, from the pressure all around the wing
    Plasma("1e20 1/m^3", "10 keV", "5 T").debye_length   # plasma physics: lengths, waves, drifts, fusion
    TokamakEquilibrium("6.2 m", "2 m", "5.3 T", "15 MA", 1.7, 0.33).safety_factor(0.95)    # magnetohydrodynamics
    FourVector(5, 3, 0, 0).seen_from("0.6 c")    # special relativity: boosts, moving clocks, rockets, collisions
    kerr_spacetime().is_vacuum()                 # True: 24 spacetimes, geodesics and Einstein's field equations
    BlackHole("4.3e6 Msun", spin="0.9").isco().to("au")    # 0.0985 au: black holes, neutron stars, the universe
    cantor_measure().cdf(0.25)                   # 0.333333333333333: measures, Lebesgue's integral, fractals
    LebesgueSpace(3, "[0, 1]").norm(sin)         # functional analysis: L^p, Sobolev, Hardy and other spaces, 110 theorems
    toeplitz_operator({1: 1, -1: 2}).norm()      # 3: shifts, integral and differential operators
    SchrodingerOperator(lambda x: x**4).eigenvalues(1)   # [1.060362090484]: spectral theory
    CuntzAlgebra(2).generators()                 # Banach algebras and C*-algebras
    power_spectrum(data, rate=100).peaks()       # Fourier analysis: the strongest frequencies in data, filters, wavelets
    GeneralizedFunction(cos).fourier_transform() # pi()*delta(w - 1) + pi()*delta(w + 1)
    Distribution(abs).derivative(2)              # 2*delta(x): everything has a derivative, also jumps and spikes
    fundamental_solution(lambda D: D**2 + 1)     # sin(x) for x > 0: a spring that is hit once; also heat, waves, potentials
    value_and_gradient(det, A)                   # a number and how it depends on all inputs, also through find_root, integral, ...
    Multigrid(A).solve(b)                        # large systems in a few steps, and fast multipoles, tensor trains, Toeplitz matrices
    split_graph(A, 8)                            # equations in 8 parts, speedup laws, schedules, simulated clusters
    conjugate_gradient(SparseMatrix.grid_laplacian(50, 50), [1]*2500)    # large systems, step by step
    proven_solve([[3, 1], [1, 7]], [1, 0])       # intervals that are sure to hold the solution
    solve_recurrence(lambda a, n: 2*a(n-1) + 1, [0])    # lambda n: 2**n - 1
    generating_function(fibonacci)               # lambda x: x/(1 - x - x**2)
    asymptotic_series(lambda x: sqrt(x**2 + x))  # x + 1/2 - 1/(8*x) + ...: what functions do for large x, also integrals and sums
    wkb(lambda x: x)                             # small numbers in equations: WKB, boundary layers, slow changes
    solve_volterra(lambda s, t: t - s, lambda s: s)     # f(s) = sin(s): integral equations
    green_function(lambda D: -D**2)              # x*(1 - s) for x < s: a string that is pushed at s; also mirror images
    electron_mass                                # <electron_mass: 9.1093837139e-31 +- 2.8e-40 kg>
    Measurement("1.204 +- 0.003 m")/Measurement("2.202 +- 0.008 s")**2    # 0.2483 +- 0.0019 m/s^2: uncertainties go along, also correlated ones
    read_csv("data.csv").group("metal").summary(mean=("density", "measurement"))    # tables with units: filter, group, join, plot
    print(fit_report(lambda t, N, k: N*exp(-k*t), hours, counts, [1000, 1], y_errors=30))    # a fit with chi-square, correlations and intervals
    factor_effects(factorial_design({"T": (20, 80), "p": (1, 5)}).with_column("y", results), "y")    # which experiments to do, and what they say
    to_latex(derivative(lambda x: sin(x)/x))     # formulas, tables and fits for a paper
    Num.precision = 100                          # work with 100 digits

## Install

From this folder:

    pip install -e .

`-e` means changes you make to the files take effect right away.
Without installing, `import ashmath` works from any script in this folder.

## Documentation

`help(gamma)` shows how to use a function, and the website in `docs/` has a page for every one.
To build it on your computer and then open `docs/_build/html/index.html`:

    pip install -r docs/requirements.txt
    python -m sphinx docs docs/_build/html

Only building the website needs those packages. Its reference pages are written from the docstrings,
so a new function gets its page by itself. The guide is in `docs/guide/`. `python docs/make_pictures.py`
makes the pictures of the gallery again from the code in `docs/gallery.rst`. GitHub builds it for every pull request and publishes it
from main.

## The C++ core

Installing also builds `ashmath._native`, a C++ core written from scratch in
`cpp/`. `Num` uses it for arithmetic and for functions like `exp`, `ln` and `sin`.
`integral`, `nsum`, `nprod`, `find_root`, `minimize`, `maximize` and `solve_ode` also run the function you
give them in C++ (`ashmath/core/compiled.py`). To do that they call it once with
symbols to read its formula. A function with an `if` that depends on its input,
or one that uses special functions, is called as usual instead.
Matrix arithmetic, `det`, `solve`, `inverse`, row reduction, `lu`, `qr`, `polyroots` (and so
`eigenvalues`), `sieve`, `isprime`, `factorint` and `primepi` run in C++ too, on all CPU cores
when the job is large. The inverse of a 100 x 100 matrix with 50 digits takes about 0.05 seconds,
and the eigenvalues of a 50 x 50 one about half a second.
So do the slowest parts of the special functions: gamma, hypergeometric series,
zeta and the continued fractions for incomplete gamma and beta. The zeros of
zeta (`find_zeta_zeros`, `gram_point`, `siegelz_rs`, `theta_prime` and
`Riemann_von_Mangoldt`) are worked out in C++ too: `find_zeta_zeros(10**5)`
lists all 138,069 zeros below 100,000 in under a second, and
`Riemann_von_Mangoldt(10**10, exact=True)` counts the 32,130,158,315 zeros
below 10<sup>10</sup> by Turing's method in a fraction of a second.
The exact algebra that simplifies the formulas of `Metric` and `TensorField` is in C++ as well,
and so are the slow parts of abstract algebra: factoring polynomials modulo a prime,
Groebner bases, finding all subgroups, and groups given by relations.
Everything else is Python code built on `Num`.

Nothing in ashmath uses Python's `math`, `cmath`, `random` or `fractions`, or the functions of C's `<cmath>`. What works with ordinary
floats, such as plots and simulations, has functions of its own for them (`cpp/float_math.hpp`, and `ashmath/core/float_functions.py` in Python).

The proofs about complex functions are only in C++ and need the core:
`proven_zeros`, `proven_poles`, `count_zeros`, `count_poles`, `proven_residue`,
`proven_taylor`, `proven_laurent` and `proven_contour_integral`. So are special
functions such as gamma and zeta in any proof or with an `Interval`. These raise
a `RuntimeError` without it, and so does `Plot`.

For large matrices where 15 digits are enough, `Matrix(rows, fast=True)` uses
ordinary floats, which is far faster. `help(Matrix)` says how it works.

`ashmath/core/number.py` has the same things in Python. It's used when the
C++ core isn't built, and gives the same answers, only slower. To see which one
you have:

    from ashmath.core.number import Number
    print(Number)     # ashmath._native.Number is the C++ one

`ashmath/core/interval.py` does the same for `Interval`. (`ComplexInterval` is only in
Python, built on `Interval`.)

If you change one version, change the other too. The tests that need the C++
core (below) check that they agree.

On Windows, building needs the free
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
with "Desktop development with C++" ticked. Without a compiler, ashmath still
installs, but as Python only. After changing a file in `cpp/`, run
`pip install -e .` again.

## Several cores and graphics cards

The C++ core uses all cores by itself. For your own functions there are `parallel_map` and `parallel_sum`, which
work with all digits. A function that isn't a formula runs in other Python processes, also a lambda, and also on
Windows without `if __name__ == "__main__"`.

    parallel_map(f, range(10000))                # like map, but on all cores
    parallel_sum(lambda k: sin(k)/k, 1, 10**6)
    use_cores(2)                                 # leave the others for something else

If 16 digits are enough, `use_floats()` makes the functions give ordinary floats, which is much faster: `sin` and `exp` about 40 times, `gamma` and `erf`
more than 100 times, `find_root` about 90 times, and `integral` of smooth functions 10 to 30 times.

    use_floats()                                 # from here on, or: with use_floats():
    sin(2), integral(0, 1, lambda x: exp(-x*x))  # floats
    use_floats(False)                            # Nums with all digits again

With 15 digits, a graphics card can help. It is used through OpenCL, which comes with the usual drivers, so nothing
has to be installed.

    compute_devices()                            # what there is
    use_device("gpu")                            # single=True is faster on many cards, but has only 7 digits
    t = FloatArray.spread(0, 1, 10**7)
    t.apply(lambda t: exp(-t*t)).sum()/10**7
    Matrix(rows, fast=True) @ Matrix(rows, fast=True)

## Plots

    p = Plot(title="Two dimensions")
    p.heatmap(lambda x, y: sin(x)*cos(y))        # colors for the values, also of data
    p.implicit(lambda x, y: x**2 + y**2, 9)      # x**2 + y**2 = 9
    p.contours(lambda x, y: x*y, levels=[-4, 0, 4])
    p.function(primepi, color="red")             # jumps, with dots for the values there
    p.function(piecewise((lambda x: x**2, (None, 0)), (sin, (0, None))))
    p.show()

    p = Plot(dimensions=3)
    a = p.slider("a", 1, low=0, high=3)
    p.function(lambda x, y: sin(a*x)*cos(y), colors="plasma")
    p.parametric(lambda t: [cos(t), sin(t), t/5], t=(-10, 10), color="red", width=4)
    p.show()

This opens a page in your browser. Drag to turn a 3D plot (hold Shift to move it) or to
move a 2D one, and scroll to zoom. The page has the sliders, the settings, buttons to go
back to the first view or to the origin, undo, and a box for Python code. The label at the
mouse shows the values there, and with `p.settings(click_points=True)` a click leaves them there as a point. Play moves a
slider at the speed you choose, and then it goes back, starts again, stops or keeps growing (`speed=2, end="grow"`).
`p.input_box("a", 1)` is a box to type a number in. "Copy changes as code" gives the Python for what you
changed there. The program goes on when you close the page.

The page saves pictures (PNG, SVG), videos (GIF, WebM), and the plot itself, and so can you:

    p.key_points(sin, lambda x: x/3)             # roots, turning points and crossings, proven
    p.on("click", lambda x, y: p.points([x], [y]))              # run your own code in the page
    p.save("waves.html")                         # one file that works without Python
    p.save("waves.py")                           # and p = Plot.open("waves.py") gets it back

Points can be dragged, and what uses them follows. There are tangents, Taylor polynomials, Riemann sums
and inequalities:

    p = Plot(x_ticks="pi")                       # multiples of pi along the x axis
    p.function(sin)
    A = p.point("A", 1, on=sin)                  # drag it along the curve
    p.tangent(sin, A)
    p.taylor(sin, A, degree=5)
    p.region(lambda x, y: (y > x) & (x**2 + y**2 <= 9))
    p.show()

`p.draw` draws lines, circles, triangles, conics, planes and spheres, and the objects of affine, projective,
hyperbolic, spherical and metric geometry. It also draws graphs, Hasse diagrams, machines with states, and Kripke models. Give it a function of points and sliders for shapes that follow them:

    p = Plot()
    p.point("A", (0, 0)), p.point("B", (4, 0)), p.point("C", (1, 3))
    p.draw(lambda A, B, C: Triangle(A, B, C))
    p.draw(lambda A, B, C: Triangle(A, B, C).circumcircle())
    p.show()

    p = Plot()
    p.draw(HyperbolicPlane().tiling(7, 3))       # heptagons, three at each corner
    p.show()

A Turing machine can run in a plot, or show its tape after each step:

    busy_beaver(4).animate().show()              # press Play. The page can save it as a GIF
    busy_beaver(5).animate(full=True).show()     # with the whole tape, and it goes on for as long as it plays
    p = Plot()
    p.tape(busy_beaver(5), steps=50_000_000)     # all 47176870 steps until it halts. Zoom in on any of them
    p.show()

Differential equations are solved while you watch, so a slider changes the solution at once:

    p = Plot(dimensions=3)                       # the Lorenz attractor
    s, r, b = p.slider("s", 10, 0, 30), p.slider("r", 28, 0, 60), p.slider("b", Num(8)/3, 0, 6)
    p.trajectory(lambda x, y, z: [s*(y - x), x*(r - z) - y, x*y - b*z], (1, 1, 1))
    p.show()

`p.solution` shows a solution against t, `p.field` draws a vector field and `p.slopes` a slope
field. Double-click in a 2D field to start a solution there. `p.flow` fills the plot with lines
along a field, `p.resting_points` finds where a system stands still and whether that is stable,
`p.section` cuts through an attractor, and `p.bifurcation` shows the way into chaos. `q = p.beside()` is
a second plot in the same window, with the same sliders.

Fractals: the Mandelbrot set, its Julia sets and the Burning Ship. Drag c over the first plot, and the
Julia set beside it follows:

    p = Plot()
    m = p.mandelbrot()                           # colors, coloring, power, max_steps and more
    c = p.point("c", (-0.8, 0.156))
    m.orbit(c)                                   # where z goes for this c
    q = p.beside()
    q.julia(c)
    p.show()

Scroll into either one, down to views of about 1e-290. Past the 16 digits of ordinary floats, it takes more digits by itself.
`p.newton(lambda z: z**3 - 1)` shows which root Newton's method finds from each place, and `p.fractal` takes a
formula of your own:

    p = Plot()
    p.fractal(lambda z, c: conjugate(z)**2 + c)
    p.show()

`p.copies` draws a shape that is made of smaller copies of itself, here the Sierpinski triangle:

    p = Plot()
    p.copies([lambda x, y: [x/2, y/2], lambda x, y: [x/2 + 1/2, y/2], lambda x, y: [x/2 + 1/4, y/2 + 1/2]])
    p.show()

The heat maps, equations and contours work in 3D too: as cuts or a cloud, and as surfaces.
`p.scale(x=log)` shows log(x) along an axis, so that 100 is where it says 2, and
`p.scale(x=3)` makes it three times as long. `p.cut(z=1)` cuts a 3D plot open.

Partial differential equations move, with a slider for the time and a button to play it.
There are histograms, distributions and fitted curves too:

    p = Plot(dimensions=3)                                      # a wave on a square
    p.pde(lambda t, x, y, u, D: D("x", "x") + D("y", "y"), [(0, 1), (0, 1)], {"all": 0},
          [lambda x, y: exp(-50*((x - 0.3)**2 + (y - 0.4)**2)), 0], t=(0, 2))
    p.show()

    data = normal_sample(500, 100, 15)
    p = Plot()
    p.histogram(data, density=True)
    p.distribution("normal", 100, 15, area=(85, 115))           # the legend has the chance
    p.show()

The points are worked out in C++, so plots need the C++ core. The page comes from a small
server that only your own computer can reach. `python examples/plots.py` shows a few plots,
and `help(Plot)` has the rest.

Other coordinates and complex functions work too:

    p = Plot()
    p.polar(lambda theta: 1 + cos(theta))                       # also cylindrical and spherical in 3D
    p.implicit(lambda r, theta: r - 2, coordinates="polar")     # and 12 other systems, or your own
    p.show()

    p = Plot()
    p.domain_coloring(gamma, coloring="tiles")                  # in 3D also as a surface or on a ball
    p.show()

## Folders

| Folder | Contents |
|---|---|
| `core` | Num, Interval, ComplexInterval, elementary functions, formulas, Vector, Matrix, Polynomial |
| `linear_algebra` | rank, spans, eigenvalues, decompositions, linear maps; Hermitian and other sesquilinear forms with their signature, complex structures, antilinear maps |
| `calculus` | derivatives, also of unknown functions, definite and indefinite integrals, exact power series, continued fractions of functions, roots, systems of equations, minimum and maximum (also with constraints), Taylor polynomials, vector calculus, sums, sums as formulas, finite differences, umbral calculus (Sheffer and Appell sequences), fractional derivatives and integrals, limits |
| `differential_equations` | ODEs, fractional differential equations, boundary value problems, PDEs |
| `number_theory` | primes, number theory functions, number sequences, counting, partitions, continued fractions, best approximations, Pell's equation, numbers in any base with your own digits |
| `special` | gamma, zeta, Bessel, elliptic, Mittag-Leffler and other special functions; q-series: q-Pochhammer symbols, q-binomials, basic hypergeometric series, theta functions and eta quotients, and finding their identities |
| `large_numbers` | hyperoperations, tetration, super logarithm and super square root, Ackermann and Graham's number, factorials of numbers of any size, superfactorials, the fast-growing hierarchy; reading, comparing and converting up-arrows, arrays (BEAF) of any dimension, extended Hyper-E and Cascading-E, up to the small Veblen ordinal |
| `ordinal_theory` | ordinals up to the small Veblen ordinal with all their arithmetic, logarithms and fundamental sequences, epsilon numbers, infinite cardinals and what the axioms of set theory say about them, Goodstein's sequences, the Hydra, the Hardy and slow-growing hierarchies |
| `surreal_numbers` | surreal numbers such as omega - 1, omega/2 and 1/omega: arithmetic, left and right sets, sign expansions, birthdays |
| `constants` | golden ratio, Feigenbaum, Khinchin and other mathematical constants; physical constants with their units |
| `statistics` | mean, variance, correlation; distributions such as normal, t and binomial, random samples, hypothesis tests (t, F, chi-square, exact and rank tests), linear regression |
| `probability_theory` | random variables that you can add, multiply and compare; conditional probability, joint distributions, moments and generating functions, Bayes; confidence intervals, maximum likelihood, bootstrap, Fisher information |
| `fitting` | polynomials and splines through points, polynomial and curve fitting, Padé approximants |
| `transforms` | Fourier series, FFT; Fourier, Laplace, Mellin, Hankel and Hilbert transforms |
| `tensors` | Tensor, multilinear algebra (exterior and symmetric powers, tensor rank, CP and Tucker decompositions), tensor fields; metrics, covariant derivatives, curvature, geodesics, distances, Killing fields |
| `variations` | calculus of variations: Euler-Lagrange equations, constraints, conserved quantities by Noether's theorem, and the function that makes an integral smallest |
| `geometry` | curves, surfaces; differential forms, the codifferential, Hodge Laplacian and potentials, and discrete forms on triangle meshes; spheres, hyperbolic space and other ready-made spaces; Euclidean and analytic geometry (lines, circles, triangles, conics, planes, spheres, quadrics); affine and projective maps, cross ratios and finite projective planes; the hyperbolic plane, spheres and the elliptic plane, with tilings; finite metric spaces and the distances between them |
| `abstract_algebra` | groups, rings, fields, Galois groups, representations, Lie algebras, quaternions and octonions, split-complex, dual and other hypercomplex numbers, quaternion matrices, motions in space, number systems with your own rules |
| `plotting` | plots in 2D and 3D: functions, curves, surfaces, equations, contours, heat maps, vector fields, solutions of differential equations, partial differential equations that move, histograms, distributions, fits, tangents, inequalities, dynamical systems, fractals, other coordinates, complex functions, the objects of geometry, graphs, points and sliders |
| `simulations` | simulations that run in the browser, with sliders and things to drag: gravity from orbits to galaxies, pendulums, springs, collisions, spinning bodies, thrown things, heat in plates of any material, gases with pressure and entropy, random walks, wind tunnels with drag and lift, smoke, waves on water, splashing drops, light in lenses and slits, charges in fields, magnets, circuits with switches and transistors, solids that bend and crack, cloth in the wind, atoms that freeze and melt, black holes and what they look like, things near the speed of light, quantum waves, your own forces and rules, and your own equations as text, with units, sliders, and switches from one formula to another. Every number that a simulation was made with has a slider in the page (or `s.change(masses=3)`), and `s.settings(theme="dark")` changes how it looks |
| `parallel_computing` | your own functions on all cores with all digits, sums, how many cores to use; a mode where functions give floats; long lists of floats and products of fast matrices on a graphics card, with the driver it already has |
| `distributed_mathematics` | the mathematics of splitting up work: laws of speedup, tasks and plans, sums and random experiments on all cores, simulated clusters with messages, matrix products on them, equations split into parts, time split into parts, averages in networks |
| `topology` | shapes from triangles, homology, fundamental groups, surfaces; finite topological spaces; open and closed sets of real numbers |
| `logic` | statements that are true or false: truth tables, tautologies, valid arguments, shorter forms, and a SAT solver; numbers that satisfy conditions (an SMT solver); statements about all whole or real numbers with + and <; "for all" and "there exists" in finite structures, finding structures for axioms, comparing them; the axioms of set theory (ZFC); subsets, ways to split a set, relations, and partial orders |
| `graph_theory` | graphs with and without directions and weights, also with loops and double edges: shortest paths, spanning trees, tours, flows, matchings, cliques, colorings, planar graphs, symmetries, and eigenvalues |
| `automata_theory` | finite automata, regular expressions, context-free grammars with parse trees, pushdown automata, and cellular automata such as rule 30 and the game of life |
| `computability_theory` | Turing machines and whether they halt, also with several tapes or heads, guesses, chance, amplitudes and oracles; busy beavers, lambda calculus in several orders and with jumps (lambda-mu), the pi-calculus, recursive functions, register machines, FRACTRAN, numbers for programs, and Post's correspondence problem |
| `proof_system` | theories with axioms of groups, rings, orders, whole numbers, ZFC or your own; proofs line by line, checked down to the rules of logic, where small steps are filled in; proofs that ashmath finds by itself, also inductions, proofs about whole and real numbers that can calculate, and proofs in theories with a hundred theorems; rewriting systems that decide what is equal; induction and other axioms for any formula; assumed theorems, what follows from them, and what every theorem rests on; definitions |
| `nonclassical_logic` | modal logic with 15 systems from K to S5 and provability logic, Kripke models, who knows what, intuitionistic logic with proofs that are programs, many-valued and fuzzy logic, linear logic with proofs, nine paraconsistent logics where a contradiction doesn't prove everything, relevant logic |
| `type_theory` | programs whose types are found (Hindley and Milner), System F and F-omega, and dependent types: types of your own, induction, and proofs that are checked by a small kernel |
| `higher_order_logic` | "for all" and "there exists" for sets and functions, in simple type theory: proofs that ashmath finds, proofs in steps, a small checker for both, small worlds as counterexamples, and higher-order unification |
| `interactive_proofs` | proofs one step at a time for a theory or a type theory: see what is known and what is left, take steps back, get hints, save a proof and go on later |
| `formal_mathematics` | a library of 23 theories, such as logic, sets, orders, groups, fields, real numbers, whole numbers, geometry and topological spaces, with about 280 theorems, each marked as proven or assumed; search by words or by formula; theorems of one theory used in another one, such as those of groups for +; your own libraries as readable text |
| `formal_verification` | whether a system with states always does what it should (model checking with CTL, LTL and both together, also if steps must come fairly), with the steps that lead to a mistake; proofs that a small program is right for all inputs and ends (Hoare logic), with loop invariants that ashmath finds, or inputs for which it is wrong |
| `knowledge` | everything that ashmath knows as one graph of 4,300 theorems, definitions, equations, quantities and functions: search by words or formula, what depends on what, how two things are connected, questions with patterns; your own graphs as readable text |
| `conjectures` | guesses from examples: laws of a theory, with proofs and counterexamples, and which of them are new; inequalities between numbers that belong to things such as graphs; which properties follow from others; formulas for sequences |
| `measure_theory` | sigma-algebras, measures with densities, points and Cantor parts, Lebesgue's integral, decompositions, conditional expectation, distances between measures, fractal dimension, ergodic means |
| `functional_analysis` | sequence spaces, L^p, Sobolev, Holder, Lorentz, Orlicz, Hardy, Bergman, Fock and kernel spaces, duals, Hahn-Banach, Lax-Milgram, frames, 16 inequalities with both sides worked out, and 110 theorems in words |
| `operator_theory` | norms, numerical range, dilations and other tools for matrices; shifts, Toeplitz operators, operators on functions, integral operators and Fredholm determinants, Sturm-Liouville and Schrödinger operators |
| `spectral_theory` | the spectral theorem, functions of matrices, resolvents, pseudospectra, Riesz projections, perturbation theory, Jacobi operators, orthogonal polynomials, band spectra, heat traces |
| `operator_algebras` | Wiener's algebra, group algebras, matrix algebras and their radicals and characters; C*-algebras, states, the GNS construction, completely positive maps, Cuntz and rotation algebras, AF algebras |
| `fourier_analysis` | FFT of grids, cosine and sine transforms, exact transforms modulo a prime; spectra, windows, spectrograms, filters, resampling; sums of Fourier series without overshoot, Poisson summation; spikes, steps and waves with exact Fourier transforms; wavelets; functions on finite groups and on the sphere |
| `distribution_theory` | functions with jumps, spikes and poles that always have derivatives, in one or several variables: products, convolutions, test functions, layers on curves and surfaces; fundamental solutions of ordinary equations, heat, waves and potentials |
| `numerical_algebra` | sparse matrices and their elimination; conjugate gradients, MINRES, GMRES, BiCGSTAB, Gauss-Seidel and preconditioners; a few eigenvalues of large matrices; condition numbers, error bounds, and solutions and eigenvalues with proof |
| `automatic_differentiation` | the slopes of a function by all of its inputs at once, through loops, matrices, integrals, roots, minima and differential equations; products with first and second derivatives, sparse tables of slopes, your own rules |
| `fast_algorithms` | multigrid; the fast multipole method; matrices of low rank and hierarchical ones; tensor trains and integrals over many variables; Toeplitz and circulant matrices; Fourier sums at any points |
| `discrete_mathematics` | formulas for recurrences, the master theorem, generating functions, inclusion and exclusion, surjections, rook numbers, compositions, whole-number solutions, Gray codes, de Bruijn sequences, stable matchings |
| `asymptotic_analysis` | series for large x or close to a point, which function grows faster; Laplace's method, stationary phase, saddle points, sums with many terms; roots and differential equations with a small number, vibrations, multiple scales, boundary layers, the WKB method, energy levels and tunneling |
| `integral_equations` | Fredholm, Volterra and Abel equations, also of the first kind and nonlinear ones, resolvent kernels; Green's functions as formulas, the method of images for walls, wedges, boxes, discs and balls, a table of 30 Green's functions |
| `matrix_groups` | GL, SL, O, SO, U, SU, Sp and the Lorentz group: their elements, random ones, dimension, pieces, loops, center, Lie algebra, logarithms and averages; Iwasawa and Bruhat decompositions; rotations and Lorentz transformations as 2 x 2 matrices |
| `lie_theory` | the matrices of the representations of simple Lie algebras, their sums, products, powers and parts; branching to smaller Lie algebras; the Baker-Campbell-Hausdorff formula; which Lie algebra it is, compact forms; pictures of roots and weights |
| `grassmann_algebra` | numbers that anticommute, their functions, derivatives and Berezin integrals, also over a ring; Pfaffians, Wick's theorem, fermion operators, supermatrices; lines and planes that meet |
| `clifford_algebra` | products of vectors for any signature, rotors, mirror images, planes, lines and points; which matrices the algebra is; gamma matrices in any number of dimensions and their bases; spinors, Dirac's equation, which kinds of spinors there are |
| `representation_theory` | exact matrices of all irreducible representations of a finite group, splitting and combining representations, maps between them, other fields; permutations and Young diagrams, Schur polynomials; Clebsch-Gordan coefficients, Wigner's symbols and matrices |
| `commutative_algebra` | modules over polynomials, syzygies, free resolutions, Betti numbers, Hilbert series; primary decomposition, prime and radical ideals, multiplicities, singular points; rational functions and localization |
| `optimization_theory` | linear and quadratic programs with exact answers, whole numbers, duality and prices; packing and assignment; conditions of Lagrange, Karush, Kuhn and Tucker, all critical points in a box; convex functions with proof, Legendre transforms; semidefinite programs; the usual ways downhill, the lowest of many dips |
| `dynamical_systems` | fixed points and their kinds, Lyapunov functions, conserved quantities, limit cycles, Poincaré sections, Lyapunov exponents; repeated maps with their cycles, rotation numbers and tangles; bifurcations; subshifts and entropy; the dimension of attractors |
| `approximation_theory` | the best polynomials and fractions, with proven errors; Chebyshev series to calculate with; fractions that find their own degree, with poles; least squares for functions; B-splines and Bezier curves; polynomials with given slopes; bounds for errors |
| `stochastic_processes` | Markov chains with exact fractions: the long run, chances and times to get somewhere, when to stop; jumps at any time, births and deaths, queues and networks of them; arrivals and renewals; families that die out; random walks; Brownian motion; Gaussian processes that learn from points; hidden Markov models |
| `stochastic_calculus` | stochastic differential equations: Itô's formula, martingales, solutions as formulas, exact averages, densities, the long run, Stratonovich, Girsanov, random paths; Itô integrals; prices of options and their Greeks |
| `monte_carlo` | integrals in many dimensions with random or even points, averages with less error, rare things; points from any density with Metropolis, Hamilton or Gibbs, and if they can be trusted; many paths of a random equation; simulated annealing; particle filters |
| `summability_theory` | sums for divergent series: Cesaro, Abel, Euler, Borel and Ramanujan, and which of them work; methods as matrices, if they are regular, and if one includes another |
| `integro_differential_equations` | equations with a derivative and an integral of the unknown function: formulas if they are linear with constant numbers, numbers for all others; higher derivatives, systems, fixed ends |
| `stochastic_differential_equations` | random paths with an error that you choose, noise that can be looked at as closely as you like, methods for stiff equations, jumps, and fits of an equation to data |
| `delay_differential_equations` | equations that react late: one or many delays, also ones that depend on the time or the solution; formulas piece by piece; which delays keep everything stable |
| `functional_differential_equations` | equations with integrals over the past, earlier slopes, or values from the future, and the pantograph equation |
| `numerical_pdes` | partial differential equations on any shape in the plane: triangles that fill it, finite elements for heat, waves and vibrations that know their error and make smaller triangles where needed; finite volumes for shocks in gases, water and traffic, also with grids that adapt; exact solutions where two states meet; which finite difference schemes are stable |
| `differential_algebraic_equations` | equations of which some have no derivatives, like a rod that keeps its length: their index and hidden conditions, starting values that fit, solutions for any index with any number of digits, also stiff ones; linear systems taken apart; equations with a place too, on a grid |
| `symplectic_geometry` | symplectic spaces and their subspaces, Williamson's springs, Gromov's width of ellipsoids; manifolds with a symplectic form, Poisson brackets, Darboux coordinates, moment maps, reduction; polytopes of toric manifolds; motions that keep their energy for a very long time |
| `enumerative_combinatorics` | things made of smaller things, with or without names: counted, listed or drawn at random; colorings, necklaces and graphs up to symmetry (Pólya); lattice paths with any steps and walls; permutations by descents, inversions and patterns; domino tilings, plane partitions |
| `clifford_theory` | how the characters of a group split over a normal subgroup: orbits, inertia groups, Clifford's correspondence, extensions, Gallagher's theorem; characters that come from smaller groups, M-groups |
| `high_precision` | whole-number relations between numbers (PSLQ), polynomials and formulas for a number from its digits, short vectors in lattices (LLL), sums to very many digits, far digits of pi, digits that are proven |
| `quantum_mechanics` | states, spins, measurements and entanglement; wave functions in any number of dimensions; boxes, springs, hydrogen, and the levels of any potential; barriers and scattering; perturbation theory; fermions and bosons; Pauli's equation, Berry's phase, sums over paths |
| `atomic_physics` | electron configurations, terms and Hund's rules; fine structure by Dirac, Lamb shift, hyperfine structure; atoms in magnetic and electric fields; Rydberg atoms; Hartree-Fock for every atom |
| `molecular_physics` | shapes of molecules, point groups with their character tables, vibrations, rotation; molecules with two atoms, Morse's potential; one electron and two nuclei exactly; Hückel's method and orbitals |
| `spectroscopy` | selection rules, strengths and lifetimes, natural, Doppler and Voigt widths; the spectra of hydrogen, and of molecules that turn and swing; Raman's scattering; Franck-Condon factors |
| `molecular_quantum_chemistry` | molecules from first principles: Gaussian basis sets, Hartree-Fock, density functionals, perturbation theory, configuration interaction; best shapes, transition states, vibrations, dipoles, orbitals, excited states |
| `chemical_physics` | reaction rates by Arrhenius, Eyring and Marcus, tunneling; many reactions at once and their balance; entropy and heat of gases, transition states, RRKM; energy surfaces with their passes and paths, and atoms that roll over them |
| `nuclear_physics` | 3558 nuclides with their measured masses, half-lives and decays (NUBASE2020), and the liquid drop; decay chains, ages of rocks, alpha, beta and gamma decay; reactions with their energies, fusion in stars; cross sections of Rutherford, Mott, Breit and Wigner, Klein and Nishina |
| `nuclear_structure` | the shell model with magic numbers, spins and moments; Nilsson's orbits in long nuclei; pairing; protons and neutrons with any force between them; rotating nuclei and interacting bosons |
| `solid_state_physics` | the 14 lattices, reciprocal lattice, Brillouin zones and symmetry; crystals with density, neighbors, Madelung's constant; X-ray and neutron diffraction; metals by Drude and Sommerfeld |
| `band_theory` | energies of electrons in crystals: tight binding with s, p and d orbitals, nearly free electrons and pseudopotentials, rows of barriers; gaps, effective masses, velocities, densities of states, Fermi energies, pictures of bands |
| `phonon_theory` | vibrations of any lattice from springs, potentials and charges; sound, densities of states, heat capacity, entropy, Debye temperatures, how far atoms swing |
| `condensed_matter` | semiconductors with doping, diodes, excitons; currents, thermoelectric voltage and heat from any bands; Lindhard's screening and plasmons; Landau levels and the quantum Hall effect |
| `many_body` | creators and annihilators with exact algebra; all states of a few particles with any forces; the models of Hubbard, Bose and Hubbard, and Heisenberg; Green's functions, self-energies, entanglement, changes with time; Bogoliubov's particles, mean fields; Bethe's solutions for long rings and endless chains |
| `physics` | numbers with units that convert and check themselves; the equations of a first college course, from motion to nuclei, and hundreds more, solved for any letter; your own equations; thermodynamic potentials, states, liquid and gas, engines; energy levels, quantum gases and the Ising model; electromagnetic fields with Maxwell's equations to check and solve, fields of charges, wires, antennas and waveguides; lenses, thin films, polarized light, diffraction, laser beams, nonlinear optics; waves, drums, rooms and sound; flows around cylinders and wings, boundary layers, and checking the Navier-Stokes equations; stress and strain, elastic materials, and beams; large deformations and rubber; the atmosphere, shock waves, airfoils and wings; plasmas, their waves and drifts, and fusion; magnetohydrodynamic waves, liquid metal, tokamaks and stellar winds |
| `error_propagation` | numbers with an uncertainty that goes along through every formula, also when they are correlated: repeated readings, weighted means, what the uncertainty consists of, rounding for reports, random inputs |
| `data_tables` | tables whose columns have units: read and write CSV and JSON, filter, sort, group, join, plot |
| `scientists_toolbox` | fits with full error reports, also with errors in x, and which curve is best; design of experiments, effects of factors, best conditions, how many measurements it takes; results as LaTeX and in notebooks |
| `relativity` | four-vectors, Lorentz boosts, world lines, rockets and collisions; 24 ready-made spacetimes, from Minkowski to Kerr-Newman, wormholes and warp drives, and your own; Einstein's field equations, energy-momentum tensors, geodesics, light rays, horizons, tidal forces; black holes, neutron stars, the expanding universe, and gravitational waves |

`ashmath_summary.txt` lists every function.

## Adding a function

1. Write it in the file where it belongs.
2. Add its name to `__all__` at the top of that file.
3. Add it to the import and to `__all__` in that folder's `__init__.py`.

For a new file, also add it to the list at the bottom of `ashmath/__init__.py`.

If two files need each other, put one of the imports inside the function
that uses it.

## Tests

Everything, several files at a time (GitHub runs this too, and it finds new test files itself):

    python tests/run_all.py

With `--part=2/4` it does only the second quarter of them. GitHub shares the work between four computers this way.
With `--half=1` or `--half=2` it does only half of the tests without the C++ core (but all of `test_docs.py`). GitHub
gives each half to two of its four setups, so that each test meets Windows and Linux, and an old and a new Python.

Or one at a time. Quick checks, then one file for each folder:

    python tests/test_ashmath.py
    python tests/test_core.py
    python tests/test_interval.py
    python tests/test_complex_interval.py
    python tests/test_proofs.py             # proven roots, integrals and minimums
    python tests/test_complex_analysis.py   # proven zeros, poles and contour integrals (needs the C++ core)
    python tests/test_proven_special.py     # special functions in proofs (needs the C++ core)
    python tests/test_number_theory.py
    python tests/test_continued_fractions.py
    python tests/test_partitions.py
    python tests/test_linear_algebra.py
    python tests/test_calculus.py
    python tests/test_differences.py        # finite differences and sums as formulas
    python tests/test_umbral.py             # Sheffer sequences and operators made of derivatives
    python tests/test_q_series.py           # q-series, products and identities
    python tests/test_fractional.py         # fractional calculus and differential equations
    python tests/test_large_numbers.py      # tetration, Hyper-E, Cascading-E, BEAF, the fast-growing hierarchy
    python tests/test_infinite_integrals.py
    python tests/test_unknown_functions.py
    python tests/test_power_series.py
    python tests/test_special_functions.py
    python tests/test_slopes.py             # derivatives and roots of special functions
    python tests/test_complex_linear_algebra.py     # forms, complex structures, antilinear maps
    python tests/test_statistics.py
    python tests/test_hypothesis_tests.py
    python tests/test_probability_theory.py # random variables, joint distributions, Bayes, estimators
    python tests/test_fitting.py
    python tests/test_differential_equations.py
    python tests/test_transforms.py
    python tests/test_tensors.py
    python tests/test_variations.py
    python tests/test_geometry.py
    python tests/test_euclidean.py          # also conics and quadrics
    python tests/test_affine_projective.py
    python tests/test_non_euclidean.py
    python tests/test_metric_spaces.py
    python tests/test_abstract_algebra.py
    python tests/test_quaternions.py
    python tests/test_topology.py
    python tests/test_logic.py              # truth tables, the SAT solver
    python tests/test_relations.py          # finite sets and relations
    python tests/test_orders.py             # partial orders and Hasse diagrams
    python tests/test_first_order.py        # "for all" and "there exists"
    python tests/test_model_theory.py       # finding and comparing structures
    python tests/test_set_theory.py         # the axioms of ZFC
    python tests/test_graph_theory.py       # graphs and their drawings
    python tests/test_ordinal_theory.py     # ordinals, cardinals, Goodstein's sequences
    python tests/test_surreal_numbers.py    # arithmetic, sign expansions, birthdays
    python tests/test_automata_theory.py    # automata, regular expressions, grammars
    python tests/test_computability_theory.py   # Turing machines of all kinds, lambda calculi, recursive functions
    python tests/test_proof_system.py       # proofs from axioms, and that nothing false can be proven
    python tests/test_theorem_proving.py    # proofs that ashmath finds, also about numbers, rewriting, conditions
    python tests/test_nonclassical_logic.py # modal, intuitionistic, many-valued, linear, paraconsistent and relevant logic
    python tests/test_type_theory.py        # types of programs, System F, dependent types, proofs
    python tests/test_higher_order_logic.py # proofs about sets and functions, and that nothing false can be proven
    python tests/test_interactive_proofs.py # proofs one step at a time
    python tests/test_formal_mathematics.py # every proof in the library of theorems
    python tests/test_formal_verification.py   # systems against trying all ways, programs against running them
    python tests/test_knowledge.py          # searching, what depends on what, your own graphs
    python tests/test_conjectures.py        # guessed laws, bounds, rules and formulas
    python tests/test_measure_theory.py     # measures and integrals
    python tests/test_functional_analysis.py    # spaces, inequalities, theorems
    python tests/test_operator_theory.py    # shifts, Toeplitz, integral and differential operators
    python tests/test_spectral_theory.py    # spectra, resolvents, Jacobi operators, bands
    python tests/test_operator_algebras.py  # Banach algebras, C*-algebras, states, positive maps
    python tests/test_fourier_analysis.py   # spectra, wavelets, spikes, groups, spheres
    python tests/test_distribution_theory.py    # derivatives, convolutions, fundamental solutions
    python tests/test_numerical_algebra.py  # sparse matrices, step by step methods, error bounds
    python tests/test_automatic_differentiation.py  # slopes against formulas, also through solvers
    python tests/test_fast_algorithms.py    # multigrid, multipoles, tensor trains against the slow way
    python tests/test_discrete_mathematics.py   # recurrences, generating functions, counting
    python tests/test_asymptotic_analysis.py    # series, large integrals, WKB, small numbers in equations
    python tests/test_integral_equations.py # integral equations, Green's functions, mirror images
    python tests/test_matrix_groups.py      # random elements, logarithms, averages, double covers
    python tests/test_lie_theory.py         # representations, branching, exponentials
    python tests/test_grassmann_algebra.py  # anticommuting numbers, integrals, Pfaffians
    python tests/test_clifford_algebra.py   # rotors, gamma matrices, spinors
    python tests/test_representation_theory.py  # matrices of groups, Young diagrams, spins
    python tests/test_commutative_algebra.py    # syzygies, resolutions, primary decomposition, fractions
    python tests/test_optimization_theory.py    # programs and their duals, conditions for a minimum, ways downhill
    python tests/test_dynamical_systems.py  # limit cycles, Lyapunov exponents, bifurcations, subshifts
    python tests/test_approximation_theory.py   # best polynomials and fractions, Chebyshev series, B-splines
    python tests/test_stochastic_processes.py   # chains, queues, walks against all paths, Brownian motion
    python tests/test_stochastic_calculus.py    # Itô's formula, solutions put back, option prices
    python tests/test_monte_carlo.py        # errors that must be honest, even points, chains, filters
    python tests/test_summability_theory.py # divergent series against the zeta function and integrals
    python tests/test_integro_differential_equations.py # solutions put back, and against formulas
    python tests/test_stochastic_differential_equations.py  # paths against formulas, jumps, fits to known data
    python tests/test_delay_differential_equations.py   # against formulas piece by piece, and stability
    python tests/test_functional_differential_equations.py  # against formulas and other methods
    python tests/test_numerical_pdes.py     # against exact solutions, errors that must be honest, nothing gets lost
    python tests/test_differential_algebraic_equations.py  # against formulas, ordinary equations, and systems made from known ones
    python tests/test_symplectic_geometry.py # forms, moment maps, polytopes, energies that stay
    python tests/test_enumerative_combinatorics.py  # counts against lists of everything
    python tests/test_clifford_theory.py    # Clifford's theorems for many groups and all their normal subgroups
    python tests/test_high_precision.py     # relations that are found or ruled out, long sums, proven digits
    python tests/test_quantum_mechanics.py  # levels, scattering, spins and paths against formulas and against each other
    python tests/test_atomic_physics.py     # measured lines, published energies, ground states of the elements
    python tests/test_molecular_physics.py  # symmetry, vibrations of isotopes, exact energies, measured distances
    python tests/test_spectroscopy.py       # sum rules, measured lines, widths against integrals
    python tests/test_molecular_quantum_chemistry.py  # PySCF's energies, exact limits, forces against slopes
    python tests/test_chemical_physics.py   # formulas, measured entropies, known passes, rates in two ways
    python tests/test_nuclear_physics.py    # measured energies, formulas of Bateman and Gamow, cross sections
    python tests/test_nuclear_structure.py  # exact limits, forces against integrals, measured levels
    python tests/test_solid_state_physics.py  # known sums over crystals, rings of powders, cells, metals from tables
    python tests/test_band_theory.py        # formulas for simple lattices, published gaps and masses, barriers in two ways
    python tests/test_phonon_theory.py      # formulas for chains, laws of heat, ions, sums over the zone in two ways
    python tests/test_condensed_matter.py   # limits with formulas, sum rules, Hall numbers from the states
    python tests/test_many_body.py          # matrices built in another way, sum rules, chains with formulas
    python tests/test_physics.py            # units, and every equation solved for every letter
    python tests/test_electromagnetism.py   # fields put into Maxwell's equations
    python tests/test_optics.py             # lenses, films, lasers, nonlinear optics
    python tests/test_waves.py              # water, drums, sound
    python tests/test_thermodynamics.py     # potentials, engines, energy levels, quantum gases
    python tests/test_fluids.py             # flows, boundary layers
    python tests/test_elasticity.py         # stress, materials, beams
    python tests/test_continuum_mechanics.py    # large deformations, rubber
    python tests/test_aerodynamics.py       # the atmosphere, shocks, wings
    python tests/test_plasma_physics.py     # plasmas, waves, drifts, fusion
    python tests/test_mhd.py                # magnetohydrodynamics
    python tests/test_relativity.py         # special and general relativity
    python tests/test_error_propagation.py  # uncertainties against exact rules and random numbers
    python tests/test_data_tables.py        # tables against plain lists, files written and read back
    python tests/test_scientists_toolbox.py # fits, designs, LaTeX
    python tests/test_units_in_calculus.py  # derivatives and integrals with units
    python tests/test_parallel_computing.py # other processes, arrays, and graphics cards if there is an OpenCL driver
    python tests/test_float_mode.py         # use_floats
    python tests/test_own_math.py           # functions of floats, fractions and random numbers, against Python's
    python tests/test_distributed_mathematics.py    # speedup laws, plans, simulated clusters, equations in parts
    python tests/test_constants.py
    python tests/test_docs.py               # the inputs and examples that help() shows

Add `--python` to test the Python version of `Num` instead of the C++ core
(all but the first and `test_statistics.py`), or names of tests to run only those.

These need the C++ core. Most check that it agrees with the Python version:

    python tests/test_bigint.py
    python tests/test_number.py
    python tests/test_formula.py
    python tests/test_matrix.py
    python tests/test_primes.py
    python tests/test_special.py
    python tests/test_polynomials.py
    python tests/test_plotting.py           # also opens the page in Chrome, if you have it
    python tests/test_plotting_data.py      # so does this one: statistics and PDEs
    python tests/test_plotting_extras.py    # and this one: key points, saving, code in the page
    python tests/test_plotting_more.py      # and this one: dragging, inequalities, dynamical systems
    python tests/test_plotting_geometry.py  # and this one: the objects of geometry
    python tests/test_simulations.py        # simulations, against known periods, energies and ways
    python tests/test_relativity_quantum_simulations.py      # black holes, clocks that move, and quantum waves
    python tests/test_fractals.py           # and this one: fractals
    python tests/test_copies.py             # and this one: shapes made of smaller copies
