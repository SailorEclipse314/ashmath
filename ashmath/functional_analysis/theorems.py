"""The main theorems of measure theory, functional analysis, Banach algebras, operator theory, C*-algebras and spectral theory."""

from difflib import get_close_matches

__all__ = ["analysis_theorem", "analysis_theorems", "AnalysisTheorem"]

_M, _F, _B = "measure theory", "functional analysis", "Banach algebras"
_O, _C, _S = "operator theory", "C*-algebras", "spectral theory"

# topic, name, what it says, the formula, and names in ashmath that go with it
_THEOREMS = [
    # -- measure theory --
    (_M, "Caratheodory extension", "A measure on an algebra of sets extends to the sigma-algebra that it generates. If the measure is "
     "sigma-finite, there is only one way. The measurable sets are those that cut every set into two parts that add up.",
     "m*(E) = m*(E & A) + m*(E - A) for all E", "OuterMeasure"),
    (_M, "Dynkin pi-lambda", "If a Dynkin system has a pi-system in it, it has the whole sigma-algebra that the pi-system generates. So "
     "two finite measures with the same total that agree on a pi-system agree on all of it.", "P in L  =>  sigma(P) in L",
     "is_pi_system dynkin_system"),
    (_M, "monotone convergence", "For measurable functions f_n >= 0 that go up to f at each point, the integrals go to the integral of f.",
     "0 <= f_n up to f  =>  int f_n dm -> int f dm", "lebesgue_integral simple_approximation"),
    (_M, "dominated convergence", "If f_n goes to f almost everywhere and all |f_n| are below one g with a finite integral, the limit can go inside "
     "of the integral.", "|f_n| <= g, int g dm < inf  =>  int |f_n - f| dm -> 0", "lebesgue_integral"),
    (_M, "Fatou lemma", "For measurable functions f_n >= 0, the integral of the lower limit is at most the lower limit of the integrals.",
     "int liminf f_n dm <= liminf int f_n dm", "lebesgue_integral"),
    (_M, "Fubini-Tonelli", "On a product of two sigma-finite measures, the order of integration doesn't matter if f >= 0, or if |f| has a finite "
     "integral.", "int f d(m x n) = int (int f dn) dm = int (int f dm) dn", "ProductMeasure"),
    (_M, "Radon-Nikodym", "If n is 0 on each set where m is 0, and both are sigma-finite, n has a density with respect to m, which is unique up "
     "to a set where m is 0.", "n << m  =>  n(A) = int_A (dn/dm) dm", "Measure FiniteMeasure"),
    (_M, "Lebesgue decomposition", "Each sigma-finite measure n is, in one way, a sum of one with a density with respect to m and one that lives on "
     "a set where m is 0. On the line, the second is a sum of points and a singular continuous part.",
     "n = n_ac + n_s,  n_ac << m,  n_s _|_ m", "Measure FiniteMeasure"),
    (_M, "Hahn decomposition", "For a signed measure the space splits into a set where it's never below 0 and one where it's never above 0.",
     "X = P + N,  n(A & P) >= 0,  n(A & N) <= 0", "Measure FiniteMeasure"),
    (_M, "Jordan decomposition", "A signed measure is, in one way, the difference of two measures that live on different sets. Their sum "
     "is its total variation.", "n = n+ - n-,  n+ _|_ n-,  |n| = n+ + n-", "Measure FiniteMeasure"),
    (_M, "Egorov", "On a set with finite measure, functions that converge almost everywhere converge uniformly, up to a set as small as you like.",
     "m(X) < inf, e > 0  =>  f_n -> f uniformly on X - E with m(E) < e", "essential_supremum"),
    (_M, "Lusin", "A measurable function on an interval is continuous on a closed set that misses as little as you like.",
     "f continuous on K, m([a, b] - K) < e", "level_set"),
    (_M, "Riesz-Fischer", "Each L^p with p >= 1 is complete, and each Cauchy sequence has a part that converges almost everywhere.",
     "|f_n - f_m|_p -> 0  =>  |f_n - f|_p -> 0 for some f", "LebesgueSpace"),
    (_M, "Lebesgue differentiation", "For a locally integrable f, the means over small balls go to f(x) for almost all x.",
     "(1/m(B)) int_B f dm -> f(x) as B shrinks to x", "maximal_function"),
    (_M, "Hardy-Littlewood maximal", "The maximal function is of weak type (1, 1), and bounded on L^p for p > 1.",
     "m(Mf > t) <= C |f|_1 / t,  |Mf|_p <= C_p |f|_p", "maximal_function"),
    (_M, "Borel-Cantelli", "If the measures of sets have a finite sum, almost no point is in infinitely many of them. For independent events with an "
     "infinite sum of probabilities, almost all points are.", "sum m(A_n) < inf  =>  m(limsup A_n) = 0", "FiniteMeasure"),
    (_M, "Birkhoff ergodic", "For a map that keeps a probability measure, the means of f along almost all orbits converge. If the map is ergodic, they go to the "
     "integral of f.", "(1/n) sum f(T^k x) -> int f dm", "birkhoff_average transfer_operator"),
    (_M, "Riesz-Markov-Kakutani", "Each positive functional on the continuous functions with compact support, on a locally compact Hausdorff space, is the "
     "integral for exactly one regular Borel measure.", "L(f) = int f dm", "ContinuousFunctions Measure"),
    (_M, "change of variables", "Integrating against the image of a measure is the same as putting the map inside.",
     "int f d(T_* m) = int f(T(x)) dm(x)", "Measure"),
    (_M, "layer cake", "The integral of a power can be found from the measures of the sets where f is large.",
     "int |f|^p dm = p int_0^inf t^(p - 1) m(|f| > t) dt", "distribution_function"),
    (_M, "Hutchinson", "If maps with ratios r_i that shrink all distances alike don't overlap (the open set condition), the dimension s of their "
     "attractor solves one equation.", "sum r_i^s = 1", "similarity_dimension CantorSet"),
    # -- functional analysis --
    (_F, "Hahn-Banach", "A bounded functional on a part of a normed space extends to the whole space with the same norm.",
     "F = f on M,  |F| = |f|", "hahn_banach_extension"),
    (_F, "Hahn-Banach separation", "Two convex sets without a common point, one of them open, can be separated by a hyperplane. If one is closed and "
     "the other compact, strictly.", "Re f(a) < c <= Re f(b)", "separating_hyperplane"),
    (_F, "uniform boundedness", "If a family of bounded operators on a Banach space is bounded at each point, its norms are bounded. Also named "
     "after Banach and Steinhaus.", "sup |T x| < inf for each x  =>  sup |T| < inf", "operator_norm"),
    (_F, "open mapping", "A bounded operator from a Banach space onto another one takes open sets to open sets.",
     "T(X) = Y  =>  T(open) is open", "operator_norm"),
    (_F, "bounded inverse", "A bounded operator between Banach spaces that is one to one and onto has a bounded inverse.",
     "T bijective  =>  |T^-1| < inf", "neumann_series"),
    (_F, "closed graph", "An operator that is defined on a whole Banach space, with values in a Banach space, is bounded exactly if its graph is closed.",
     "x_n -> x, T x_n -> y  =>  T x = y", "operator_norm"),
    (_F, "Riesz representation", "Each bounded functional on a Hilbert space is the inner product with exactly one vector, which has the same norm.",
     "f(x) = <y, x>,  |f| = |y|", "InnerProductSpace"),
    (_F, "projection", "In a Hilbert space, each closed convex set has exactly one point nearest to x. For a closed subspace, the difference is "
     "orthogonal to it.", "H = M + M^perp", "InnerProductSpace"),
    (_F, "Lax-Milgram", "A bounded and coercive form a on a Hilbert space gives each bounded functional f exactly one solution u.",
     "a(u, v) = f(v) for all v,  |u| <= |f| / c", "lax_milgram"),
    (_F, "Jordan-von Neumann", "A norm comes from an inner product exactly if it fits the parallelogram law.",
     "|x + y|^2 + |x - y|^2 = 2 |x|^2 + 2 |y|^2", "NormedSpace"),
    (_F, "Parseval", "For an orthonormal basis of a Hilbert space, the squares of the coefficients add up to the square of the norm.",
     "|x|^2 = sum |<e_n, x>|^2", "InnerProductSpace Frame"),
    (_F, "Banach fixed point", "A contraction of a complete metric space has exactly one fixed point, and each start leads to it.",
     "d(f x, f y) <= q d(x, y), q < 1  =>  f^n(x) -> x*", "fixed_point"),
    (_F, "Schauder fixed point", "A continuous map from a compact convex set in a Banach space to itself has a fixed point.",
     "f(K) in K  =>  f(x) = x for some x", "fixed_point"),
    (_F, "Banach-Alaoglu", "The closed unit ball of a dual space is compact in the weak* topology.",
     "{f : |f| <= 1} is weak* compact", "NormedSpace"),
    (_F, "Krein-Milman", "A compact convex set, in a locally convex Hausdorff space, is the closed convex hull of its extreme points.",
     "K = closure of conv(ext K)", "extreme_points"),
    (_F, "Kakutani", "A Banach space is reflexive exactly if its closed unit ball is compact in the weak topology.",
     "X = X**", "LebesgueSpace"),
    (_F, "Milman-Pettis", "A uniformly convex Banach space is reflexive.", "L^p is reflexive for 1 < p < inf", "LebesgueSpace"),
    (_F, "Riesz lemma", "A normed space whose closed unit ball is compact has finite dimension.",
     "dist(x, M) > 1 - e for some |x| = 1", "NormedSpace"),
    (_F, "duality of L^p", "For 1 < p < inf the dual of L^p is L^q, and on sigma-finite spaces the dual of L^1 is L^inf.",
     "1/p + 1/q = 1", "LebesgueSpace SequenceSpace"),
    (_F, "Arzela-Ascoli", "A set of continuous functions on a compact set has a compact closure exactly if it's bounded and equicontinuous.",
     "sup |f| < inf,  |f(x) - f(y)| < e for |x - y| < d", "ContinuousFunctions"),
    (_F, "Stone-Weierstrass", "An algebra of real continuous functions on a compact set that has the constants and tells points apart is dense. For complex functions, "
     "it must have the conjugates too.", "closure of A = C(K)", "ContinuousFunctions"),
    (_F, "Baire category", "In a complete metric space, countably many open dense sets have a dense intersection.",
     "U_n open and dense  =>  their intersection is dense", "ContinuousFunctions"),
    (_F, "Sobolev embedding", "If p*k is less than the dimension n, functions in W^(k, p) are in L^q for a larger q. If p*k is more than n, they are continuous.",
     "1/q = 1/p - k/n", "SobolevSpace"),
    (_F, "Rellich-Kondrachov", "On a bounded domain with a good boundary, W^(1, p) with p < n embeds compactly into L^q for each q below np/(n - p).",
     "H^1 -> L^2 is compact", "SobolevSpace"),
    (_F, "Riesz-Thorin", "An operator that is bounded from L^p0 to L^q0 and from L^p1 to L^q1 is bounded in between, and the logarithm of the norm is convex.",
     "M_t <= M_0^(1 - t) M_1^t", "norm_inequality"),
    (_F, "Moore-Aronszajn", "Each positive definite kernel belongs to exactly one Hilbert space of functions, where it gives the value at a point.",
     "f(x) = <k_x, f>", "ReproducingKernelSpace"),
    # -- Banach algebras --
    (_B, "spectrum not empty", "In a complex Banach algebra with 1, the spectrum of each element is compact and not empty.",
     "sp(x) in {|z| <= |x|}", "WienerFunction MatrixAlgebra"),
    (_B, "spectral radius formula", "The largest size in the spectrum is the limit of the roots of the norms of the powers. By Beurling and Gelfand.",
     "r(x) = lim |x^n|^(1/n) = inf |x^n|^(1/n)", "spectral_radius WienerFunction"),
    (_B, "Gelfand-Mazur", "A complex Banach algebra with 1 in which each element other than 0 has an inverse is the complex numbers.",
     "A = C", "MatrixAlgebra"),
    (_B, "Neumann series", "If x has a norm below 1, 1 - x has an inverse. So the elements with an inverse are an open set.",
     "(1 - x)^-1 = sum x^n", "neumann_series"),
    (_B, "Gelfand representation", "A commutative Banach algebra with 1 maps to the continuous functions on its characters. An element has an inverse exactly if its "
     "function is nowhere 0, and the kernel is the radical.", "x^(phi) = phi(x),  sp(x) = x^(characters)", "MatrixAlgebra WienerFunction"),
    (_B, "Wiener lemma", "If a function with an absolutely convergent Fourier series is nowhere 0, 1/f has such a series too.",
     "f(z) != 0 for |z| = 1  =>  1/f in A(T)", "WienerFunction"),
    (_B, "Gleason-Kahane-Zelazko", "A linear functional on a complex Banach algebra with 1 that takes 1 to 1 and isn't 0 at any element with an inverse is multiplicative.",
     "phi(x) in sp(x) for all x  =>  phi(x y) = phi(x) phi(y)", "MatrixAlgebra"),
    (_B, "holomorphic functional calculus", "A function that is analytic near the spectrum can be used on an element, with Cauchy's formula.",
     "f(x) = (1/(2 pi i)) contour int f(z) (z - x)^-1 dz", "functional_calculus riesz_projection"),
    (_B, "spectral mapping", "The spectrum of f(x) is what f makes of the spectrum of x.", "sp(f(x)) = f(sp(x))", "functional_calculus"),
    (_B, "Shilov idempotent", "In a commutative Banach algebra with 1, a set of characters that is open and closed belongs to an idempotent.",
     "p^2 = p,  p^ = 1 on E and 0 elsewhere", "riesz_projection"),
    # -- operator theory --
    (_O, "Hellinger-Toeplitz", "A symmetric operator that is defined on a whole Hilbert space is bounded.",
     "<x, T y> = <T x, y> for all x, y  =>  |T| < inf", "momentum_operator"),
    (_O, "polar decomposition", "Each bounded operator is a partial isometry times its size.", "T = U |T|,  |T| = (T* T)^(1/2)", "polar_decomposition"),
    (_O, "Schauder", "An operator between Banach spaces is compact exactly if its adjoint is.", "T compact  <=>  T* compact", "IntegralOperator"),
    (_O, "Fredholm alternative", "For a compact K, either 1 - K has an inverse, or K x = x has a solution other than 0. The null spaces of 1 - K and "
     "1 - K* have the same finite dimension.", "ind(1 - K) = 0", "IntegralOperator fredholm_index"),
    (_O, "Atkinson", "An operator is Fredholm exactly if it has an inverse up to compact operators.", "S T - 1 and T S - 1 are compact", "fredholm_index"),
    (_O, "index", "The Fredholm index of a product is the sum, and it doesn't change with small or compact changes.",
     "ind(S T) = ind S + ind T,  ind(T + K) = ind T", "fredholm_index"),
    (_O, "Gohberg-Krein", "A Toeplitz operator with a continuous symbol is Fredholm exactly if the symbol is nowhere 0 on the circle. The index is minus the winding number.",
     "ind T_a = -wind(a)", "toeplitz_operator"),
    (_O, "Coburn lemma", "A Toeplitz operator with a symbol other than 0, or its adjoint, is one to one. So one with a continuous symbol has an inverse exactly if it's "
     "Fredholm with index 0.", "ker T_a = 0 or ker T_a* = 0", "toeplitz_operator"),
    (_O, "Szego limit", "The determinants of finite Toeplitz matrices grow like a power, with a constant that the logarithm of the symbol gives.",
     "D_n ~ G^n E,  G = exp((log a)_0),  E = exp(sum k (log a)_k (log a)_-k)", "toeplitz_operator"),
    (_O, "Toeplitz-Hausdorff", "The numerical range of an operator is convex.", "W(T) = {<x, T x> : |x| = 1}", "numerical_range"),
    (_O, "Sz.-Nagy dilation", "Each contraction is a part of a unitary operator on a larger space, and so are all its powers.",
     "T^n = P U^n on H", "unitary_dilation"),
    (_O, "von Neumann inequality", "For a contraction, a polynomial of it is at most as large as the polynomial on the unit disc.",
     "|p(T)| <= max |p(z)| for |z| <= 1", "unitary_dilation"),
    (_O, "Wold decomposition", "Each isometry is the sum of a unitary operator and copies of the shift.", "V = U + S + S + ...", "shift_operator"),
    (_O, "Beurling", "The closed subspaces of the Hardy space that the shift keeps, other than 0, are an inner function times the space.",
     "M = f H^2,  |f| = 1 on the circle", "HardySpace shift_operator"),
    (_O, "von Neumann extension", "A symmetric operator has self-adjoint extensions exactly if its deficiency indices agree. There is one for each "
     "unitary map between the two spaces.", "n+ = n-", "deficiency_indices"),
    (_O, "Lidskii", "The trace of a trace class operator is the sum of its eigenvalues.", "tr T = sum <e_n, T e_n> = sum of eigenvalues", "IntegralOperator"),
    (_O, "Mercer", "A continuous positive kernel is the sum of its eigenvalues times products of eigenfunctions, uniformly.",
     "k(s, t) = sum l_n f_n(s) conj(f_n(t))", "IntegralOperator"),
    (_O, "Putnam-Fuglede", "If T commutes with a normal operator N, it commutes with N* too.", "T N = N T  =>  T N* = N* T", "commutant"),
    (_O, "Stone", "The strongly continuous groups of unitary operators are exp(i t A) for the self-adjoint A.", "U(t) = exp(i t A)", "translation_operator"),
    (_O, "Stone-von Neumann", "Up to a change of basis and copies, there is only one way to have position and momentum with Weyl's relation.",
     "exp(i s P) exp(i t Q) = exp(i s t) exp(i t Q) exp(i s P)", "translation_operator modulation_operator"),
    (_O, "Hille-Yosida", "A closed operator with a dense domain generates a semigroup of contractions exactly if its resolvents are small enough.",
     "|(l - A)^-1| <= 1/l for all l > 0", "resolvent_norm"),
    # -- C*-algebras --
    (_C, "C*-identity", "In a C*-algebra the norm comes from the algebra alone, so there is only one.", "|x* x| = |x|^2,  |x|^2 = r(x* x)", "operator_norm spectral_radius"),
    (_C, "commutative Gelfand-Naimark", "A commutative C*-algebra with 1 is the algebra of continuous functions on a compact Hausdorff space, the space of its characters.",
     "A = C(characters of A)", "MatrixAlgebra"),
    (_C, "Gelfand-Naimark", "Each C*-algebra is an algebra of bounded operators on a Hilbert space.", "A in B(H)", "GNSRepresentation"),
    (_C, "GNS construction", "Each state comes from a unit vector in a representation, which the vector generates. The representation is irreducible exactly if "
     "the state is pure.", "s(x) = <v, pi(x) v>", "GNSRepresentation State"),
    (_C, "continuous functional calculus", "A continuous function on the spectrum can be used on a normal element, and this keeps sums, products and norms.",
     "|f(x)| = max |f| on sp(x)", "spectral_decomposition functional_calculus"),
    (_C, "bicommutant", "For a *-algebra of operators with 1, the commutant of the commutant is its closure in the weak and in the strong operator topology. By von Neumann.",
     "A'' = weak closure of A", "CStarAlgebra commutant"),
    (_C, "Kaplansky density", "The unit ball of a *-algebra of operators is strongly dense in the unit ball of its strong closure.",
     "ball(A) is dense in ball(A'')", "CStarAlgebra"),
    (_C, "finite dimensional C*-algebras", "Each C*-algebra with finite dimension is a sum of matrix algebras.", "A = M_n1 + ... + M_nk", "CStarAlgebra GroupAlgebra"),
    (_C, "Stinespring", "A completely positive map is a representation on a larger space, seen from a part of it.", "f(x) = V* pi(x) V", "CompletelyPositiveMap"),
    (_C, "Choi", "A map from n x n matrices is completely positive exactly if one matrix is positive.", "sum E_ij (x) f(E_ij) >= 0", "choi_matrix"),
    (_C, "Kadison-Schwarz", "For a completely positive map with f(1) = 1 there is an inequality like that of Cauchy and Schwarz.",
     "f(x)* f(x) <= f(x* x)", "CompletelyPositiveMap"),
    (_C, "Cuntz", "The algebra of n isometries whose ranges add up to 1 is simple, and it's the same for each choice of them.",
     "S_i* S_j = d_ij,  sum S_i S_i* = 1", "CuntzAlgebra"),
    (_C, "Elliott", "AF algebras are classified by their ordered group K_0, with the classes of projections.", "K_0(A) = lim Z^r_n", "BratteliDiagram"),
    (_C, "Glimm", "UHF algebras are classified by their supernatural numbers.", "n = 2^a 3^b 5^c ...", "car_algebra"),
    (_C, "Bott periodicity", "K-theory repeats after two steps.", "K_(n + 2)(A) = K_n(A)", "RotationAlgebra"),
    (_C, "Tomita-Takesaki", "A faithful normal state of a von Neumann algebra gives a flow of automorphisms, for which it fits the condition of Kubo, Martin and Schwinger.",
     "s_t(x) = D^(i t) x D^(-i t),  J M J = M'", "State gibbs_state"),
    # -- spectral theory --
    (_S, "spectral theorem", "Each self-adjoint operator is an integral of numbers over projections, and looks like multiplication with a real function on some L^2.",
     "A = int x dE(x)", "spectral_decomposition multiplication_operator"),
    (_S, "Hilbert-Schmidt", "A compact self-adjoint operator has an orthonormal basis of eigenvectors, and its eigenvalues are real and can only pile up at 0.",
     "A x = sum l_n <e_n, x> e_n", "IntegralOperator"),
    (_S, "Riesz-Schauder", "Each number other than 0 in the spectrum of a compact operator is an eigenvalue with finite multiplicity.",
     "sp(K) - {0} = eigenvalues", "IntegralOperator"),
    (_S, "min-max", "The eigenvalues of a self-adjoint matrix, or below the essential spectrum, come from Rayleigh quotients. By Courant and Fischer.",
     "l_k = min over dim V = k of max over x in V of <x, A x> / <x, x>", "rayleigh_quotient"),
    (_S, "Weyl inequality", "The eigenvalues of Hermitian matrices move at most as far as the norm of the change.", "|l_k(A) - l_k(B)| <= |A - B|", "spectral_distance"),
    (_S, "Weyl essential spectrum", "A compact change doesn't change the essential spectrum of a self-adjoint operator.", "ess(A + K) = ess(A)",
     "JacobiOperator SchrodingerOperator"),
    (_S, "Weyl law", "The number of eigenvalues below a large energy is about the volume in phase space, divided by (2 pi)^n.",
     "N(E) ~ vol{(x, p) : p^2 + V(x) < E} / (2 pi)^n", "SturmLiouvilleOperator heat_trace"),
    (_S, "Kato-Rellich", "If B is symmetric and small next to a self-adjoint A, A + B is self-adjoint on the same domain.",
     "|B x| <= a |A x| + b |x|, a < 1", "SchrodingerOperator"),
    (_S, "Gershgorin", "Each eigenvalue is in a disc around a number on the diagonal, whose radius is the sum of the sizes of the others in the row.",
     "|l - a_ii| <= sum over j != i of |a_ij|", "gershgorin_disks"),
    (_S, "Bauer-Fike", "If A = V D V^-1, the eigenvalues of A + E are near those of A.", "min |l - m| <= |V| |V^-1| |E|", "pseudospectrum"),
    (_S, "Favard", "Numbers a_n > 0 and real b_n always belong to the orthogonal polynomials of some measure.",
     "x p_n = a_n p_(n+1) + b_n p_n + a_(n-1) p_(n-1)", "JacobiOperator orthogonal_polynomials"),
    (_S, "Stieltjes inversion", "The boundary values of the transform of a measure give the density back.", "m'(x) = lim Im F(x + i e) / pi", "stieltjes_inversion"),
    (_S, "Floquet", "An equation with periodic coefficients has solutions that are periodic up to a factor. The spectrum on the line is where the factor has size 1.",
     "u(x + T) = exp(i k T) u(x)", "hill_bands band_spectrum"),
    (_S, "Sturm oscillation", "The eigenfunction number n of a regular Sturm-Liouville problem is 0 at exactly n - 1 places inside of the interval.",
     "l_1 < l_2 < l_3 < ... -> inf", "SturmLiouvilleOperator"),
    (_S, "Gelfand-Yaglom", "The ratio of the determinants of two differential operators comes from one solution of each equation.",
     "det(-d^2 + q) / det(-d^2) = u(b) / (b - a)", "functional_determinant"),
    (_S, "RAGE", "States in the continuous spectrum leave each bounded region, in the mean over time. By Ruelle, Amrein, Georgescu and Enss.",
     "(1/T) int_0^T |K exp(-i t H) x|^2 dt -> 0 for compact K", "SchrodingerOperator"),
]

# What a usual proof of each rests on, among these theorems. Others can have a proof without any of them, or with some that aren't here.
_USES = {
    "Caratheodory extension": ["Dynkin pi-lambda"],
    "dominated convergence": ["Fatou lemma"],
    "Fatou lemma": ["monotone convergence"],
    "Fubini-Tonelli": ["Dynkin pi-lambda", "monotone convergence"],
    "Radon-Nikodym": ["Hahn decomposition", "monotone convergence"],
    "Lebesgue decomposition": ["Radon-Nikodym"],
    "Jordan decomposition": ["Hahn decomposition"],
    "Lusin": ["Egorov"],
    "Riesz-Fischer": ["monotone convergence", "dominated convergence"],
    "Lebesgue differentiation": ["Hardy-Littlewood maximal"],
    "Riesz-Markov-Kakutani": ["Caratheodory extension"],
    "change of variables": ["monotone convergence"],
    "layer cake": ["Fubini-Tonelli"],
    "Hutchinson": ["Banach fixed point"],
    "Hahn-Banach separation": ["Hahn-Banach"],
    "uniform boundedness": ["Baire category"],
    "open mapping": ["Baire category"],
    "bounded inverse": ["open mapping"],
    "closed graph": ["bounded inverse"],
    "Riesz representation": ["projection"],
    "Lax-Milgram": ["Riesz representation"],
    "Krein-Milman": ["Hahn-Banach separation"],
    "Kakutani": ["Banach-Alaoglu", "Hahn-Banach separation"],
    "duality of L^p": ["Radon-Nikodym"],
    "Rellich-Kondrachov": ["Sobolev embedding", "Arzela-Ascoli"],
    "spectrum not empty": ["Neumann series", "Hahn-Banach"],
    "spectral radius formula": ["Neumann series", "uniform boundedness"],
    "Gelfand-Mazur": ["spectrum not empty"],
    "Gelfand representation": ["Gelfand-Mazur"],
    "Wiener lemma": ["Gelfand representation"],
    "holomorphic functional calculus": ["Neumann series"],
    "spectral mapping": ["holomorphic functional calculus"],
    "Shilov idempotent": ["Gelfand representation", "holomorphic functional calculus"],
    "Hellinger-Toeplitz": ["closed graph"],
    "polar decomposition": ["continuous functional calculus"],
    "Schauder": ["Arzela-Ascoli"],
    "Fredholm alternative": ["Riesz lemma"],
    "Atkinson": ["bounded inverse"],
    "index": ["Atkinson"],
    "Gohberg-Krein": ["Atkinson", "index"],
    "von Neumann inequality": ["Sz.-Nagy dilation"],
    "Beurling": ["Wold decomposition"],
    "Stone": ["spectral theorem"],
    "Mercer": ["Hilbert-Schmidt"],
    "C*-identity": ["spectral radius formula"],
    "commutative Gelfand-Naimark": ["Gelfand representation", "Stone-Weierstrass"],
    "Gelfand-Naimark": ["GNS construction", "Hahn-Banach"],
    "continuous functional calculus": ["commutative Gelfand-Naimark"],
    "Kaplansky density": ["continuous functional calculus"],
    "Kadison-Schwarz": ["Stinespring"],
    "spectral theorem": ["commutative Gelfand-Naimark", "Riesz-Markov-Kakutani"],
    "Riesz-Schauder": ["Fredholm alternative"],
    "Weyl inequality": ["min-max"],
    "Weyl law": ["min-max"],
    "Kato-Rellich": ["Neumann series"],
    "RAGE": ["spectral theorem"],
}


class AnalysisTheorem:
    """A theorem in words, as analysis_theorem() gives it.

    Parameters
    ----------
    name, topic, statement, formula : str
        What it's called, where it belongs, what it says, and the formula.
    functions : tuple of str
        The names in ashmath that go with it.
    uses : tuple of str, optional
        The names of other theorems that a usual proof of it rests on, among those that ashmath knows.

    See Also
    --------
    analysis_theorem : Finds one.
    knowledge_graph : How all of them hang together, with everything else.

    Examples
    --------
    >>> t = analysis_theorem("Neumann series")
    >>> t.formula, t.functions
    ('(1 - x)^-1 = sum x^n', ('neumann_series',))
    >>> analysis_theorem("closed graph").uses
    ('bounded inverse',)
    """

    def __init__(self, name, topic, statement, formula, functions, uses=()):
        self.name, self.topic, self.statement, self.formula, self.functions = name, topic, statement, formula, functions
        self.uses = tuple(uses)

    def __repr__(self):
        return f"<theorem: {self.name}>"

    def __str__(self):
        name = self.name[0].upper() + self.name[1:]
        return (f"{name} ({self.topic}). {self.statement}\n    {self.formula}\nIn ashmath: {', '.join(self.functions)}"
                + (f"\nA usual proof uses: {', '.join(self.uses)}" if self.uses else ""))


_ALL = [AnalysisTheorem(name, topic, statement, formula, tuple(names.split()), _USES.get(name, ()))
        for topic, name, statement, formula, names in _THEOREMS]


def analysis_theorem(name):
    """A theorem of analysis in words, with its formula and what there is for it in ashmath.

    Parameters
    ----------
    name : str
        The name, or a part of it that only one theorem has. Capital letters don't count.

    Returns
    -------
    AnalysisTheorem
        It has ``.name``, ``.topic``, ``.statement``, ``.formula``, ``.functions`` and ``.uses``. print shows all of them.

    Raises
    ------
    ValueError
        If there is no such theorem, or more than one.

    See Also
    --------
    analysis_theorems : All names.
    norm_inequality : Inequalities, with their two sides worked out.
    zfc_axiom : The axioms of set theory.

    Examples
    --------
    >>> print(analysis_theorem("Gelfand-Mazur"))
    Gelfand-Mazur (Banach algebras). A complex Banach algebra with 1 in which each element other than 0 has an inverse is the complex numbers.
        A = C
    In ashmath: MatrixAlgebra
    A usual proof uses: spectrum not empty
    """
    wanted = str(name).strip().lower()
    exact = [t for t in _ALL if t.name.lower() == wanted]
    found = exact or [t for t in _ALL if wanted and wanted in t.name.lower()]
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError(f"more than one theorem fits: {', '.join(t.name for t in found)}")
    close = get_close_matches(wanted, [t.name.lower() for t in _ALL], 3, 0.5)
    raise ValueError(f"there is no theorem {name!r}." + (f" Did you mean {' or '.join(close)}?" if close else " analysis_theorems() has all names"))


def analysis_theorems(topic=None):
    """The names of all theorems that analysis_theorem() knows.

    Parameters
    ----------
    topic : str, optional
        "measure theory", "functional analysis", "Banach algebras", "operator theory", "C*-algebras" or "spectral theory". All
        if you leave it out.

    Returns
    -------
    list of str
        The names.

    Raises
    ------
    ValueError
        If there is no such topic.

    See Also
    --------
    analysis_theorem : One of them.

    Examples
    --------
    >>> analysis_theorems("Banach algebras")[:3]
    ['spectrum not empty', 'spectral radius formula', 'Gelfand-Mazur']
    >>> len(analysis_theorems()) > 90
    True
    """
    topics = [_M, _F, _B, _O, _C, _S]
    if topic is not None and str(topic).lower() not in [t.lower() for t in topics]:
        raise ValueError(f"the topics are {', '.join(topics)}")
    return [t.name for t in _ALL if topic is None or t.topic.lower() == str(topic).lower()]
