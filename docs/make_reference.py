"""Writes the reference pages, one for each public name, from ashmath itself.

Nothing here lists the functions: a new one gets its page as soon as it is in
__all__. The subjects are ashmath's folders and the headings are its files.
"""

import ast
import inspect
import os
import re
import shutil
import sys

import ashmath
from ashmath.constants.physical import PhysicalConstant
from ashmath.physics.equations import _TOPICS

SUBJECTS = ["core", "number_theory", "linear_algebra", "calculus", "special",
            "large_numbers", "ordinal_theory", "surreal_numbers",
            "differential_equations", "variations", "statistics", "probability_theory", "fitting", "transforms",
            "tensors", "geometry", "abstract_algebra", "topology", "logic", "graph_theory", "automata_theory", "computability_theory", "proof_system", "nonclassical_logic", "type_theory", "higher_order_logic", "interactive_proofs", "formal_mathematics", "formal_verification", "knowledge", "conjectures", "measure_theory", "functional_analysis",
            "operator_theory", "spectral_theory", "operator_algebras", "fourier_analysis", "distribution_theory", "numerical_algebra", "automatic_differentiation", "fast_algorithms", "discrete_mathematics", "asymptotic_analysis", "integral_equations", "matrix_groups", "lie_theory", "grassmann_algebra", "clifford_algebra", "representation_theory", "commutative_algebra", "optimization_theory", "dynamical_systems", "approximation_theory", "stochastic_processes", "stochastic_calculus", "monte_carlo", "summability_theory", "integro_differential_equations", "stochastic_differential_equations", "delay_differential_equations", "functional_differential_equations", "numerical_pdes", "differential_algebraic_equations", "symplectic_geometry", "enumerative_combinatorics", "clifford_theory", "high_precision", "quantum_mechanics", "atomic_physics", "molecular_physics", "spectroscopy", "molecular_quantum_chemistry", "chemical_physics", "nuclear_physics", "nuclear_structure", "solid_state_physics", "band_theory", "phonon_theory", "condensed_matter", "many_body", "physics", "error_propagation", "data_tables", "scientists_toolbox", "relativity", "plotting", "simulations", "parallel_computing", "distributed_mathematics", "constants"]

# Where the name of a folder or file doesn't make a good heading.
TITLES = {"core": "Numbers and basics", "special": "Special functions",
          "variations": "Calculus of variations", "tensors": "Tensors and curvature",
          "num": "Num", "bvp": "Boundary value problems", "fft": "The FFT",
          "ode": "Ordinary differential equations", "fde": "Fractional differential equations",
          "fractional": "Fractional calculus", "mittag": "The Mittag-Leffler function", "pde": "Partial differential equations",
          "eigen": "Eigenvalues", "forms": "Hermitian and sesquilinear forms", "linear_maps": "Linear maps",
          "complex_structures": "Complex structures and antilinear maps",
          "probability_theory": "Probability", "joint": "Joint distributions", "bayesian": "Bayes",
          "hypothesis": "Hypothesis tests", "rank_tests": "Tests for data of any shape", "functions": "Elementary functions",
          "lambert_agm": "Lambert W and the AGM", "pade": "Padé approximants",
          "gamma_family": "Gamma and beta", "zeta_family": "Zeta and its relatives",
          "euler_lagrange": "Euler-Lagrange equations", "galois": "Galois groups",
          "cayley_dickson": "Quaternions, octonions and so on", "young": "Young tableaux",
          "hypergeometric": "Hypergeometric functions", "bessel": "Bessel functions",
          "elliptic": "Elliptic integrals and functions",
          "theta_modular": "Theta functions and modular forms",
          "q_functions": "q-series", "q_identities": "Identities of q-series",
          "orthogonal": "Orthogonal polynomials",
          "euclidean": "Euclidean and analytic geometry", "conics": "Conics and quadrics",
          "affine": "Affine geometry", "projective": "Projective geometry",
          "geodesics": "Non-Euclidean geometry", "metric_spaces": "Metric geometry",
          "large_number": "LargeNumber", "ordinals": "Ordinals", "ordinal_theory": "Ordinals and cardinals", "hierarchies": "Slow, fast and faster functions",
          "goodstein": "Goodstein's sequences", "hydras": "The Hydra", "surreal_numbers": "Surreal numbers", "surreals": "Surreal",
          "automata_theory": "Automata and languages", "finite": "Finite automata", "regular": "Regular expressions",
          "pushdown": "Pushdown automata", "cellular": "Cellular automata",
          "computability_theory": "Computability", "turing": "Turing machines", "lambda_calculus": "Lambda calculus",
          "several_tapes": "Several tapes, and oracles", "branching_machines": "Guesses and chance", "quantum_machines": "Quantum machines",
          "lambda_mu": "Jumps and proofs by contradiction", "pi_calculus": "Programs that talk to each other",
          "recursive": "Recursive functions", "registers": "Register machines and fractions", "numbering": "Numbers for lists",
          "correspondence": "Post's puzzle",
          "converting": "From one notation to another",
          "logic": "Logic and sets", "sets": "Finite sets", "first_order": "For all and there exists", "structures": "Structures", "models": "Finding structures",
          "dense_orders": "An endless order", "set_theory": "The axioms of set theory", "orders": "Partial orders", "solver": "The SAT solver", "conditions": "Conditions about numbers", "propositions": "Statements",
          "sigma_algebras": "Sigma-algebras", "finite_measures": "Measures on finitely many points", "lebesgue": "Lebesgue's integral",
          "analytic_spaces": "Spaces of analytic functions", "finite_dimensions": "Hahn-Banach and convex sets",
          "solving": "Fixed points, Lax-Milgram and frames", "theorems": "Theorems",
          "finite_operators": "Matrices as operators", "sequence_operators": "Shifts and Toeplitz operators",
          "function_operators": "Operators on functions", "differential_operators": "Sturm-Liouville and Schrödinger operators",
          "matrices": "Spectra of matrices", "jacobi_operators": "Jacobi operators and orthogonal polynomials", "bands": "Bands and determinants",
          "operator_algebras": "Banach algebras and C*-algebras", "cstar_algebras": "C*-algebras, states and positive maps",
          "banach_algebras": "Banach algebras", "universal_algebras": "Cuntz, rotation and AF algebras",
          "fourier_analysis": "Fourier analysis", "lists": "Grids, cosines, signs and exact transforms", "signals": "Spectra and filters",
          "sums": "Kernels and Poisson summation", "generalized_functions": "Spikes and steps",
          "groups_and_spheres": "Groups and spheres",
          "smoothness": "Test functions", "fundamental": "Solving equations with a spike",
          "sparse": "Sparse matrices", "iterative": "Step by step", "large_eigenvalues": "A few eigenvalues", "errors": "How far off an answer is",
          "counting": "Counting", "arrangements": "Orders and pairs",
          "quantities": "Numbers with units", "equations": "Equations",
          "lagrangian": "Lagrangian mechanics", "hamiltonian": "Hamiltonian mechanics",
          "rigid_body": "Rigid bodies", "many_bodies": "Three and more bodies",
          "electromagnetism": "Electromagnetism and Maxwell's equations", "sources": "Fields of charges, wires and waves",
          "simulation": "Light in different materials", "glasses": "Glasses and crystals",
          "potentials": "Thermodynamic potentials", "engines": "Engines", "quantum_gases": "Quantum gases",
          "ising": "The Ising model", "solids": "Heat capacity of solids",
          "potential_flow": "Flows without friction", "viscous_flow": "Flows with friction",
          "stresses": "Stress, strain and materials",
          "deformations": "Large deformations and rubber", "gas_flows": "The atmosphere and fast gases",
          "wings": "Airfoils and wings", "plasmas": "Plasmas and fusion", "mhd": "Magnetohydrodynamics",
          "quantum": "Quantum physics", "nuclear": "Nuclei",
          "geometric_units": "Units where c = G = 1", "four_vectors": "Four-vectors and particles",
          "lorentz": "Lorentz transformations", "motion": "Clocks and rockets", "spacetime": "Spacetimes",
          "ready_made": "Ready-made spacetimes", "field_equations": "Matter and Einstein's field equations",
          "black_holes": "Black holes", "stars": "Neutron stars", "cosmology": "The expanding universe",
          "gravitational_waves": "Gravitational waves",
          "engine": "What all simulations can do", "forces": "Your own forces", "spinning": "Spinning bodies", "gases": "Gases and entropy",
          "flow": "Wind and smoke", "water": "Waves on water", "splashing": "Splashing water",
          "light": "Waves of light", "charges": "Charges in fields", "magnets": "Magnets", "circuits": "Circuits",
          "breaking": "Solids that bend and break", "cloth": "Cloth", "near_light": "Near the speed of light", "atoms": "Atoms, crystals and melting",
          "custom": "Your own equations",
          "proof_system": "Proofs from axioms", "theories": "Theories and theorems", "script": "What goes wrong", "rewriting": "Rules that make terms simpler",
          "nonclassical_logic": "Other logics", "modal": "What must be", "kripke": "Worlds and arrows", "intuitionistic": "What has a proof",
          "many_valued": "More than two values", "linear": "What is used up",
          "paraconsistent": "Contradictions", "proof_trees": "Proofs as trees", "relevant": "Reasons that matter",
          "type_theory": "Type theory", "programs": "Types that are found", "theory": "Types that depend on values", "values": "What went wrong",
          "system_f": "Types as inputs",
          "higher_order_logic": "Higher-order logic", "higher_order_logic.terms": "Terms with types", "higher_order_logic.theory": "Proofs",
          "unification": "What makes two terms the same",
          "interactive_proofs": "Interactive proofs", "proof": "Proofs in steps",
          "formal_mathematics": "Library of theorems", "library": "The library", "reading": "What goes wrong in a text",
          "formal_verification": "Formal verification", "temporal": "Statements about time", "transition_systems": "Systems with states", "formal_verification.programs": "Programs",
          "verifying": "What was proven", "logic.arithmetic": "Arithmetic with + and <",
          "knowledge": "What is known", "graph": "Knowledge graphs", "everything": "What ashmath knows",
          "conjectures": "Guessing theorems", "conjecture": "What a guess is", "laws": "Laws of a theory", "bounds": "Bounds and rules", "recurrences": "Formulas for sequences",
          "expansions": "Series for large x", "large_integrals": "Integrals and sums with a large number", "perturbation": "Equations with a small number",
          "semiclassical": "The WKB method", "thin_layers": "Boundary layers",
          "integral_equations": "Integral equations and Green's functions", "kernels": "Kernels", "fredholm": "Fixed limits", "volterra": "Limits that move",
          "green": "Green's functions with formulas", "images": "Mirror images", "table": "A table of Green's functions",
          "matrix_groups": "Matrix groups", "classical": "The classical groups", "splitting": "Products of simpler matrices", "double_covers": "Rotations as 2 x 2 matrices",
          "lie_theory": "Lie theory", "weight_representations": "Representations as matrices", "exponentials": "Exponentials", "kinds": "Kinds of Lie algebras",
          "branching": "Smaller Lie algebras inside", "coxeter_planes": "Pictures of roots",
          "grassmann_algebra": "Grassmann algebra", "anticommuting": "Numbers that anticommute", "gaussians": "Integrals, Pfaffians and electrons", "supermatrices": "Supermatrices",
          "clifford_algebra": "Clifford algebra and spinors", "geometric_numbers": "Products of vectors", "gamma_matrices": "Gamma matrices", "spinors": "Spinors",
          "representation_theory": "Representation theory", "representations": "Representations", "irreducible": "Irreducible representations", "symmetric_groups": "Permutations and Young diagrams",
          "angular_momentum": "Adding spins",
          "commutative_algebra": "Commutative algebra", "modules": "Modules and relations", "resolutions": "Resolutions", "hilbert": "Hilbert series", "localization": "Rings of fractions",
          "optimization_theory": "Optimization theory", "optimality": "Conditions for a minimum", "quadratic_programs": "Quadratic programs", "convex": "Convex functions", "semidefinite": "Semidefinite programs", "descent": "Ways downhill",
          "dynamical_systems": "Dynamical systems", "resting_points": "Fixed points", "continuous": "Differential equations in the long run", "maps": "Maps that are repeated",
          "changes": "Bifurcations", "letters": "Systems made of letters", "attractor_dimensions": "Dimensions of attractors",
          "approximation_theory": "Approximation theory", "best": "The smallest error", "chebyshev_series": "Chebyshev series", "rational": "Fractions with the degree they need",
          "least_squares": "Small errors on average", "pieces": "B-splines and given slopes",
          "stochastic_processes": "Stochastic processes", "markov_chains": "Markov chains", "jump_processes": "Jumps at any time", "branching_processes": "Families", "integer_walks": "Random walks",
          "arrivals": "Arrivals", "queueing": "Queues", "gaussian_processes": "Brownian motion and random curves", "hidden_chains": "Hidden Markov models",
          "stochastic_calculus": "Itô calculus", "ito_processes": "Stochastic differential equations", "ito_integrals": "Itô integrals", "option_prices": "Prices of options",
          "monte_carlo": "Monte Carlo methods", "averages": "Integrals and averages", "even_points": "Points that are spread evenly", "walking_samples": "Points from a density", "searching": "Searching and following",
          "summability_theory": "Sums of divergent series", "assigned_sums": "The sum by each method", "methods": "Methods as matrices", "reports": "All methods at once",
          "integro_differential_equations": "Integro-differential equations", "solutions": "Equations that remember their past",
          "stochastic_differential_equations": "Stochastic differential equations", "stochastic_differential_equations.solving": "Paths with a small error", "noises": "The noise", "jumps": "Jumps", "fitting_data": "Equations from data",
          "delay_differential_equations": "Delay differential equations", "delay_differential_equations.solving": "Solving them", "by_hand": "Formulas, piece by piece", "stability": "Does it die out?",
          "functional_differential_equations": "Functional differential equations", "functional_differential_equations.solving": "The past and the future", "pantographs": "The pantograph equation",
          "numerical_pdes": "Numerical methods for partial differential equations", "triangles": "Grids of triangles", "finite_elements": "Finite elements", "numerical_pdes.motions": "Heat and waves on triangles",
          "numerical_pdes.laws": "Conservation laws and shocks", "volumes": "Finite volumes", "riemann": "Where two states meet", "schemes": "Finite difference schemes",
          "differential_algebraic_equations": "Differential-algebraic equations", "differential_algebraic_equations.systems": "What is hidden in them", "differential_algebraic_equations.solving": "Solutions",
          "differential_algebraic_equations.linear": "Linear systems", "differential_algebraic_equations.partial": "On a grid",
          "symplectic_geometry": "Symplectic geometry", "manifolds": "Forms that change from place to place", "integrators": "Motions for a very long time", "toric": "Polytopes",
          "enumerative_combinatorics": "Enumerative combinatorics", "classes": "Things made of smaller things", "symmetry": "The same up to symmetry", "permutation_statistics": "Permutations and patterns",
          "clifford_theory": "Clifford theory", "clifford_theory.splitting": "Over a normal subgroup", "sources": "Characters from smaller groups",
          "high_precision": "High-precision mathematics", "high_precision.relations": "What a number could be", "lattices": "Short vectors", "high_precision.sums": "Very many digits", "sure_digits": "Proven digits",
          "quantum_mechanics": "Quantum mechanics", "quantum_mechanics.states": "States and measurements", "quantum_mechanics.waves": "Wave functions", "quantum_mechanics.systems": "Boxes, springs and hydrogen",
          "quantum_mechanics.potentials": "Any potential, and scattering", "barriers": "Walls and wells", "quantum_mechanics.perturbation": "Small changes", "identical": "Equal particles",
          "pauli": "Spin in a magnetic field", "berry": "Berry's phase", "path_integrals": "Sums over all paths",
          "atomic_physics": "Atomic physics", "atoms": "Atoms and terms", "fine_structure": "Fine and hyperfine structure", "atomic_physics.fields": "Atoms in fields",
          "hartree_fock": "Hartree and Fock",
          "molecular_physics": "Molecular physics", "molecular_physics.molecules": "Shapes, symmetry and vibrations", "rotation": "Rotation", "diatomic": "Two atoms",
          "orbitals": "Electrons in molecules",
          "spectroscopy": "Atomic and molecular spectroscopy", "spectroscopy.shapes": "Lines and their shapes", "atomic_lines": "Lines of atoms",
          "spectroscopy.molecules": "Lines of molecules",
          "molecular_quantum_chemistry": "Molecular quantum chemistry", "basis_sets": "Basis sets", "molecular_quantum_chemistry.hartree_fock": "Hartree and Fock for molecules",
          "density_functional": "Density functionals", "correlation": "Electrons that avoid each other",
          "chemical_physics": "Chemical physics", "rates": "Rates and tunneling", "networks": "Many reactions at once", "gases": "Gases and transition states",
          "chemical_physics.surfaces": "Potential surfaces",
          "nuclear_physics": "Nuclear physics", "nuclides": "Nuclides and their masses", "decays": "Radioactive decay", "reactions": "Reactions and cross sections",
          "nuclear_structure": "Nuclear structure theory", "nuclear_structure.shells": "The shell model", "deformed": "Nuclei that aren't round", "pairing": "Pairs",
          "interacting": "Forces between the outer particles", "collective": "Nuclei that turn and swing",
          "solid_state_physics": "Solid-state physics", "solid_state_physics.lattices": "Lattices and their cells", "crystals": "Crystals and diffraction", "electrons": "Free electrons in metals", "zones": "Waves in the Brillouin zone",
          "band_theory": "Band theory", "band_theory.structures": "Any bands", "tight_binding": "Electrons that jump", "plane_waves": "Nearly free electrons and barriers",
          "phonon_theory": "Phonon theory", "phonon_theory.vibrations": "Vibrations of a lattice",
          "condensed_matter": "Condensed matter physics", "semiconductors": "Semiconductors and diodes", "transport": "Currents from bands", "screening": "Screening and plasmons",
          "condensed_matter.hall": "The quantum Hall effect",
          "many_body": "Quantum many-body theory", "ladder": "Creators and annihilators", "many_body.green": "Green's functions of many particles", "exact": "All states of a few particles",
          "many_body.models": "Hubbard's model and spins", "gaussian": "Without forces, and mean fields", "bethe": "Bethe's solutions",
          "parallel_computing": "Several cores and graphics cards", "devices": "Processors and graphics cards", "arrays": "Long lists of floats", "many_cores": "Your functions on all cores",
          "automatic_differentiation": "Automatic differentiation", "backwards": "All slopes at once", "forwards": "One direction at a time", "automatic_differentiation.patterns": "Slopes that are mostly 0", "own_rules": "Your own rules",
          "motions": "Through differential equations",
          "distributed_mathematics": "Parallel and distributed mathematics", "speedups": "Laws of speedup", "tasks": "Tasks and plans", "combining": "Your own work on all cores",
          "clusters": "Simulated clusters", "cluster_algebra": "Matrices on a cluster", "distributed_mathematics.splitting": "Equations in parts", "slices_of_time": "Time in parts", "agreement": "Averages in networks",
          "fast_algorithms": "Fast and structured algorithms", "multigrid": "Multigrid", "multipole": "The fast multipole method", "low_rank": "Matrices of low rank", "hierarchical": "Hierarchical matrices",
          "tensor_trains": "Tensor trains", "toeplitz": "Toeplitz and circulant matrices", "uneven_fourier": "Fourier sums at any points",
          "error_propagation": "Measurements and error propagation", "measurement": "Numbers with an uncertainty", "together": "Several measurements", "propagating": "Any function",
          "data_tables": "Data tables and files", "columns": "Columns", "tables": "Tables", "files": "CSV and JSON",
          "scientists_toolbox": "Scientist's toolbox", "fit_reports": "Fits with a full report", "designs": "Which experiments to do", "effects": "What the results say", "scientists_toolbox.planning": "How many measurements",
          "latex": "LaTeX", "notebooks": "Notebooks",
          "graphs": "Graphs", "directed": "Directed graphs",
          "mathematical": "Mathematical constants", "physical": "Physical constants"}

# Objects that are neither functions nor classes: their file, and what they are.
OBJECTS = {"I": ("ashmath.core.num", "The imaginary unit, the square root of -1."),
           "inf": ("ashmath.core.functions", "Infinity, for limits, integrals and sums. "
                   "-inf and I*inf work too."),
           "omega": ("ashmath.ordinal_theory.ordinals", "The first ordinal after all whole numbers."),
           "ZZ": ("ashmath.abstract_algebra.rings", "The ring of whole numbers."),
           "QQ": ("ashmath.abstract_algebra.rings", "The field of fractions of whole numbers.")}


# ---------------------------------------------------------------------------
# Docstrings
# ---------------------------------------------------------------------------

def escaped(text):
    """Ordinary text with the characters that mean something in reST made harmless.
    `code` in backticks stays code."""
    parts = re.split(r"`+([^`\n]+)`+", text)
    parts[::2] = [re.sub(r"([\\*|`]|_(?!\w))", r"\\\1", part) for part in parts[::2]]
    parts[1::2] = [f"``{code}``" for code in parts[1::2]]
    return "".join(parts)


def has_sections(lines):
    """Is this docstring in numpydoc's layout, with underlined headings?"""
    return any(re.fullmatch(r"-{3,}", line.strip()) and before.strip()
               for before, line in zip(lines, lines[1:]))


def as_written():
    """{docstring as Python gives it: its lines, indented as in the file}.

    Python takes away the indent that all lines after the first one share. If those are all
    code, nothing in the docstring itself shows it anymore."""
    found = {}
    for folder, _, files in os.walk(os.path.dirname(ashmath.__file__)):
        for file in files:
            if not file.endswith(".py"):
                continue
            with open(os.path.join(folder, file), encoding="utf-8") as source:
                tree = ast.parse(source.read())
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    continue
                text = ast.get_docstring(node, clean=False)
                if text:
                    first, *rest = text.expandtabs().split("\n")
                    indent = node.body[0].col_offset
                    found[inspect.cleandoc(text)] = [first.strip()] + [
                        line[min(indent, len(line) - len(line.lstrip())):].rstrip()
                        for line in rest]
    return found


AS_WRITTEN = as_written()


def without_slash(app, what, name, obj, options, inputs, returns):
    """Methods in C++ show a / after inputs that can't be given by name: root(object, /)."""
    if inputs and inspect.ismethoddescriptor(obj):
        return re.sub(r"(, )?/(, )?", "", inputs), returns
    return None


def plain_to_rst(app, what, name, obj, options, lines):
    """Turn a plain docstring into reST: what is indented is code, the rest is text.
    Docstrings with sections are reST already."""
    if has_sections(lines):
        return
    result, in_code = [], False
    for line in AS_WRITTEN.get("\n".join(lines).strip(), lines):
        if not line.strip():
            result.append("")
        elif line.startswith("    "):
            if not in_code:
                result += ["", ".. code-block:: python", "   :force:", ""]
                in_code = True
            result.append(line)
        else:
            if in_code:
                result.append("")
                in_code = False
            result.append(escaped(line))
    lines[:] = result


def summary(obj):
    """The first sentence of the docstring."""
    text = inspect.getdoc(obj) or ""
    lines = []
    for line in AS_WRITTEN.get(text, text.split("\n")):
        if not line or line.startswith("    "):
            break
        lines.append(line)
    text = " ".join(lines)
    return escaped(re.split(r"(?<=[.?!])\s+(?=[A-Z])", text)[0])


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def title(name):
    return TITLES.get(".".join(name.split(".")[-2:])) or TITLES.get(name.split(".")[-1]) or name.split(".")[-1].replace("_", " ").capitalize()


def heading(text, line="="):
    return f"{text}\n{line * len(text)}\n\n"


def table(rows, widths, header=None):
    """A list-table. Each cell is one or more lines of reST."""
    out = f".. list-table::\n   :widths: {widths}\n   :width: 100%\n"
    if header:
        out += "   :header-rows: 1\n"
        rows = [header] + rows
    out += "\n"
    for row in rows:
        for i, cell in enumerate(row):
            out += ("   * - " if i == 0 else "     - ") + cell.replace("\n", "\n       ") + "\n"
    return out + "\n"


def file_names():
    """The page of each name. Some differ only in capitals, like curve and Curve, which
    Windows and macOS would take for the same file, so the class gets _class."""
    small = {name for name in ashmath.__all__ if name == name.lower()}
    return {name: name + "_class" if name not in small and name.lower() in small else name
            for name in ashmath.__all__}


def name_page(name):
    """The page of one function, class or object."""
    obj = getattr(ashmath, name)
    page = heading(name.replace("_", r"\_")) + ".. currentmodule:: ashmath\n\n"
    if name in OBJECTS:
        return page + f".. py:data:: {name}\n\n   {escaped(OBJECTS[name][1])}\n"
    if inspect.isclass(obj):
        return page + (f".. autoclass:: {name}\n   :members:\n   :undoc-members:\n"
                       "   :inherited-members:\n")
    return page + f".. autofunction:: {name}\n"


def physical_table(names):
    """All physical constants in one table, each of which can be linked to."""
    rows = []
    for name in names:
        c = getattr(ashmath, name)
        error = "exactly" if c.is_exact else f"± {c.uncertainty():.2}"
        rows.append([f".. py:data:: {name}\n   :no-contents-entry:", escaped(c.about),
                     f"{escaped(f'{c():.12}')}\n\n{error}"])
    return table(rows, "36 34 30", ["Name", "What it is", "Value"])


def equations_page():
    """All equations of physics, by topic."""
    page = heading("All equations of physics")
    page += ("Get one with ``physics_equation(\"kinetic energy\")``, and leave out any letter to work it out. "
             ":doc:`The guide <../guide/physics>` shows how.\n\n")
    for topic in _TOPICS:
        page += heading(title(topic), "-")
        rows = []
        for e in ashmath.physics_equations(topic=topic):
            letters = "; ".join(f"``{n}`` " + (f"{about.strip()}" + (f" ({unit})" if unit else ""))
                                for n, (unit, _, about) in
                                ((n, text.partition(":") if ":" in text else ("", "", text))
                                 for n, text in e.letters.items()))
            rows.append([e.name.replace("_", " "), f"``{e.formula}``\n\n{escaped(e.about)}", letters or "\\"])
        page += table(rows, "22 43 35", ["Name", "Equation", "Letters"])
    return page


def subject_page(subject, pages):
    """The page of one folder: its files as headings, and a table of names for each."""
    package = getattr(ashmath, subject)
    files = {}
    for name in package.__all__:
        obj = getattr(ashmath, name)
        module = OBJECTS[name][0] if name in OBJECTS else obj.__module__
        files.setdefault(module, []).append(name)
    page = heading(title(subject)) + escaped(inspect.getdoc(package).split("\n\n")[0]) + "\n\n"
    page += ".. currentmodule:: ashmath\n\n"
    linked = []
    for module, names in files.items():
        page += heading(title(module), "-")
        page += summary(sys.modules[module]) + "\n\n"
        constants = [n for n in names if isinstance(getattr(ashmath, n), PhysicalConstant)]
        names = [n for n in names if n not in constants]
        if names:
            page += table([[f":py:obj:`{n}`", (escaped(OBJECTS[n][1]) if n in OBJECTS
                                               else summary(getattr(ashmath, n))) or "\\"]
                           for n in names], "30 70")
        if constants:
            page += physical_table(constants)
        linked += names
    page += ".. toctree::\n   :hidden:\n\n"
    page += "".join(f"   {n} <{subject}/{pages[n]}>\n" for n in linked)
    if subject == "physics":
        page += "   All equations <physics_equations>\n"
    return page, linked


def write_pages(folder):
    """Write everything again, so that no page is left of a name that is gone."""
    shutil.rmtree(folder, ignore_errors=True)
    pages = file_names()
    index = heading("Reference")
    index += (f"Every function, class and constant in ashmath: {len(ashmath.__all__)} names, "
              "by subject.\n``from ashmath import *`` gives you all of them.\n\n")
    index += table([[f":doc:`{title(s)} <{s}>`",
                     escaped(inspect.getdoc(getattr(ashmath, s)).split("\n\n")[0])]
                    for s in SUBJECTS], "30 70")
    index += ".. toctree::\n   :hidden:\n\n" + "".join(f"   {s}\n" for s in SUBJECTS)
    written = {"index": index, "physics_equations": equations_page()}
    for subject in SUBJECTS:
        written[subject], names = subject_page(subject, pages)
        for name in names:
            written[f"{subject}/{pages[name]}"] = name_page(name)
    for name, text in written.items():
        path = os.path.join(folder, *name.split("/")) + ".rst"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)
