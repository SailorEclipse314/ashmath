"""Runs every test file, several at a time: python tests/run_all.py

It finds the files itself, so a new test_*.py needs no list. Those that use
checks.py run twice: with the C++ core and with the Python version (--python).
The slowest ones run in several parts at the same time.

python tests/run_all.py --part=2/4 does only a quarter of all that. GitHub uses it to share the
work between four computers.

With --half=1 or --half=2 it does only half of the tests without the C++ core, but all of test_docs.py.
GitHub has four setups, Windows and Linux with an old and a new Python. Each half runs on two of them, so that
each test meets both systems and both versions of Python.
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob

HERE = os.path.dirname(os.path.abspath(__file__))
NEEDS_CORE = {"test_complex_analysis.py", "test_copies.py", "test_fractals.py", "test_plotting.py",
              "test_plotting_data.py", "test_plotting_extras.py", "test_plotting_geometry.py", "test_plotting_more.py",
              "test_proven_special.py", "test_special.py"}             # no --python
PARTS = {"test_docs.py --python": 20, "test_docs.py": 4, "test_stochastic_calculus.py --python": 3, "test_number.py": 2,
         **{f"test_{name}.py --python": 2 for name in
            ("distribution_theory", "fractional", "integral_equations", "quantum_mechanics", "relativity", "simulations", "transforms")}}
# About how many seconds each part of the slow ones takes on GitHub, as its log says. They start first, and are shared evenly
# between the computers. If a number is wrong, everything still runs, only a bit later.
SECONDS = {
    "test_docs.py --python --part=1/20": 550,      # the page about molecules
    "test_physics.py --python": 250,
    "test_integro_differential_equations.py --python": 220,
    "test_docs.py": 210,
    "test_docs.py --python": 190,
    "test_distributed_mathematics.py --python": 200,
    "test_functional_analysis.py --python": 200,
    "test_molecular_quantum_chemistry.py --python": 200,
    "test_quantum_mechanics.py --python": 190,
    "test_probability_theory.py --python": 180,
    "test_simulations.py --python": 170,
    "test_summability_theory.py --python": 170,
    "test_simulations.py": 160,
    "test_celestial_mechanics.py --python": 150,
    "test_formal_verification.py --python": 150,
    "test_integral_equations.py --python": 150,
    "test_stochastic_calculus.py --python": 150,
    "test_large_numbers.py --python": 140,
    "test_transforms.py --python": 140,
    "test_analytical_mechanics.py --python": 130,
    "test_distribution_theory.py": 130,
    "test_formal_verification.py": 130,
    "test_infinite_integrals.py --python": 130,
    "test_operator_theory.py --python": 130,
    "test_differential_algebraic_equations.py --python": 120,
    "test_distribution_theory.py --python": 120,
    "test_relativity.py --python": 120,
    "test_fast_algorithms.py --python": 110,
    "test_quantum_mechanics.py": 110,
    "test_theorem_proving.py": 110,
    "test_electromagnetism.py --python": 100,
    "test_numerical_algebra.py --python": 100,
    "test_numerical_pdes.py --python": 100,
    "test_approximation_theory.py --python": 90,
    "test_fractional.py --python": 90,
    "test_measure_theory.py --python": 90,
    "test_numerical_pdes.py": 90,
    "test_asymptotic_analysis.py --python": 80,
    "test_molecular_physics.py --python": 80,
    "test_scientists_toolbox.py --python": 80,
    "test_theorem_proving.py --python": 80,
    "test_atomic_physics.py": 70,
    "test_commutative_algebra.py --python": 70,
    "test_fluids.py --python": 70,
    "test_large_numbers.py": 70,
    "test_mhd.py --python": 70,
    "test_calculus.py --python": 60,
    "test_differential_equations.py --python": 60,
    "test_functional_differential_equations.py --python": 60,
    "test_model_theory.py": 60,
    "test_plotting.py": 60,
    "test_variations.py --python": 60,
    "test_atomic_physics.py --python": 50,
    "test_automatic_differentiation.py --python": 50,
    "test_fractals.py": 50,
    "test_waves.py --python": 50,
    "test_conjectures.py": 40,
    "test_conjectures.py --python": 40,
    "test_delay_differential_equations.py --python": 40,
    "test_dynamical_systems.py --python": 40,
    "test_enumerative_combinatorics.py --python": 40,
    "test_fitting.py --python": 40,
    "test_formula.py": 40,
    "test_fourier_analysis.py --python": 40,
    "test_fractional.py": 40,
    "test_geometry.py --python": 40,
    "test_primes.py": 40,
    "test_proofs.py --python": 40,
    "test_spectral_theory.py --python": 40,
    "test_thermodynamics.py --python": 40,
    "test_complex_interval.py --python": 30,
    "test_formal_mathematics.py --python": 30,
    "test_linear_algebra.py --python": 30,
    "test_model_theory.py --python": 30,
    "test_optimization_theory.py --python": 30,
    "test_physics.py": 30,
    "test_proof_system.py": 30,
    "test_proven_special.py": 30,
    "test_relativity_quantum_simulations.py": 30,
    "test_relativity_quantum_simulations.py --python": 30,
    "test_special.py": 30,
    "test_stochastic_differential_equations.py --python": 30,
    "test_tensors.py --python": 30,
}


def jobs():
    """Every (file, options) to run, the slow ones first."""
    found = []
    for path in glob(os.path.join(HERE, "test_*.py")):
        name = os.path.basename(path)
        found.append((name, []))
        with open(path, encoding="utf-8") as file:
            if "from checks import" in file.read() and name not in NEEDS_CORE:
                found.append((name, ["--python"]))
    found = [(name, options + ([f"--part={k + 1}/{n}"] if n > 1 else []))
             for name, options in sorted(found) for n in [PARTS.get(title(name, options), 1)] for k in range(n)]
    return sorted(found, key=seconds, reverse=True)


def title(name, options):
    return " ".join([name] + options)


def seconds(job):
    name, options = job
    if title(name, options) in SECONDS:
        return SECONDS[title(name, options)]
    return SECONDS.get(title(name, [option for option in options if not option.startswith("--part")]), 10)


def share(todo, k, n):
    """The k-th of n lists with about as much work in each. Each job goes to the one with the least so far."""
    lists, work = [[] for _ in range(n)], [0] * n
    for job in todo:
        least = work.index(min(work))
        lists[least].append(job)
        work[least] += seconds(job)
    return lists[k - 1]


def half(todo, k):
    """Everything with the C++ core, test_docs.py, and the k-th half of the other tests without the core."""
    twice = [job for job in todo if "--python" in job[1] and job[0] != "test_docs.py"]
    other = share(twice, 3 - k, 2)
    return [job for job in todo if job not in other]


def run(name, options):
    """The exit code, output and seconds of one test file."""
    start = time.perf_counter()
    done = subprocess.run([sys.executable, os.path.join(HERE, name)] + options,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return done.returncode, done.stdout, time.perf_counter() - start


def main():
    failed = []
    todo = jobs()
    for arg in sorted(sys.argv[1:]):         # --half before --part
        if arg in ("--half=1", "--half=2"):
            todo = half(todo, int(arg[-1]))
            continue
        k, n = map(int, arg[len("--part="):].split("/")) if arg.startswith("--part=") else (0, 0)
        if not 1 <= k <= n:
            sys.exit(f"{arg} isn't something like --part=2/4 or --half=1")
        todo = share(todo, k, n)
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        running = {pool.submit(run, *job): title(*job) for job in todo}
        for future in as_completed(running):
            what = running[future]
            code, output, took = future.result()
            print(f"{'FAILED' if code else 'ok':6} {took:6.0f} s  {what}", flush=True)
            if code:
                failed.append(what)
                sys.stdout.buffer.write(output + b"\n")
                sys.stdout.buffer.flush()
    print(f"{len(todo) - len(failed)} of {len(todo)} passed")
    if failed:
        sys.exit("Failed: " + ", ".join(sorted(failed)))


if __name__ == "__main__":
    main()
