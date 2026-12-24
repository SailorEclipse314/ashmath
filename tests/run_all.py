"""Runs every test file, several at a time: python tests/run_all.py

It finds the files itself, so a new test_*.py needs no list. Those that use
checks.py run twice: with the C++ core and with the Python version (--python).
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
SLOWEST = "test_transforms.py"      # started first, so that nothing waits for it at the end


def jobs():
    """Every (file, options) to run, the slow ones first."""
    found = []
    for path in glob(os.path.join(HERE, "test_*.py")):
        name = os.path.basename(path)
        found.append((name, []))
        with open(path, encoding="utf-8") as file:
            if "from checks import" in file.read() and name not in NEEDS_CORE:
                found.append((name, ["--python"]))
    return sorted(found, key=lambda job: (not job[1], job[0] != SLOWEST, job[0]))


def run(name, options):
    """The exit code, output and seconds of one test file."""
    start = time.perf_counter()
    done = subprocess.run([sys.executable, os.path.join(HERE, name)] + options,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return done.returncode, done.stdout, time.perf_counter() - start


def main():
    failed = []
    todo = jobs()
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        running = {pool.submit(run, *job): " ".join([job[0]] + job[1]) for job in todo}
        for future in as_completed(running):
            title = running[future]
            code, output, seconds = future.result()
            print(f"{'FAILED' if code else 'ok':6} {seconds:6.0f} s  {title}", flush=True)
            if code:
                failed.append(title)
                sys.stdout.buffer.write(output + b"\n")
                sys.stdout.buffer.flush()
    print(f"{len(todo) - len(failed)} of {len(todo)} passed")
    if failed:
        sys.exit("Failed: " + ", ".join(sorted(failed)))


if __name__ == "__main__":
    main()
