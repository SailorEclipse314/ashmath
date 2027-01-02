"""help() must show the inputs of every public name, and the examples in the docstrings must
give the answers they show: python tests/test_docs.py"""

import doctest
import os
import re
import sys
from inspect import Parameter, getdoc, isclass, isroutine, signature

from checks import even_part, my_part, run
import ashmath

DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")

# About how many seconds the examples of the slowest names and pages take without the C++ core. They are only for sharing
# the work evenly between the parts of --part.
SLOW = {"guide/molecular_quantum_chemistry.rst": 248, "guide/simulations.rst": 112,
        "guide/quantum_mechanics.rst": 81, "guide/distributed_mathematics.rst": 69, "consensus": 67,
        "SplashSimulation": 53, "guide/analytical_mechanics.rst": 46, "guide/distribution_theory.rst": 39,
        "NBodySystem": 35, "SchrodingerOperator": 31, "guide/fractional.rst": 28, "GasSimulation": 28,
        "guide/approximation_theory.rst": 26, "solve_fde": 25, "guide/dynamical_systems.rst": 24,
        "guide/general_relativity.rst": 21, "RadialPotential": 20}

TWO_FORMS = {"ellipe", "ellippi"}      # like range(), their first input can be left out


def test_inputs_are_shown():
    for name in ashmath.__all__:
        obj = getattr(ashmath, name)
        if not (isclass(obj) or isroutine(obj)) or name in TWO_FORMS:
            continue
        kinds = [p.kind for p in signature(obj).parameters.values()]
        assert not (Parameter.VAR_POSITIONAL in kinds and Parameter.VAR_KEYWORD in kinds), \
            f"help({name}) shows (*args, **kwargs)"


def test_some_inputs():
    for name, inputs in [("gamma", "(z)"), ("Num", "(value=0, imag=0)"),
                         ("Interval", "(lower, upper=None)"), ("golden_ratio", "()"),
                         ("rref", "(A)")]:
        shown = str(signature(getattr(ashmath, name)))
        assert shown == inputs, f"{name}{shown}"


def functions_and_classes():
    for name in ashmath.__all__:
        obj = getattr(ashmath, name)
        if isclass(obj) or isroutine(obj):
            yield name, obj


def test_layout():
    for name, obj in functions_and_classes():
        text = getdoc(obj) or ""
        for title in ["Examples"] + ["Returns"] * (not isclass(obj)):
            assert f"\n\n{title}\n{'-' * len(title)}\n" in text, f"{name} has no {title}"
        if isclass(obj):
            for method in dir(obj):
                assert method.startswith("_") or hasattr(Exception, method) or getdoc(getattr(obj, method)), \
                    f"{name}.{method} has no docstring"


def test_see_also():
    """What a docstring points to must exist."""
    for name, obj in functions_and_classes():
        found = re.search(r"\nSee Also\n-+\n(.*?)(\n\n|$)", getdoc(obj) or "", re.S)
        for line in found.group(1).split("\n") if found else []:
            for other in line.split(" : ")[0].split(", "):
                target = ashmath
                for part in other.split("."):
                    assert hasattr(target, part), f"{name} points to {other}"
                    target = getattr(target, part)


def run_examples(text, name):
    names = {key: getattr(ashmath, key) for key in ashmath.__all__}
    test = doctest.DocTestParser().get_doctest(text, names, name, None, 0)
    failed = doctest.DocTestRunner().run(test).failed
    ashmath.Num.precision = 50
    assert not failed, f"the examples of {name} give something else"


def test_first_examples():
    """Those at the top of help(ashmath)."""
    run_examples(ashmath.__doc__, "ashmath")


def ours():
    """The names and pages whose examples belong to this part."""
    guide = ["guide/" + page for page in sorted(os.listdir(os.path.join(DOCS, "guide")))]
    everything = ["index.rst", "getting_started.rst"] + guide + [name for name, _ in functions_and_classes()]
    slow = SLOW if "--python" in sys.argv else {}
    return even_part(everything, lambda what: slow.get(what, 4 if what.endswith(".rst") else 0.5))


def test_examples():
    for name in ours():
        if name.endswith(".rst"):
            continue
        text = getdoc(getattr(ashmath, name)) or ""
        if "--python" not in sys.argv or "Without the C++ core" not in text:
            run_examples(text, name)


def test_pages():
    for page in ours():
        if not page.endswith(".rst"):
            continue
        with open(os.path.join(DOCS, page), encoding="utf-8") as file:
            run_examples(file.read(), page)


def test_gallery():
    """The code in the gallery must work, and each part must have its picture."""
    if "--python" in sys.argv:              # plots need the C++ core
        return
    sys.path.insert(0, DOCS)
    from make_pictures import examples, plot_of
    with open(os.path.join(DOCS, "gallery.rst"), encoding="utf-8") as file:
        pictures = file.read().count(".. image::")
    found = examples()
    assert len(found) == pictures > 0
    for name, code in my_part(found):
        assert plot_of(code).layers, f"{name} shows nothing"
        assert os.path.exists(os.path.join(DOCS, "_static", "gallery", name + ".png")), \
            f"{name} has no picture: python docs/make_pictures.py {name}"


if __name__ == "__main__":
    run(globals(), split=False)
