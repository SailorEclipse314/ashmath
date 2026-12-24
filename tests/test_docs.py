"""help() must show the inputs of every public name, and the examples in the docstrings must
give the answers they show: python tests/test_docs.py"""

import doctest
import os
import re
import sys
from inspect import Parameter, getdoc, isclass, isroutine, signature

from checks import run
import ashmath

DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")

# The subjects whose docstrings all have the full layout. Add each one when it's done.
FINISHED = [ashmath.core, ashmath.calculus]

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


def functions_and_classes(package):
    for name in package.__all__:
        obj = getattr(ashmath, name)
        if isclass(obj) or isroutine(obj):
            yield name, obj


def test_layout():
    for package in FINISHED:
        for name, obj in functions_and_classes(package):
            text = getdoc(obj) or ""
            for title in ["Examples"] + ["Returns"] * (not isclass(obj)):
                assert f"\n\n{title}\n{'-' * len(title)}\n" in text, f"{name} has no {title}"
            if isclass(obj):
                for method in dir(obj):
                    assert method.startswith("_") or getdoc(getattr(obj, method)), \
                        f"{name}.{method} has no docstring"


def test_see_also():
    """What a docstring points to must exist."""
    for name, obj in functions_and_classes(ashmath):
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


def test_examples():
    for name, obj in functions_and_classes(ashmath):
        text = getdoc(obj) or ""
        if "--python" not in sys.argv or "Without the C++ core" not in text:
            run_examples(text, name)


def test_pages():
    for page in ("index.rst", "getting_started.rst"):
        with open(os.path.join(DOCS, page), encoding="utf-8") as file:
            run_examples(file.read(), page)


if __name__ == "__main__":
    run(globals())
