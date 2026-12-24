"""help() must show the inputs of every public name: python tests/test_docs.py"""

from inspect import Parameter, isclass, isroutine, signature

from checks import run
import ashmath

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


if __name__ == "__main__":
    run(globals())
