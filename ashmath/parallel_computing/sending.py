"""Sending functions to other processes, also a lambda or one that was typed into Python's prompt.

Python's own pickle sends a function as its name, so the other process must find it in a file. Here
the function's code goes along if there is no such file, with the values of the names that it uses."""

import dis
import importlib
import io
import marshal
import pickle
import sys
from types import CellType, CodeType, FunctionType, ModuleType

__all__ = []


def _is_found(f):
    """Can another process import this function or class?"""
    module = sys.modules.get(getattr(f, "__module__", None) or "")
    if module is None or module.__name__ == "__main__":
        return False
    found = module
    for name in f.__qualname__.split("."):
        found = getattr(found, name, None)
    return found is f


def _names_in(code):
    """The names that this code looks up in its file, also those in functions inside it."""
    names = {step.argval for step in dis.get_instructions(code) if step.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
    for part in code.co_consts:
        if isinstance(part, CodeType):
            names |= _names_in(part)
    return names


def _file_of(f):
    """The name of the file that f was made in, if another process can import it. Then f uses the names there."""
    name = f.__globals__.get("__name__")
    module = sys.modules.get(name) if name != "__main__" else None
    return name if module is not None and vars(module) is f.__globals__ else None


def _new_function(code, name, file, cells):
    names = vars(importlib.import_module(file)) if file else {"__builtins__": __builtins__, "__name__": "__main__"}
    return FunctionType(marshal.loads(code), names, name, None, cells)


def _fill_function(f, state):
    names, f.__defaults__, f.__kwdefaults__, f.__dict__ = state
    f.__globals__.update(names)


def _new_cell():
    return CellType()


def _fill_cell(cell, state):
    if state:
        cell.cell_contents = state[0]


class _Sender(pickle.Pickler):
    def reducer_override(self, x):
        # The insides follow after the thing itself, because a function can use its own name.
        if type(x) is FunctionType and not _is_found(x):
            file = _file_of(x)
            names = {} if file else {name: x.__globals__[name] for name in sorted(_names_in(x.__code__)) if name in x.__globals__}
            return (_new_function, (marshal.dumps(x.__code__), x.__name__, file, x.__closure__),
                    (names, x.__defaults__, x.__kwdefaults__, x.__dict__), None, None, _fill_function)
        if type(x) is CellType:
            try:
                inside = (x.cell_contents,)
            except ValueError:               # empty
                inside = ()
            return _new_cell, (), inside, None, None, _fill_cell
        if type(x) is ModuleType:
            return importlib.import_module, (x.__name__,)
        if isinstance(x, type) and x.__module__ == "__main__":
            raise pickle.PicklingError(f"the class {x.__name__} would have to be in a file of its own, not in the program that runs")
        return NotImplemented


def packed(x):
    """x as bytes. Raises an exception if that can't be done."""
    out = io.BytesIO()
    _Sender(out, 4).dump(x)
    return out.getvalue()
