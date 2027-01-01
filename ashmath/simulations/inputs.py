"""The numbers that a simulation was made with, so that sliders can change every one of them while it runs."""

import copy
import inspect
import re
import threading
from array import array
from functools import wraps

from ..core import float_functions as floats
from ..core.num import Num
from ..core.randomness import Random
from ..core.state import _Live
from ..core.vector import Vector
from ..plotting.sliders import Slider

__all__ = []

_MOST = 60                     # inputs of one simulation that get a slider
_LONGEST = 24                  # numbers in one list. Longer ones aren't something to set by hand
_TEXT = re.compile(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([^\W\d_].*|%)\s*")       # a number with a unit
# These count something, so they stay whole.
_WHOLE = {"n", "cells", "points", "seed", "pieces", "columns", "rows", "copies", "count", "spots", "needles",
          "level", "levels", "folds"}
_LEFT_OUT = {"fixed", "names", "colors", "dimensions", "bins", "events", "rules", "bodies", "what", "limits"}   # which bodies, or not a number to turn
# One number for each body, although there may be 2 or 3.
_LISTS = {"masses", "charges", "lengths", "angles", "spins", "moments", "radii", "start", "distances", "levels", "mass", "radius",
          "temperature", "n", "scales"}
_BOXES = {"box", "shape", "blocks", "within"}
_KEPT = ("_plot", "_charts", "_main", "_speed", "_seen", "_hand", "_held", "_recipe", "_inputs", "_layers_of_mine", "_first_look", "_in_plot")


class _Now(threading.local):
    """What is being made at the moment."""
    depth, target, changes = 0, None, None    # target: what to build again instead of making a new one
    calls = None                              # what a ready one has added until now. changes: other numbers for that and for the class


_now = _Now()


class _Recipe:
    """How a simulation was made: the class or one of its ready ones with what was given, and what was added later."""

    def __init__(self, make, given):
        self.make, self.given = make, given   # make: None for the class itself
        self.inner, self.added, self.changes = {}, [], {}     # what a ready one gives the class and adds, and what was changed there
        self.calls = []                       # [(method, what was given)] for what was added later

    def again(self, simulation):
        """Make it once more, in the same place."""
        saved = _now.depth, _now.target, _now.changes, _now.calls
        _now.depth, _now.target, _now.changes, _now.calls = 1, simulation, self.changes, []
        try:
            if self.make is None:
                _now.target = None
                _call(type(simulation).__init__, simulation, self.given)
            elif _call(self.make, None, self.given) is not simulation:
                raise ValueError("this simulation can't be made again")
            self.added, _now.depth = _now.calls, 2
            for name, given in self.calls:
                _call(getattr(type(simulation), name), simulation, given)
        finally:
            _now.depth, _now.target, _now.changes, _now.calls = saved


def _call(f, first, given):
    """f with arguments by their names. first is self, if that isn't None."""
    f = getattr(f, "_plain", f)
    signature, args, more = inspect.signature(f), [], {}
    for p in list(signature.parameters.values()):
        if p.name == "self":
            args.append(first)
        elif p.kind is p.VAR_POSITIONAL:
            args += given.get(p.name, ())
        elif p.kind is p.VAR_KEYWORD:
            more.update(given.get(p.name, {}))
        elif p.name in given:
            if p.kind is p.KEYWORD_ONLY:
                more[p.name] = given[p.name]
            else:
                args.append(given[p.name])
    return f(*args, **more)


def _bound(f, args, more):
    """The arguments by their names, with those that were left out. Lists are copied, since they may change later."""
    given = inspect.signature(f).bind(*args, **more)
    given.apply_defaults()
    return {name: _copied(v) for name, v in given.arguments.items() if name not in ("self", "cls")}


def _copied(v):
    if type(v) in (list, tuple):
        return type(v)(map(_copied, v))
    if type(v) is dict:
        return {k: _copied(w) for k, w in v.items()}
    return list(v) if hasattr(v, "__next__") else copy.copy(v) if isinstance(v, array) else v


def made_by(init):
    """Decorator for __init__: remembers what was given."""
    @wraps(init)
    def inner(self, *args, **more):
        if "_recipe" in self.__dict__ or _now.depth > 1:           # from the class that builds on this one
            return init(self, *args, **more)
        try:
            given, depth = _bound(init, (self, *args), more), _now.depth
        except TypeError:                     # Python says better what is missing
            return init(self, *args, **more)
        object.__setattr__(self, "_recipe", _Recipe(None, given))
        if depth:
            given = _changed(given, None)
        _now.depth = 2
        try:
            _call(init, self, given)
        finally:
            _now.depth = depth
        if not depth:
            _finished(self)
    inner._plain = init
    return inner


def _changed(given, which):
    """What a ready one gives the class, or the method of this number, with what was changed."""
    for (k, path), value in (_now.changes or {}).items():
        if k == which:
            given = _with(given, path, value)
    return given


def ready_one(make):
    """The same for a class method that makes a simulation."""
    plain = make.__func__

    @wraps(plain)
    def inner(cls, *args, **more):
        if _now.depth:
            return plain(cls, *args, **more)
        try:
            given = _bound(plain, (cls, *args), more)
        except TypeError:
            return plain(cls, *args, **more)
        _now.depth, _now.calls = 1, []
        try:
            made, added = _call(plain.__get__(cls), None, given), _now.calls
        finally:
            _now.depth, _now.calls = 0, None
        recipe = _Recipe(plain.__get__(cls), given)
        recipe.inner, recipe.added = made._recipe.given, added
        object.__setattr__(made, "_recipe", recipe)
        _finished(made)
        return made
    return classmethod(inner)


def remembered(method):
    """Decorator for methods that add something to a simulation, so that it is there after a change too."""
    @wraps(method)
    def inner(self, *args, **more):
        if _now.depth > 1 or "_recipe" not in self.__dict__:
            return method(self, *args, **more)
        try:
            given = _bound(method, (self, *args), more)
        except TypeError:
            return method(self, *args, **more)
        depth, _now.depth = _now.depth, 2
        try:
            if depth:                         # by a ready one
                given = _changed(given, len(_now.calls))
                _now.calls.append((method.__name__, given))
            found = _call(method, self, given)
        finally:
            _now.depth = depth
        if not depth and self.time == 0:      # later it's only a part of what happens
            self._recipe.calls.append((method.__name__, given))
            _finished(self)
        return found
    inner._plain = method
    return inner


def _finished(simulation):
    """Remember how it is now, to see later what the run has changed."""
    own = simulation.__dict__
    own["_as_built"] = {name: v for name, v in own.items() if name not in ("_as_built", *_KEPT)}
    own["_live_starts"] = {name: (s._value, s.low, s.high) for name, s in own.get("_sliders", {}).items()}


# ---------------------------------------------------------------------------
# The numbers in what was given. A path says where one is: (name, 0, 1) is the second part of the first thing in name.
# ---------------------------------------------------------------------------

class _Input:
    """One number and its slider."""

    def __init__(self, name, where, path, given, value, unit):
        self.name, self.where, self.path, self.given, self.value, self.unit = name, where, path, given, value, unit
        self.whole = (path[0] in _WHOLE or path[0] == "space" and path[-1] == 2) and float(value).is_integer()
        self.used, self.slider, self.refused = value, None, None

    def filled(self, value):
        """What to give the simulation for this value, in the form it had."""
        value = round(value) if self.whole else int(value) if float(value).is_integer() and abs(value) < 1e15 else float(value)
        if self.unit:
            return f"{value!r} {self.unit}"
        return float(value) if type(self.given) is float else value


def _leaf(v):
    """(number, unit) if v is one, otherwise None."""
    if isinstance(v, (bool, _Live)):
        return None
    if isinstance(v, (int, float)):
        return (v, "") if abs(v) < 1e300 else None
    if isinstance(v, Num):
        return (float(v), "") if v.is_real() else None
    if hasattr(v, "_units") and hasattr(v, "value"):             # a Quantity
        v = str(v)
    if isinstance(v, str):
        found = _TEXT.fullmatch(v)
        return found and (float(found[1]), found[2].strip())
    return None


def _items(v):
    """[(key, part)] of something that holds others, otherwise None."""
    if isinstance(v, dict):
        return list(v.items())
    return list(enumerate(v)) if isinstance(v, (list, tuple, Vector, array)) else None


def _numbers_in(v, path=(), most=_LONGEST):
    """[(path, number, unit)], or None if there are too many."""
    leaf = _leaf(v)
    if leaf:
        return [(path, *leaf)]
    found, parts = [], _items(v)
    if parts and len(parts) > 4 * most:       # without a look at each of a million
        return None
    for key, part in parts or ():
        more = _numbers_in(part, path + (key,), most)
        if more is None or len(found) + len(more) > most:
            return None
        found += more
    return found


def _with(v, path, value):
    """v with another value at this path. Nothing that the user has changes."""
    if not path:
        return value
    key, *rest = path
    parts = dict(_items(v))
    parts[key] = _with(parts[key], rest, value)
    return parts if isinstance(v, dict) else type(v)(parts.values()) if isinstance(v, (list, tuple)) else list(parts.values())


def _at(v, path):
    for key in path:
        v = v[key]
    return v


def usual_name(path, numbers):
    """A name for the number at this path. numbers is all of what was given."""
    name, *keys = path
    if name == "springs":                     # (0, 1, length, stiffness)
        return f"{name}_{keys[0]}_{('length', 'stiffness')[keys[1] - 2]}" if len(keys) > 1 and keys[1] in (2, 3) else None
    around, words = numbers[name], [name]
    for depth, key in enumerate(keys):
        size, last, holder = len(around), depth == len(keys) - 1, around
        around = around[key]
        letters = not isinstance(holder, dict) and size in (2, 3) and "xyz"[key]
        if isinstance(holder, dict):
            words.append(str(key))
        elif name == "path" and depth:        # (time, x, y)
            words.append("txyz"[key])
        elif name == "space":
            words.append(("low", "high", "count")[key])
        elif name in _BOXES and size == 2 and last and depth and all(isinstance(v, float) or _leaf(v) for v in holder):
            words.append(("low", "high")[key])
        elif letters and (depth == len(keys) - 2 and name in _BOXES or last and name not in _LISTS or last and depth):
            words.append(letters)
        else:
            words.append(str(key))
    return "_".join(words)


def _given_numbers(given):
    """(path, value) for each thing that was given. Numbers of your own, from **values, have names of their own."""
    for name, value in given.items():
        if name in ("sliders", "values") and isinstance(value, dict):
            yield from (((name, key), v) for key, v in value.items() if not isinstance(v, (tuple, dict)))    # with a slider or switch
        elif name not in _LEFT_OUT:
            yield (name,), value


def find_inputs(simulation):
    """All numbers that were given, and that no other slider has."""
    recipe, found, taken = simulation._recipe, [], {"speed", *simulation._all_sliders()}

    def look(where, given, call=None):
        for start, value in _given_numbers(given):
            if value is None and call is None:                 # the simulation chose it
                usual = simulation.__dict__.get(start[-1], simulation.__dict__.get("_" + start[-1]))
                value = usual if type(usual) is float and usual and floats.isfinite(usual) else None
            for path, number, unit in _numbers_in(value, start, 500 if start == ("parts",) else _LONGEST) or ():
                keys = path[len(start) - 1:]                   # without "values"
                word = simulation._input_name(call, keys, {**given, keys[0]: value})
                word = word and re.sub(r"\W", "_", word.replace("'", "_prime"))
                if word == "speed":           # that of the simulation has this name
                    word = "given_speed"
                if word and word.isidentifier() and word not in taken:
                    taken.add(word)
                    found.append(_Input(word, (where, call), path, _at(value, path[len(start):]), number, unit))
    look("given", recipe.given)
    if recipe.make is not None:               # what a ready one gives the class
        inner = recipe.inner
        for (k, path), value in recipe.changes.items():
            inner = _with(inner, path, value) if k is None else inner
        look("changes", {k: v for k, v in inner.items() if k not in recipe.given})
    for k, (method, given) in enumerate(recipe.added + recipe.calls):
        look("call", given, (k, method))
    return found[:_MOST]


def _range(one, all_):
    """The ends and the step of its slider."""
    v = one.value
    if one.whole:
        return min(v, 0 if v == 0 or one.path[0] == "seed" else 1), max(10, 2 * v), 1
    if len(one.path) > 1 and one.path[0] != "values":          # a place or so, which may be negative
        reach = 2 * max([abs(o.value) for o in all_ if o.path[0] == one.path[0]] + [0.5])
        if one.path[0] not in _LISTS and one.path[0] != "size":
            return -reach, reach, None
    return (0, 1, None) if v == 0 else (min(0, 2 * v), max(0, 2 * v), None)


def prepare_inputs(simulation):
    """The inputs with their sliders. Those that were there stay the same objects."""
    old = {o.name: o for o in simulation.__dict__.get("_inputs") or ()}
    found = find_inputs(simulation)
    for one in found:
        before = old.get(one.name)
        if before is None:
            low, high, step = _range(one, found)
            one.slider = Slider(one.name, one.value, low, high, step, lambda: None)
            one.slider.group, one.slider.unit = "inputs", one.unit
            one.slider._changed = lambda one=one: _set_in_python(simulation, one)
        else:
            one.slider = before.slider
            one.slider._changed = lambda one=one: _set_in_python(simulation, one)
            _quietly(one.slider, one.value)
    object.__setattr__(simulation, "_inputs", found)
    return found


def _quietly(slider, value):
    """Another value, and room for it."""
    slider._value = float(value)
    slider.low, slider.high = min(slider.low, slider._value), max(slider.high, slider._value)


def _set_in_python(simulation, one):
    """Someone wrote p.sliders["mass"].value = 2."""
    if one.slider._value != one.used:
        change_inputs(simulation, {one.name: one.slider._value})
    elif simulation._plot is not None:
        simulation._plot._moved()             # its speed or so


# ---------------------------------------------------------------------------
# Changing them
# ---------------------------------------------------------------------------

def follow_page(simulation):
    """The page has moved some sliders. The answer is what is wrong with their values, if something is."""
    moved = [one for one in simulation._inputs or () if one.slider._value != one.used]
    new = [one for one in moved if one.slider._value != one.refused]
    if new:
        try:
            change_inputs(simulation, {one.name: one.slider._value for one in new})
        except Exception as problem:
            for one in new:
                one.refused, one.problem = one.slider._value, f"{problem}, so {one.name} stays at {one.used:g}"
            if simulation._plot is not None:
                simulation._plot._moved()     # so that the page asks what is wrong
    return "\n".join(one.problem for one in simulation._inputs or () if one.refused is not None and one.slider._value == one.refused)


def change_inputs(simulation, values):
    """Build it again with these values, but in the same place, and let it go on from where it is if that makes sense."""
    recipe, own = simulation._recipe, simulation.__dict__
    inputs = {one.name: one for one in simulation._inputs or prepare_inputs(simulation)}
    before = recipe.given, dict(recipe.changes), recipe.added, list(recipe.calls)
    for name, value in values.items():
        one = inputs[name]
        (where, call), value = one.where, one.filled(value)
        if where == "given":
            recipe.given = _with(recipe.given, one.path, value)
        elif where == "changes":
            recipe.changes[None, one.path] = value
        elif call[0] < len(recipe.added):
            recipe.changes[call[0], one.path] = value
        else:
            k = call[0] - len(recipe.added)
            recipe.calls[k] = call[1], _with(recipe.calls[k][1], one.path, value)
    old, look = dict(own), None
    plot = old.get("_plot")
    was = plot and _about(plot)
    sliders = {name: (s, s._value, s.low, s.high, s.step) for name, s in own.get("_sliders", {}).items()}
    try:
        own.clear()
        own["_reused"] = {name: s for name, (s, *_) in sliders.items()}
        recipe.again(simulation)
        if recipe.make is not None:
            recipe.inner = own["_recipe"].given if "_recipe" in own else recipe.inner
        if plot is not None:
            fresh = simulation._new_plot()
            look = dict(fresh._settings), list(fresh._ranges)
            if fresh.dimensions != plot.dimensions:
                raise ValueError("that would need another plot")
    except BaseException:
        recipe.given, recipe.changes, recipe.added, calls = before
        recipe.calls[:] = calls
        own.clear()
        own.update(old)
        for s, value, low, high, step in sliders.values():
            s._value, s.low, s.high, s.step = value, low, high, step
        raise
    own.pop("_reused", None)
    _finished(simulation)
    _go_on(simulation, old, sliders)
    prepare_inputs(simulation)
    for one in simulation._inputs:
        one.used = one.slider._value
    if plot is not None:
        _show_again(simulation, look, was)


def _go_on(simulation, old, sliders):
    """What happened until now stays, unless the start is another one."""
    own, starts = simulation.__dict__, old["_live_starts"]
    for name, (s, value, low, high, step) in sliders.items():
        if name in own.get("_sliders", {}) and own["_live_starts"][name] == starts.get(name):
            s._value, s.low, s.high, s.step = value, low, high, step
    built = dict(own["_as_built"])
    for name in _KEPT:
        if name in old:
            own[name] = old[name]
    if _same(own["_saved"], old["_saved"]):
        for name in (*simulation._kept, "time", "_shots"):
            if name in old:
                own[name] = old[name]
        for name, value in old.items():       # and what else the run or the user changed
            if name in old["_as_built"] and name in built and value is not old["_as_built"][name] and _same(built[name], old["_as_built"][name]) \
                    and name not in ("_sliders", "_saved", "_rates", "_as_built", "_live_starts", "_reused"):
                own[name] = value
        return
    own["_held"] = None
    simulation.start_again()


def _same(a, b):
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, array):
        return a.tobytes() == b.tobytes()
    if isinstance(a, Random):
        return a.getstate() == b.getstate()
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    try:
        return bool(a == b)
    except Exception:
        return False


def add_layers(simulation, plot):
    """Put the simulation into its new plot, and remember what is its own there."""
    simulation._first_look, simulation._in_plot = (dict(plot._settings), list(plot._ranges)), set()
    _put_sliders(simulation, plot)
    simulation._layers(plot)
    simulation._layers_of_mine = [(layer, dict(layer._style)) for layer in plot.layers]


def _put_sliders(simulation, plot):
    others = {name: s for name, s in plot.sliders.items() if name not in simulation._in_plot}
    mine = [*simulation._all_sliders().values(), *(one.slider for one in simulation._inputs), simulation._speed]
    plot.sliders.clear()                      # the plots beside it have the same dict
    plot.sliders.update({s.name: s for s in mine})
    plot.sliders.update(others)
    simulation._in_plot = {s.name for s in mine}


def _show_again(simulation, look, was):
    """New layers for the new numbers. The page only starts afresh if there is something else to see."""
    plot, old = simulation._plot, simulation._layers_of_mine
    version, shape, first = plot._version, plot._shape, simulation._first_look
    layers, settings = plot.layers, dict(plot._settings)
    plot.layers = []
    simulation._layers(plot)
    mine, plot.layers = plot.layers, layers
    plot._settings.clear()
    plot._settings.update(settings)
    styles = [dict(layer._style) for layer in mine]
    places = [k for k, layer in enumerate(layers) if any(layer is o for o, _ in old)]
    if len(mine) == len(old) == len(places):
        for k, new, (layer, start) in zip(places, mine, old):
            layers[k] = new
            new._style.update({name: v for name, v in layer._style.items() if v != start.get(name)})       # what the user chose
    else:
        layers[:] = [layer for k, layer in enumerate(layers) if k not in places]
        at = places[0] if places else 0
        layers[at:at] = mine
    simulation._layers_of_mine = list(zip(mine, styles))
    if look[1] != first[1]:
        plot._ranges = list(look[1])
    plot._settings.update({name: v for name, v in look[0].items() if v != first[0].get(name)})
    simulation._first_look = look
    _put_sliders(simulation, plot)
    plot._version, plot._shape = version, shape
    if _about(plot) == was:
        plot._moved()
    else:
        plot._changed()


def _about(plot):
    """All that makes the page start afresh if it changes."""
    return repr(([layer.about() for layer in plot.layers], plot._settings, plot._ranges,
                 [(s.name, s.low, s.high, s.step, s.unit, s.choices) for s in plot.sliders.values()]))
