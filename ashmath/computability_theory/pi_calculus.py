"""The pi-calculus: programs that run at the same time and send each other names."""

import re
from itertools import permutations, product

from ..automata_theory.words import _count

__all__ = ["PiProcess"]

# A process is a tree:
#     ("sum", (conditions, action, process), ...)     one of these comes first. Without any it is 0
#     ("par", process, ...)  ("new", x, process)  ("rep", process)
# An action is ("tau",), ("out", x, names) or ("in", x, names), and the conditions are pairs of names that must be the same.
# A name is a text if it is free. Each name that is bound somewhere is a _Bound of its own, so none can be mixed up. A part that is copied
# gets new ones.
#
# What a program is like at some moment is (new names, threads): all "new" that aren't inside of something that waits come to the front,
# and the threads are sums and repetitions.


class _Bound:
    """A name that belongs to a "new" or a receiver."""

    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text


_NOTHING = ("sum",)


def _put(p, names):
    """Other names in place of these."""
    def of(x):
        return names.get(x, x)
    if not names:
        return p
    if p[0] == "sum":
        return ("sum", *((tuple((of(x), of(y)) for x, y in conditions), _put_action(action, of), _put(q, names))
                         for conditions, action, q in p[1:]))
    return ("new", of(p[1]), _put(p[2], names)) if p[0] == "new" else (p[0], *(_put(q, names) for q in p[1:]))


def _put_action(action, of):
    return action if action[0] == "tau" else (action[0], of(action[1]), tuple(map(of, action[2])))


def _bound(p):
    """All names that are bound in it."""
    found, todo = [], [p]
    while todo:
        p = todo.pop()
        if p[0] == "sum":
            for _, action, q in p[1:]:
                if action[0] == "in":
                    found += action[2]
                todo.append(q)
        else:
            if p[0] == "new":
                found.append(p[1])
            todo += p[2:] if p[0] == "new" else p[1:]
    return found


def _copy(p):
    return _put(p, {x: _Bound(x.text) for x in _bound(p)})


def _names(p):
    """All names that are used in it, also those that are bound."""
    found, todo = set(), [p]
    while todo:
        p = todo.pop()
        if p[0] == "sum":
            for conditions, action, q in p[1:]:
                found.update(x for pair in conditions for x in pair)
                if action[0] != "tau":
                    found.add(action[1])
                    if action[0] == "out":
                        found.update(action[2])
                todo.append(q)
        else:
            todo += p[2:] if p[0] == "new" else p[1:]
    return found


def _opened(p):
    """(new names, threads)."""
    news, threads, todo = [], [], [p]
    while todo:
        p = todo.pop()
        if p[0] == "par":
            todo += p[:0:-1]
        elif p[0] == "new":
            news.append(p[1])
            todo.append(p[2])
        elif p != _NOTHING:
            threads.append(p)
    return _needed(news, threads)


def _needed(news, threads):
    used = set().union(*map(_names, threads))
    return tuple(x for x in news if x in used), tuple(threads)


def _closed(state):
    news, threads = state
    p = threads[0] if len(threads) == 1 else ("par", *threads) if threads else _NOTHING
    for x in reversed(news):
        p = ("new", x, p)
    return p


# ---------------------------------------------------------------------------
# What can happen
# ---------------------------------------------------------------------------

def _offers(thread):
    """Everything that a thread can do by itself: (action, new names, the threads that are left)."""
    if thread[0] == "sum":
        for conditions, action, q in thread[1:]:
            if all(x == y for x, y in conditions):
                yield action, *_opened(q)
    else:
        news, threads = _opened(_copy(thread[1]))
        for k, one in enumerate(threads):
            for action, more, left in _offers(one):
                yield action, news + more, threads[:k] + left + threads[k + 1:] + (thread,)


def _meetings(threads):
    """What becomes of the threads when two of them talk, as (new names, threads)."""
    offers = [list(_offers(one)) for one in threads]
    for i, first in enumerate(offers):
        for j, second in enumerate(offers):
            if i == j:
                continue
            for (kind, *out), news, left in first:
                if kind != "out":
                    continue
                for (other, *to), more, right in second:
                    if other == "in" and out[0] == to[0] and len(out[1]) == len(to[1]):
                        names = dict(zip(to[1], out[1]))
                        rest = tuple(t for k, t in enumerate(threads) if k not in (i, j))
                        yield news + more, left + tuple(_put(t, names) for t in right) + rest
    for i, one in enumerate(threads):                      # inside of one copy, or between two copies
        if one[0] == "rep":
            a, b = _opened(_copy(one[1])), _opened(_copy(one[1]))
            for news, left in _meetings(a[1] + b[1]):
                yield a[0] + b[0] + news, left + threads


def _quiet(state):
    """All states after one step that nobody outside sees."""
    news, threads = state
    found = {}
    for k, one in enumerate(threads):
        for action, more, left in _offers(one):
            if action[0] == "tau":
                new = _needed(news + more, threads[:k] + left + threads[k + 1:])
                found.setdefault(_key(new), new)
    for more, left in _meetings(threads):
        new = _needed(news + more, left)
        found.setdefault(_key(new), new)
    return found


def _seen(state, names, fresh):
    """What somebody outside can see: {(what, the key of the state after it): that state}. Every input is tried with all these names, and with
    fresh ones. New names that are sent out become fresh ones too."""
    news, threads = state
    found = {}
    for k, one in enumerate(threads):
        for action, more, left in _offers(one):
            if action[0] == "tau" or action[1] in news or action[1] in more:
                continue
            rest, hidden = threads[:k] + left + threads[k + 1:], news + more
            kind, x, inputs = action
            if kind == "out":
                given = {}
                for y in inputs:
                    if y in hidden and y not in given:
                        given[y] = fresh[len(given)]
                new = _needed([y for y in hidden if y not in given], [_put(t, given) for t in rest])
                found[("out", x, tuple(given.get(y, y) for y in inputs)), _key(new)] = new
            else:
                for values in product(list(names) + list(fresh[:len(inputs)]), repeat=len(inputs)):
                    given = dict(zip(inputs, values))
                    new = _needed(hidden, [_put(t, given) if t in left else t for t in rest])
                    found[("in", x, values), _key(new)] = new
    return found


# ---------------------------------------------------------------------------
# One way to write processes that only differ in their bound names, or in the order of threads and sums
# ---------------------------------------------------------------------------

_MOST_ORDERS = 5040


def _key(state, depth=0, called=None):
    news, threads = state
    called = called or {}

    def all_keys(more):
        inside = {**called, **more}
        return tuple(sorted((_thread_key(t, depth + len(news), inside) for t in threads), key=repr))
    if not news:
        return (0, all_keys({}))
    # The new names come in an order where the result is the first one. To try fewer orders, look at where each name is used.
    colors = dict.fromkeys(news, 0)
    while True:
        looks = {x: (colors[x], all_keys({y: ("new", colors[y], x is y) for y in news})) for x in news}
        kinds = sorted(set(looks.values()), key=repr)
        better = {x: kinds.index(looks[x]) for x in news}
        if len(kinds) == len(set(colors.values())):
            break
        colors = better
    groups = [[x for x in news if better[x] == k] for k in range(len(kinds))]
    count = 1
    for group in groups:
        for k in range(len(group)):
            count *= k + 1
    orders = product(*map(permutations, groups)) if count <= _MOST_ORDERS else [groups]
    return (len(news), min((all_keys({x: ("bound", depth + k) for k, x in enumerate(x for group in order for x in group)})
                            for order in orders), key=repr))


def _thread_key(t, depth, called):
    def of(x):
        return called.get(x, x)
    if t[0] == "rep":
        return ("rep", _key(_opened(t[1]), depth, called))
    parts = []
    for conditions, action, q in t[1:]:
        pairs = tuple(sorted({tuple(sorted((of(x), of(y)), key=repr)) for x, y in conditions}, key=repr))
        inside, deeper = called, depth
        if action[0] == "in":
            inside = {**called, **{x: ("bound", depth + k) for k, x in enumerate(action[2])}}
            deeper = depth + len(action[2])
            action = ("in", of(action[1]), len(action[2]))
        elif action[0] == "out":
            action = _put_action(action, of)
        parts.append((pairs, action, _key(_opened(q), deeper, inside)))
    return ("sum", *sorted(parts, key=repr))


class PiProcess:
    """A process of Milner's pi-calculus, where programs that run at the same time send each other names of channels.

    Parameters
    ----------
    text : str
        The process. It can use

        ======================  ==============================================================================
        ``x<y>. P``             send the name y on the channel x, and then go on as P. Also ``x<y, z>`` and ``x<>``
        ``x(y). P``             receive a name on the channel x, call it y, and go on as P
        ``tau. P``              do something inside that nobody sees, and go on as P
        ``0``                   nothing more. ``x<y>`` alone is short for ``x<y>. 0``
        ``P | Q``               both at the same time
        ``P + Q``               one of the two, whichever can go on. Both start with an action
        ``new x. P``            a new name x that nobody else knows. Also ``new x, y. P``
        ``!P``                  as many copies of P as needed
        ``[x = y] P``           P, but only if x and y are the same name. P starts with an action
        ======================  ==============================================================================

        ``.``, ``!`` and ``new x.`` only reach as far as the next thing, so ``a<b>. P | Q`` is ``(a<b>. P) | Q``.

    Raises
    ------
    ValueError
        If the text can't be read.

    See Also
    --------
    LambdaTerm : Programs that do one thing after the other.
    TuringMachine : Another way to compute, which can do the same.

    Notes
    -----
    There is only one rule: ``x<z>. P | x(y). Q`` becomes P | Q with z in place of y. Since names of channels can be sent, processes can get to know each
    other on the way. With ``new`` two of them can share a secret. This is enough to compute everything.

    ``==`` asks if two processes only differ in bound names, the order of what stands around ``|`` and ``+``, or the place of a ``new``. is_bisimilar asks if nobody
    who talks to them can tell them apart, step by step (the early kind).

    ``==`` tries all orders of new names that look alike. With more than 7 of these it can miss that two processes are the same.

    Examples
    --------
    A server gives each client that asks a secret channel, and the client hears its answer there:

    >>> p = PiProcess("!ask(back). back<hello> | new r. ask<r>. r(x). print<x>")
    >>> for state in p.steps():
    ...     print(state)
    !ask(back).back<hello> | new r.ask<r>.r(x).print<x>
    new r.(r(x).print<x> | r<hello>) | !ask(back).back<hello>
    print<hello> | !ask(back).back<hello>

    Two ways to offer coffee and tea. In the second one it is decided too early which one you can get:

    >>> late, early = PiProcess("coin(). (coffee<> + tea<>)"), PiProcess("coin(). coffee<> + coin(). tea<>")
    >>> late.is_bisimilar(early)
    False
    """

    __slots__ = {"_state": ""}

    def __init__(self, text):
        if isinstance(text, PiProcess):
            self._state = text._state
        elif isinstance(text, str):
            self._state = _opened(_read(text))
        else:
            raise TypeError(f"a process is a text, not {type(text).__name__}")

    @classmethod
    def _of(cls, state):
        new = object.__new__(cls)
        new._state = state
        return new

    def __or__(self, other):
        """Both at the same time."""
        if not isinstance(other, (PiProcess, str)):
            return NotImplemented
        return PiProcess._of(_opened(("par", _closed(self._state), _copy(_closed(PiProcess(other)._state)))))

    def free_names(self):
        """The names that others can know, as a set."""
        return {x for t in self._state[1] for x in _names(t) if isinstance(x, str)}

    # ----- steps -----

    def next(self):
        """Everything that it can become in one step without anybody else, as a list of processes."""
        return [PiProcess._of(state) for state in _quiet(self._state).values()]

    def steps(self, count=20):
        """This process and what it becomes, step by step, as a list. If there is a choice, it takes the first one. It ends when nothing can
        happen, or after so many steps."""
        found, state = [self], self._state
        for _ in range(_count(count, "count")):
            state = next(iter(_quiet(state).values()), None)
            if state is None:
                break
            found.append(PiProcess._of(state))
        return found

    def _all(self, most):
        found, todo, ends = {_key(self._state): self._state}, [self._state], []
        for state in todo:
            coming = _quiet(state)
            if not coming:
                ends.append(state)
            for key, new in coming.items():
                if key not in found:
                    if len(found) >= most:
                        raise ValueError(f"it can become more than {most} different processes")
                    found[key] = new
                    todo.append(new)
        return todo, ends

    def reachable(self, most=10_000):
        """Everything that it can become in any number of steps, itself first. If there are more than most, this raises a ValueError."""
        return [PiProcess._of(state) for state in self._all(_count(most, "most", 1))[0]]

    def ends(self, most=10_000):
        """Everything that it can become where nothing more happens by itself.

            >>> PiProcess("x<a> | x<b> | x(y). y<>").ends()           # who comes first?
            [PiProcess('a<> | x<b>'), PiProcess('b<> | x<a>')]"""
        return [PiProcess._of(state) for state in self._all(_count(most, "most", 1))[1]]

    def actions(self):
        """What others can see it do next, as a list of (action, process). An input is shown with a new name, and so is a new name that it sends."""
        fresh = _fresh(self.free_names(), self._width())
        return [(f"{x}({', '.join(names)})" if kind == "in" else f"{x}<{', '.join(names)}>", PiProcess._of(state))
                for ((kind, x, names), _), state in _seen(self._state, (), fresh).items() if kind == "out" or names == fresh[:len(names)]]

    def _width(self):
        """How many names are sent or received at once, at most."""
        widest, todo = 1, list(self._state[1])
        while todo:
            p = todo.pop()
            if p[0] == "sum":
                for _, action, q in p[1:]:
                    widest = max(widest, len(action[2]) if len(action) > 1 else 0)
                    todo.append(q)
            else:
                todo += p[2:] if p[0] == "new" else p[1:]
        return widest

    # ----- comparing -----

    def is_bisimilar(self, other, weak=False, most=2000):
        """Can nobody tell them apart? Whatever one of them does, the other one can do as well, and then they are again alike.

        With weak=True steps that nobody sees don't count, so that only the rest has to fit. The answer is None if there are more than most pairs to
        compare."""
        other = PiProcess(other)
        width = max(self._width(), other._width())
        states, quiet, seen = {}, {}, {}

        def key_of(state):
            key = _key(state)
            states.setdefault(key, state)
            return key

        def quiet_steps(key):
            if key not in quiet:
                quiet[key] = [key_of(state) for state in _quiet(states[key]).values()]
            return quiet[key]

        def quiet_way(key):
            """All that it can become in any number of quiet steps."""
            found = {key: None}
            todo = [key]
            for one in todo:
                for new in quiet_steps(one):
                    if new not in found:
                        found[new] = None
                        todo.append(new)
                        if len(found) > most:
                            raise _TooMany
            return todo

        def moves(key, names, fresh):
            place = key, names, fresh
            if place not in seen:
                seen[place] = {}
                for (what, _), state in _seen(states[key], names, fresh).items():
                    seen[place].setdefault(what, []).append(key_of(state))
            return seen[place]

        def answers(key, what, names, fresh):
            """Everything that it can be after doing the same, where what is None for a quiet step."""
            if not weak:
                return quiet_steps(key) if what is None else moves(key, names, fresh).get(what, [])
            found = quiet_way(key)
            if what is None:
                return found
            return list(dict.fromkeys(last for one in found for new in moves(one, names, fresh).get(what, []) for last in quiet_way(new)))

        start = key_of(self._state), key_of(other._state)
        needs, used, todo = {}, {}, [start]
        listed, wrong = {start}, []
        try:
            for pair in todo:
                p, q = pair
                free = {x for key in pair for t in states[key][1] for x in _names(t) if isinstance(x, str)}
                names, fresh = tuple(sorted(free)), _fresh(free, width)
                needs[pair] = []
                for one, two, turned in ((p, q, False), (q, p, True)):
                    every = [(None, new) for new in quiet_steps(one)] + [
                        (what, new) for what, several in moves(one, names, fresh).items() for new in several]
                    for what, new in every:
                        options = {(a, new) if turned else (new, a) for a in answers(two, what, names, fresh)}
                        needs[pair].append(options)
                        if not options:
                            wrong.append(pair)
                        for option in options:
                            used.setdefault(option, set()).add(pair)
                            if option not in listed:
                                listed.add(option)
                                todo.append(option)
                if len(todo) > most:
                    return None
        except _TooMany:
            return None
        bad = set(wrong)                                   # take away pairs that can't be alike, until nothing changes
        while wrong:
            pair = wrong.pop()
            for before in used.get(pair, ()):
                if before not in bad and any(options <= bad for options in needs[before]):
                    bad.add(before)
                    wrong.append(before)
        return start not in bad

    def __eq__(self, other):
        return _key(self._state) == _key(other._state) if isinstance(other, PiProcess) else NotImplemented

    def __hash__(self):
        return hash(_key(self._state))

    def __str__(self):
        return _write(self._state)

    def __repr__(self):
        return f"PiProcess({str(self)!r})"

    def __reduce__(self):      # for pickle and copy
        return PiProcess, (str(self),)


class _TooMany(Exception):
    pass


def _fresh(names, count):
    """So many names that aren't used."""
    found, k = [], 1
    while len(found) < count:
        if f"_{k}" not in names:
            found.append(f"_{k}")
        k += 1
    return tuple(found)


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _read(text):
    tokens = re.findall(r"[^\W\d]\w*|\S", text) + [""]
    place = 0

    def problem():
        return ValueError(f"didn't expect {tokens[place]!r} in {text!r}" if tokens[place] else f"{text!r} ends too early")

    def need(token):
        nonlocal place
        if tokens[place] != token:
            raise problem()
        place += 1

    def name():
        nonlocal place
        token = tokens[place]
        if not token.isidentifier() or token in ("new", "tau"):
            raise problem()
        place += 1
        return token

    def names(end):
        nonlocal place
        found = []
        while tokens[place] != end:
            if found:
                need(",")
            found.append(name())
        place += 1
        return found

    def whole(around):
        nonlocal place
        parts = [choice(around)]
        while tokens[place] == "|":
            place += 1
            parts.append(choice(around))
        return parts[0] if len(parts) == 1 else ("par", *parts)

    def choice(around):
        nonlocal place
        start = place
        p = one(around)
        while tokens[place] == "+":
            if p[0] != "sum":
                raise ValueError(f"{' '.join(tokens[start:place])} is next to a +, so it must start with an action")
            place, start = place + 1, place + 1
            q = one(around)
            if q[0] != "sum":
                raise ValueError(f"{' '.join(tokens[start:place])} is next to a +, so it must start with an action")
            p += q[1:]
        return p

    def bind(some, around):
        new = {x: _Bound(x) for x in some}
        if len(new) < len(some):
            raise ValueError(f"the names {', '.join(some)} must be different")
        return tuple(new.values()), {**around, **new}

    def after(around):
        nonlocal place
        if tokens[place] != ".":
            return _NOTHING
        place += 1
        return one(around)

    def one(around):
        nonlocal place
        token = tokens[place]
        if token == "(":
            place += 1
            p = whole(around)
            need(")")
            return p
        if token == "0":
            place += 1
            return _NOTHING
        if token == "!":
            place += 1
            return "rep", one(around)
        if token == "new":
            place += 1
            some, inside = bind(names("."), around)
            if not some:
                raise ValueError(f"new needs a name in {text!r}")
            p = one(inside)
            for x in reversed(some):
                p = ("new", x, p)
            return p
        if token == "[":
            place += 1
            x = name()
            need("=")
            y = name()
            need("]")
            start = place
            p = one(around)
            if p[0] != "sum":
                raise ValueError(f"{' '.join(tokens[start:place])} is behind a condition, so it must start with an action")
            pair = around.get(x, x), around.get(y, y)
            return ("sum", *(((pair, *conditions), action, q) for conditions, action, q in p[1:]))
        if token == "tau":
            place += 1
            return "sum", ((), ("tau",), after(around))
        x = name()
        x = around.get(x, x)
        if tokens[place] == "<":
            place += 1
            sent = tuple(around.get(y, y) for y in names(">"))
            return "sum", ((), ("out", x, sent), after(around))
        need("(")
        some, inside = bind(names(")"), around)
        return "sum", ((), ("in", x, some), after(inside))
    try:
        p = whole({})
    except RecursionError:
        raise ValueError("the text has too many brackets inside each other") from None
    if tokens[place]:
        raise problem()
    return p


def _write(state):
    """The text. Bound names get a _ if they would be taken for something else."""
    free = {x for t in state[1] for x in _names(t) if isinstance(x, str)}
    called = {}

    def call(x, around):
        text, used = x.text, free | {called[y] for y in around}
        while text in used:
            text += "_"
        called[x] = text
        return text

    def of(x):
        return x if isinstance(x, str) else called[x]

    def whole(state, around):
        news, threads = state
        if not threads:
            return "0"
        # Each "new" goes only around those that use it, if it can.
        alone = []
        for k, t in enumerate(threads):
            mine = _names(t)
            alone.append([x for x in news if x in mine and not any(x in _names(u) for m, u in enumerate(threads) if m != k)])
        shared = [x for x in news if not any(x in mine for mine in alone)]
        if shared:
            first = _names_together(shared, threads)
            inside = [t for t in threads if _names(t) & first]
            outside = [t for t in threads if not _names(t) & first]
            own = [x for x in news if any(x in _names(t) for t in inside)]
            shown = [call(x, around) for x in own]
            text = " | ".join(thread(t, around + own, True) for t in inside)
            text = f"new {', '.join(shown)}.({text})" if len(inside) > 1 else f"new {', '.join(shown)}.{text}"
            if not outside:
                return text
            return f"{text} | {whole(([x for x in news if x not in own], outside), around)}"
        texts = []
        for t, mine in zip(threads, alone):
            shown = [call(x, around) for x in mine]
            text = thread(t, around + mine, bool(shown) or len(threads) > 1)
            texts.append((f"new {', '.join(shown)}." if shown else "") + text)
        return " | ".join(texts)

    def thread(t, around, tight):
        if t[0] == "rep":
            return "!" + tightly(t[1], around)
        texts = []
        for conditions, action, q in t[1:]:
            inside = around
            text = "".join(f"[{of(x)} = {of(y)}]" for x, y in conditions)
            if action[0] == "tau":
                text += "tau"
            elif action[0] == "out":
                text += f"{of(action[1])}<{', '.join(map(of, action[2]))}>"
            else:
                x, inside = of(action[1]), around + list(action[2])
                text += f"{x}({', '.join(call(y, inside[:len(around) + k]) for k, y in enumerate(action[2]))})"
            if _opened(q)[1]:
                text += "." + tightly(q, inside)
            texts.append(text)
        return f"({' + '.join(texts)})" if len(texts) > 1 and tight else " + ".join(texts)

    def tightly(p, around):
        """Something behind a dot."""
        news, threads = state = _opened(p)
        text = whole(state, around)
        if len(threads) > 1 and not (text.startswith("new ") and _one_block(text)):
            return f"({text})"
        return f"({text})" if not news and threads and threads[0][0] == "sum" and len(threads[0]) > 2 else text
    return whole(state, [])


def _names_together(shared, threads):
    """The names of a "new" that must share a bracket with the first one."""
    found = {shared[0]}
    while True:
        more = {x for x in shared if any(x in _names(t) and _names(t) & found for t in threads)}
        if more <= found:
            return found
        found |= more


def _one_block(text):
    """Does the bracket that opens first close at the very end?"""
    start = text.find("(", text.find("."))
    if text.find(".") + 1 != start:
        return False
    depth = 0
    for k in range(start, len(text)):
        depth += (text[k] == "(") - (text[k] == ")")
        if not depth:
            return k == len(text) - 1
    return False
