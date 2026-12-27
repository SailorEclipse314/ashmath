"""Terms with variables: putting terms in place of variables, making two terms equal, and which of two is simpler."""

# ---------------------------------------------------------------------------
# In the automatic prover and in a RewriteSystem, a variable is a whole number,
# and everything else is a tuple: ("f", s, t) is f(s, t), and ("e",) is a
# constant. Tuples with the same name but another length are different things.
#
# A dict {variable: term} says what to put in place of variables. The one that
# unify gives can have variables in its terms that are in the dict again.
# ---------------------------------------------------------------------------


def put(t, values):
    """The term with other terms in place of variables, which are followed until the end."""
    while type(t) is int:
        if t not in values:
            return t
        t = values[t]
    return t if len(t) == 1 else (t[0], *[put(part, values) for part in t[1:]])


def put_once(t, values):
    """The same, but what is put in is not looked at again."""
    if type(t) is int:
        return values.get(t, t)
    return t if len(t) == 1 else (t[0], *[put_once(part, values) for part in t[1:]])


def moved(t, by):
    """The term with other variables: each number is this much higher."""
    if type(t) is int:
        return t + by
    return t if len(t) == 1 else (t[0], *[moved(part, by) for part in t[1:]])


def _in_it(x, t, values):
    while type(t) is int:
        if t == x:
            return True
        if t not in values:
            return False
        t = values[t]
    return any(_in_it(x, part, values) for part in t[1:])


def unify(s, t, values):
    """Adds to values what makes s and t equal, in the most general way. False if nothing does."""
    while type(s) is int and s in values:
        s = values[s]
    while type(t) is int and t in values:
        t = values[t]
    if type(s) is int:
        if s != t:
            if type(t) is not int and _in_it(s, t, values):
                return False
            values[s] = t
        return True
    if type(t) is int:
        if _in_it(t, s, values):
            return False
        values[t] = s
        return True
    if s[0] != t[0] or len(s) != len(t):
        return False
    return all(unify(s[k], t[k], values) for k in range(1, len(s)))


def match(pattern, t, values):
    """Adds to values what turns the pattern into t. False if nothing does."""
    if type(pattern) is int:
        return values.setdefault(pattern, t) == t
    if type(t) is int or pattern[0] != t[0] or len(pattern) != len(t):
        return False
    return all(match(pattern[k], t[k], values) for k in range(1, len(pattern)))


def variables(t, found=None):
    """{variable: how many times it is in the term}, in order."""
    found = {} if found is None else found
    if type(t) is int:
        found[t] = found.get(t, 0) + 1
    else:
        for part in t[1:]:
            variables(part, found)
    return found


def size(t):
    """How many signs and variables a term has."""
    return 1 if type(t) is int else 1 + sum(map(size, t[1:]))


def places(t, path=()):
    """(path, part) for each part of a term that isn't a variable, from the outside in."""
    if type(t) is not int:
        yield path, t
        for k in range(1, len(t)):
            yield from places(t[k], path + (k,))


def put_at(t, path, new):
    """The term with another one at this place."""
    if not path:
        return new
    k = path[0]
    return t[:k] + (put_at(t[k], path[1:], new),) + t[k + 1:]


# ---------------------------------------------------------------------------
# Which of two terms is simpler
#
# An order must be such that no term can get simpler forever, and such that if s
# is greater than t, then it stays so with other terms in place of the variables
# and inside a larger term. Two terms can also be impossible to compare, such as
# x*y and y*x. Both orders below start from an order of the signs: rank.
# ---------------------------------------------------------------------------

class ByWeight:
    """Knuth and Bendix: the heavier term is greater. For equal weights the signs decide, from left to right.

    Every sign weighs 1. One function of one input can weigh nothing, if its rank is the highest."""

    def __init__(self, rank, weightless=None):
        self.rank, self.weightless = rank, weightless

    def weight(self, t):
        if type(t) is int:
            return 1
        return (0 if len(t) == 2 and t[0] == self.weightless else 1) + sum(map(self.weight, t[1:]))

    def greater(self, s, t):
        if s == t or type(s) is int:
            return False
        have, need = variables(s), variables(t)
        if any(have.get(x, 0) < n for x, n in need.items()):
            return False
        return self._after(s, t)

    def _after(self, s, t):
        """The same if s has each variable at least as often."""
        a, b = self.weight(s), self.weight(t)
        if a != b:
            return a > b
        if type(t) is int:                            # s is t inside weightless functions
            return type(s) is not int
        if type(s) is int:
            return False
        f, g = (s[0], len(s)), (t[0], len(t))
        if f != g:
            return self.rank(f) > self.rank(g)
        for p, q in zip(s[1:], t[1:]):
            if p != q:
                return self.greater(p, q)
        return False


class ByPath:
    """The path order: only the ranks of the signs count, and not how long a term is. So it can make x*(y + z)
    simpler by writing x*y + x*z."""

    def __init__(self, rank):
        self.rank, self.known = rank, {}

    def greater(self, s, t):
        if type(s) is int or s == t:
            return False
        if type(t) is int:
            return t in variables(s)
        found = self.known.get((s, t))
        if found is None:                             # without this it could take exponentially long
            if len(self.known) > 200000:
                self.known.clear()
            found = self.known[s, t] = self._greater(s, t)
        return found

    def _greater(self, s, t):
        if any(part == t or self.greater(part, t) for part in s[1:]):
            return True
        f, g = (s[0], len(s)), (t[0], len(t))
        if f != g:
            return self.rank(f) > self.rank(g) and all(self.greater(s, part) for part in t[1:])
        for k in range(1, len(s)):
            if s[k] != t[k]:
                return self.greater(s[k], t[k]) and all(self.greater(s, part) for part in t[k + 1:])
        return False


# ---------------------------------------------------------------------------
# Finding the rules that fit a term
# ---------------------------------------------------------------------------

class RuleTree:
    """Holds patterns, and finds those that a term is a case of, without going through all of them.

    The patterns are in a tree by their signs from left to right, so what starts the same is looked at once."""

    def __init__(self):
        self.top = {}

    def add(self, pattern, thing):
        node = self.top
        for sign in self._signs(pattern):
            node = node.setdefault(sign, {})
        node.setdefault(None, []).append((pattern, thing))

    def remove(self, pattern, thing):
        node = self.top
        for sign in self._signs(pattern):
            node = node[sign]
        node[None] = [pair for pair in node[None] if pair[1] is not thing]

    def _signs(self, t):
        if type(t) is int:
            return [0]                                # all variables look the same here
        signs = [(t[0], len(t))]
        for part in t[1:]:
            signs += self._signs(part)
        return signs

    def fitting(self, t):
        """(thing, values) for each pattern that t is a case of."""
        found = []
        self._down(self.top, (t, None), found)
        for pattern, thing in found:
            values = {}
            if match(pattern, t, values):
                yield thing, values

    def _down(self, node, todo, found):               # todo is a chain (term, the rest)
        while todo is not None:
            t, todo = todo
            skip = node.get(0)
            if type(t) is int:
                if skip is None:
                    return
                node = skip
                continue
            sign = node.get((t[0], len(t)))
            if skip is not None:
                if sign is None:
                    node = skip
                    continue
                self._down(skip, todo, found)
            elif sign is None:
                return
            node = sign
            for k in range(len(t) - 1, 0, -1):
                todo = (t[k], todo)
        found += node.get(None, ())


def simplified(t, rules, order, used=None):
    """The term after using rules for as long as one fits. rules is a RuleTree with (right side, is it always simpler)."""
    known = {}

    def down(t):
        if type(t) is int:
            return t
        if t in known:
            return known[t]
        start = t
        while type(t) is not int:
            t = (t[0], *map(down, t[1:])) if len(t) > 1 else t
            for thing, values in rules.fitting(t):
                new = put_once(thing[0], values)
                if thing[1] or order.greater(t, new):
                    if used is not None:
                        used.append(thing)
                    t = new
                    break
            else:
                break
        known[start] = t
        return t
    return down(t)
