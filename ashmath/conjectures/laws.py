"""Laws of a theory, such as inv(x*y) = inv(y)*inv(x), found by trying."""

from itertools import permutations, product
from time import monotonic

from ..core.float_functions import isqrt
from ..core.randomness import Random
from ..logic.first_order import _free, _put, _QUANTIFIERS, _write, FirstOrderFormula
from ..logic.models import all_models
from ..logic.structures import Structure
from ..proof_system import Theory
from ..proof_system.kernel import basic, same_form
from ..proof_system.theories import _closed, _signs
from .conjecture import Conjecture

__all__ = ["conjecture_laws"]

# ---------------------------------------------------------------------------
# Each term gets the list of its values in all examples, for all values of its
# variables. Two terms with the same list may be equal, so that is a guess.
# Only the first term of each value is used to make larger ones.
# ---------------------------------------------------------------------------

_LETTERS = ("x", "y", "z", "u", "v", "w")
_ROWS = 400                     # so many choices of values for the variables in one example at most
_ATOMS = 300                    # so many statements for the parts of "if p, then q" at most


# What the relations of the library mean for numbers. Going through the numbers in their definitions would take longer.
_QUICK = {
    "divides(d, n) <-> (exists k: n = d*k)": lambda d, n: n % d == 0 if d else n == 0,
    "prime(p) <-> p != 1 and (forall d: divides(d, p) -> d = 1 or d = p)": lambda p: p > 1 and all(p % d for d in range(2, isqrt(p) + 1)),
    "even(n) <-> divides(2, n)": lambda n: n % 2 == 0,
    "odd(n) <-> (exists k: n = 2*k + 1)": lambda n: n % 2 == 1,
}


class _Numbers:
    """The whole numbers 0, 1, 2, ... with the signs of a theory. For "there exists" and "for all" it only looks a bit further than
    the largest number in the formula."""

    def __init__(self, theory, meaning):
        self.signs = {"0": lambda: 0, "s": lambda a: a + 1, "+": lambda a, b: a + b, "*": lambda a, b: a * b,
                      "<=": lambda a, b: a <= b, "<": lambda a, b: a < b}
        self.signs.update(meaning)
        self.defined, self.known = {}, {}
        for name in theory.definitions:
            tree = theory[name]._tree
            while tree[0] == "forall":
                tree = tree[3]
            if tree[0] not in ("<->", "="):
                continue
            if _write(tree) in _QUICK:
                self.signs.setdefault(tree[1][1], _QUICK[_write(tree)])
            head = basic(tree[1]) if tree[0] == "<->" else tree[1]
            inputs = [t[1] for t in (head[2:] if head[0] in ("rel", "call") else ())]
            if head[1] not in meaning and all(t[0] == "name" for t in (head[2:] if head[0] in ("rel", "call") else ())):
                if head[1] not in self.signs:
                    self.defined[head[1]] = inputs, basic(tree[2]) if tree[0] == "<->" else tree[2]

    def value(self, name, inputs):
        if name in self.signs:
            return self.signs[name](*inputs)
        if name.isdigit() and not inputs:
            return int(name)
        key = name, inputs
        if key not in self.known:
            if name not in self.defined:
                raise ValueError(f"say what {name} means, as in meaning={{{name!r}: lambda x: ...}}")
            names, says = self.defined[name]
            now = dict(zip(names, inputs))
            self.known[key] = self.term(says, now) if says[0] in ("name", "call") else self.holds(says, now)
        return self.known[key]

    def term(self, t, now):
        if t[0] == "name":
            return now[t[1]] if t[1] in now else self.value(t[1], ())
        return self.value(t[1], tuple(self.term(part, now) for part in t[2:]))

    def holds(self, tree, now):
        op = tree[0]
        if op == "=":
            return self.term(tree[1], now) == self.term(tree[2], now)
        if op == "rel":
            return bool(self.value(tree[1], tuple(self.term(t, now) for t in tree[2:])))
        if op in _QUANTIFIERS:
            some = (self.holds(tree[3], {**now, tree[1]: k}) for k in range(max(now.values(), default=0) + 3))
            return all(some) if op == "forall" else any(some)
        if op == "not":
            return not self.holds(tree[1], now)
        if op == "and":
            return all(self.holds(part, now) for part in tree[1:])
        if op == "or":
            return any(self.holds(part, now) for part in tree[1:])
        if op == "->":
            return not self.holds(tree[1], now) or self.holds(tree[2], now)
        if op == "<->":
            return self.holds(tree[1], now) == self.holds(tree[2], now)
        return op == "true"


class _Finite:
    """The same for a finite Structure."""

    def __init__(self, structure):
        self.structure = structure

    def value(self, name, inputs):
        if inputs:
            return self.structure._operation(name)(*inputs)
        found = self.structure._constant(name)
        if found is None:
            raise ValueError(f"the structure has no meaning for {name}")
        return found[0]

    def relation(self, name):
        return self.structure._relation(name)


class _Examples:
    """All the rows: an example with a value for each variable."""

    def __init__(self, letters):
        self.letters, self.parts = letters, []        # (example, [values of all letters])

    def add(self, example, items):
        n, k = len(items), len(self.letters)
        if n ** k <= _ROWS:
            rows = list(product(items, repeat=k))
        else:
            chance = Random(1)
            few = items[:max(2, int(_ROWS ** (1 / k)) // 2 + 1)]
            rows = list(dict.fromkeys(list(product(few, repeat=k)) + [tuple(chance.choice(items) for _ in range(k)) for _ in range(_ROWS)]))[:_ROWS]
        self.parts.append((example, rows))

    def letter(self, k):
        return tuple(row[k] for _, rows in self.parts for row in rows)

    def term(self, name, inputs):
        """The values of f(a, b), from those of a and b."""
        found, start = [], 0
        for example, rows in self.parts:
            end = start + len(rows)
            if inputs:
                found += [example.value(name, now) for now in zip(*(values[start:end] for values in inputs))]
            else:
                found += [example.value(name, ())] * len(rows)
            start = end
        return tuple(found)

    def relation(self, name, inputs):
        """The rows where R(a, b) holds, as the bits of a number."""
        bits, start = 0, 0
        for example, rows in self.parts:
            holds = example.relation(name) if isinstance(example, _Finite) else lambda *now: example.value(name, now)
            for k, now in enumerate(zip(*(values[start:start + len(rows)] for values in inputs)), start):
                if holds(*now):
                    bits |= 1 << k
            start += len(rows)
        return bits

    def __len__(self):
        return sum(len(rows) for _, rows in self.parts)


# ----- making terms simpler with the laws so far -----

def _size(t):
    return 1 if t[0] == "name" else 1 + sum(map(_size, t[2:]))


def _count(t, found):
    if t[0] == "name":
        found[t[1]] = found.get(t[1], 0) + 1
    else:
        for part in t[2:]:
            _count(part, found)
    return found


def _rank(t):
    """What comes first when two terms have the same value: the smaller one, and then by the letters."""
    return _size(t), _text(t)


def _text(t):
    return (0, _LETTERS.index(t[1]) if t[1] in _LETTERS else -1, t[1]) if t[0] == "name" else (1, len(t), t[1]) + tuple(map(_text, t[2:]))


def _match(pattern, t, letters, found):
    if pattern[0] == "name":
        if pattern[1] in letters:
            return found.setdefault(pattern[1], t) == t
        return pattern == t
    return t[0] == "call" and t[1] == pattern[1] and len(t) == len(pattern) and \
        all(_match(p, part, letters, found) for p, part in zip(pattern[2:], t[2:]))


def _filled(t, found):
    if t[0] == "name":
        return found.get(t[1], t)
    return ("call", t[1], *(_filled(part, found) for part in t[2:]))


def _is_variable(t, letters):
    return t[0] == "name" and t[1] in letters


class _Simplifier:
    """Uses equations from the larger side to the smaller one, as long as something changes. Brackets are multiplied out."""

    def __init__(self, letters):
        self.letters, self.rules, self.known, self.ways = letters, {}, {}, {}
        self.either_way, self.moving, self.over = set(), set(), set()      # f(x, y) = f(y, x), f(f(x, y), z) = f(x, f(y, z)), (f, g) if f goes over g

    def add(self, a, b, opens=False):
        """With opens, a is always turned into b, though b is larger."""
        x, y, z = (("name", letter) for letter in (sorted(self.letters) + ["", ""])[:3])
        if _tidy_pair(a, b) in (_tidy_pair(("call", a[1], x, y), ("call", a[1], y, x)) if a[0] == "call" else (),):
            self.either_way.add(a[1])
            self.ways = {}
        self._rule(a, b, opens)
        if a[0] == "call" and len(a) == 4 and len(self.letters) > 2:
            f = a[1]

            def of(p, q):
                return ("call", f, p, q)
            if _tidy_pair(a, b) in (_tidy_pair(of(of(x, y), z), of(x, of(y, z))), _tidy_pair(of(x, of(y, z)), of(of(x, y), z))):
                self.moving.add(f)
                if f in self.either_way:              # with these three, all orders become the same
                    self._rule(of(x, of(y, z)), of(y, of(x, z)))
                if self.simple(of(x, x)) == x:
                    self._rule(of(x, of(x, y)), of(x, y))
                    self._rule(of(x, of(y, x)), of(x, y))
        self.known = {}

    def _rule(self, a, b, opens=False):
        for left, right in ((a, b),) if opens else ((a, b), (b, a)):
            if left[0] == "call" and set(_count(right, {})) & self.letters <= set(_count(left, {})):
                for way in self.variants(left):
                    self.rules.setdefault(left[1], []).append((way, right, opens))
        self.known = {}

    def variants(self, t):
        """The term with the inputs of f(x, y) = f(y, x) both ways, for all such f in it."""
        if t[0] == "name":
            return [t]
        if t not in self.ways:
            found = [("call", t[1], *parts) for parts in product(*map(self.variants, t[2:]))]
            if t[1] in self.either_way:
                found += [("call", t[1], b, a) for _, _, a, b in found]
            self.ways[t] = list(dict.fromkeys(found))
        return self.ways[t]

    def simple(self, t, extra=()):
        """extra has pairs of terms that are equal just here, with letters that aren't variables."""
        if not extra and t in self.known:
            return self.known[t]
        first = t
        for _ in range(100):
            if t[0] == "call":
                t = ("call", t[1], *(self.simple(part, extra) for part in t[2:]))
            better = next((b for a, b in extra if a == t), None)
            if better is None and t[0] == "call" and _size(t) < 40:
                here = _rank(t)
                for left, right, opens in self.rules.get(t[1], ()):
                    found = {}
                    if _match(left, t, self.letters, found):
                        new = _filled(right, found)
                        if opens or _rank(new) < here:
                            better = new
                            break
            if better is None:
                break
            t = better
        if not extra:
            self.known[first] = t
        return t


def _tidy_pair(a, b):
    """An equation with its letters in the order they come."""
    return _tidy(("=", a, b), ())[0]


# ----- guessing -----

class _Guesser:

    def __init__(self, signs, letters, size, conditions, examples, end):
        self.signs, self.letters, self.size, self.conditions = signs, letters, size, conditions
        self.examples, self.end = examples, end
        self.first = {}                               # {values: the first term with them}
        self.simplifier = _Simplifier(set(letters))

    def equations(self):
        """Pairs of terms that are equal in all examples, without those that follow from the ones before by putting in and rewriting."""
        found, values = [], {}
        by_size = self.by_size = {1: []}
        for k, x in enumerate(self.letters):
            by_size[1].append((("name", x), self.examples.letter(k)))
        for kind, name, _ in self.signs:
            if kind == "constant":
                by_size[1].append((("name", name), self.examples.term(name, ())))
        for size in range(1, self.size + 1):
            if size == min(4, self.size):
                found += self._usual()
            new = by_size.get(size, []) if size == 1 else self._larger(size, by_size)
            kept = []
            for t, value in new:
                if monotonic() > self.end:
                    return found
                other = self.first.get(value)
                if other is None:
                    self.first[value] = t
                    values[t] = value
                    kept.append((t, value))
                elif self.simplifier.simple(t) != self.simplifier.simple(other):
                    found.append((t, other))
                    self.simplifier.add(t, other)
            by_size[size] = kept
        return found

    def _usual(self):
        """Laws like x*(y + z) = x*y + x*z and inv(x*y) = inv(y)*inv(x). They have a large side, so they are tried first."""
        x, y, z = (("name", letter) for letter in (self.letters + ("", ""))[:3])
        found, functions = [], [(name, inputs) for kind, name, inputs in self.signs if kind == "function"]

        def of(f, *parts):
            return ("call", f, *parts)
        for f, inputs in functions:
            for g, two in functions:
                if two != 2 or f == g or len(self.letters) < inputs + 1:
                    continue
                if inputs == 1:
                    pairs = [(of(f, of(g, x, y)), of(g, of(f, x), of(f, y))), (of(f, of(g, x, y)), of(g, of(f, y), of(f, x)))]
                elif inputs == 2 and self.size > 4:
                    pairs = [(of(f, x, of(g, y, z)), of(g, of(f, x, y), of(f, x, z))), (of(f, of(g, x, y), z), of(g, of(f, x, z), of(f, y, z)))]
                else:
                    continue
                for a, b in pairs:
                    if self._value(a) == self._value(b) and self.simplifier.simple(a) != self.simplifier.simple(b):
                        found.append((a, b))
                        opens = (g, f) not in self.simplifier.over
                        if opens:
                            self.simplifier.over.add((f, g))
                        self.simplifier.add(a, b, opens)
        return found

    def _value(self, t):
        if t[0] == "name":
            return self.examples.letter(self.letters.index(t[1])) if t[1] in self.letters else self.examples.term(t[1], ())
        return self.examples.term(t[1], [self._value(part) for part in t[2:]])

    def _larger(self, size, by_size):
        """All terms of this size made of the kept ones, those with more different variables first."""
        made = []
        for kind, name, inputs in self.signs:
            if kind != "function":
                continue
            for sizes in product(range(1, size), repeat=inputs):
                if sum(sizes) == size - 1:
                    for parts in product(*(by_size.get(n, ()) for n in sizes)):
                        made.append((("call", name, *(t for t, _ in parts)), [value for _, value in parts]))
        made.sort(key=lambda pair: self._order(pair[0]))
        for t, inputs in made:
            if monotonic() > self.end:
                return
            yield t, self.examples.term(t[1], inputs)

    def _order(self, t):
        """Those with many variables first, and then those where the variables come in order, so that x*y*z is before y*(x*z)."""
        names = [x for x in _in_order(t, {}) if x in self.letters]
        return -len(names), names != list(self.letters[:len(names)]), _text(t)

    def statements(self):
        """Statements R(a, b), and "if p then q", as trees with free variables."""
        full = (1 << len(self.examples)) - 1
        limit = max(min(self.size - 1, 3), self.size - 2, 1)
        terms = [pair for size in range(1, limit + 1) for pair in self.by_size.get(size, ())]
        atoms = []
        for kind, name, inputs in self.signs:
            if kind != "relation":
                continue
            for parts in product(terms, repeat=inputs):
                if sum(_size(t) for t, _ in parts) <= self.size + 1:
                    atoms.append((("rel", name, *(t for t, _ in parts)), self.examples.relation(name, [value for _, value in parts])))
                if monotonic() > self.end:
                    return []
        for k, (a, values_a) in enumerate(terms):
            for b, values_b in terms[:k]:
                if _size(a) + _size(b) <= self.size + 1:
                    atoms.append((("=", a, b), sum(1 << i for i, (p, q) in enumerate(zip(values_a, values_b)) if p == q)))
        atoms.sort(key=lambda pair: (self._weight(pair[0]), -len(self._letters_of(pair[0])), _statement_text(pair[0])))
        atoms = [(_facing(a), bits) for a, bits in atoms]
        found = []
        always = [(a, bits) for a, bits in atoms if bits == full]
        for a, _ in always:
            if not self._follows((), a, found, []):
                found.append(((), a))
        rest = [(a, bits) for a, bits in atoms if 0 < bits < full]
        if self.conditions:
            found += self._implications(rest, found)
        return found

    @staticmethod
    def _weight(tree):
        return sum(map(_size, tree[1 if tree[0] == "=" else 2:]))

    def _letters_of(self, *trees):
        return set().union(*(_free(tree) for tree in trees if tree)) & set(self.letters)

    def _implications(self, atoms, before):
        found = []
        heads = {}
        for a, bits in atoms:
            heads.setdefault(bits, []).append(a)
        atoms = [(a, bits) for a, bits in atoms if not self._names_something(a)]
        atoms = atoms[:_ATOMS]
        ifs = [((a,), bits) for a, bits in atoms]
        if self.conditions > 1:
            small = [(a, bits) for a, bits in atoms if self._weight(a) <= 3]
            ifs += [((a, b), p & q) for k, (b, q) in enumerate(small) for a, p in small[:k] if p & q and p & q != p and p & q != q]
        pairs = []
        for given, p in ifs:
            for q, thens in heads.items():
                if not p & ~q:
                    for then in thens:
                        if then not in given:
                            pairs.append((sum(map(self._weight, given)) + self._weight(then), len(given), given, then))
            if monotonic() > self.end:
                break
        pairs.sort(key=lambda pair: (pair[0], pair[1], -len(self._letters_of(*pair[2], pair[3])), *map(_statement_text, pair[2]), _statement_text(pair[3])))
        for _, _, given, then in pairs:
            if monotonic() > self.end:
                break
            if self._letters_of(then) - self._letters_of(*given) and len(given) > 1:
                continue
            if not self._follows(given, then, before, found):
                found.append((given, then))
        return found

    def _names_something(self, a):
        """Is it like x = y*z? With that as a condition, x could be left out."""
        return a[0] == "=" and any(_is_variable(p, self.letters) and p[1] not in _count(q, {}) for p, q in (a[1:], a[:0:-1]))

    def _follows(self, given, then, before, found):
        """Does it come from the given ones and the statements so far, by putting in and rewriting in a few steps?"""
        letters, extra = set(self.letters), []

        def simple(tree):
            parts = [self.simplifier.simple(t, extra) for t in tree[1 if tree[0] == "=" else 2:]]
            if tree[0] == "=":
                return ("=", *sorted(parts, key=_rank))
            return ("rel", tree[1], *parts)

        def same(tree):
            return tree[0] == "=" and tree[1] == tree[2]
        functions = [name for kind, name, inputs in self.signs if kind == "function" and inputs == 1]
        known = {simple(a) for a in given} | set(given)
        known |= {simple(("=", *(("call", name, t) for t in a[1:]))) for a in given if a[0] == "=" for name in functions}
        for _ in range(3):                            # what the statements so far give from what is known
            for a in sorted(known, key=_statement_text):
                a = simple(a)
                if a[0] == "=" and not same(a):       # from now on, its larger side is the same as the smaller one
                    extra.append((a[2], a[1]))
            known |= {simple(a) for a in known}
            goal = simple(then)
            if same(goal) or goal in known:
                return True
            new = set()
            for ifs, q in before + found:
                if any(p[0] == "rel" and all(p[:2] != a[:2] for a in known) for p in ifs):
                    continue
                for match in self._matches(ifs, known, letters):
                    if any(_match_all(way, goal, letters, dict(match)) for way in self._ways(q)):
                        return True
                    if set(_free(q)) & letters <= set(match):
                        new.add(simple(_filled_tree(q, match)))
                    if len(new) > 200:
                        break
            new = {a for a in new - known if not same(a) and self._weight(a) <= 2 * self.size}
            if not new or len(known) > 60:
                break
            known |= new
        return False

    def _ways(self, tree):
        """The same statement with sides or inputs swapped where that makes no difference."""
        start = 1 if tree[0] == "=" else 2
        found = [tree[:start] + parts for parts in product(*map(self.simplifier.variants, tree[start:]))]
        return found + [("=", b, a) for _, a, b in found] if tree[0] == "=" else found

    def _matches(self, patterns, known, letters):
        ways = [{}]
        for pattern in patterns:
            following = []
            for way in ways:
                if len(following) > 200:
                    break
                for a in known:
                    if a[0] != pattern[0]:
                        continue
                    for turned in self._ways(a):
                        now = dict(way)
                        if _match_all(pattern, turned, letters, now):
                            following.append(now)
            ways = following
        return ways


def _facing(tree):
    """x = e in place of e = x."""
    return ("=", tree[2], tree[1]) if tree[0] == "=" and tree[1][0] == "name" and tree[1][1] not in _LETTERS else tree


def _match_all(pattern, tree, letters, found):
    if pattern[0] != tree[0] or pattern[0] == "rel" and pattern[1] != tree[1] or len(pattern) != len(tree):
        return False
    start = 1 if pattern[0] == "=" else 2
    return all(_match(p, t, letters, found) for p, t in zip(pattern[start:], tree[start:]))


def _filled_tree(tree, found):
    start = 1 if tree[0] == "=" else 2
    return tree[:start] + tuple(_filled(t, found) for t in tree[start:])


def _statement_text(tree):
    return (tree[0], tree[1] if tree[0] == "rel" else "") + tuple(map(_text, tree[1 if tree[0] == "=" else 2:]))


# ----- the same statement in other words -----

def _law(given, then):
    """The formula "if all given, then this"."""
    if not given:
        return then
    return ("->", given[0] if len(given) == 1 else ("and", *given), then)


def _in_order(tree, found):
    """The names in the order they come."""
    if tree[0] == "name":
        found.setdefault(tree[1])
    else:
        for part in tree[1:]:
            if isinstance(part, tuple):
                _in_order(part, found)
    return found


def _tidy(tree, constants):
    """With x, y, z, ... for its free variables in the order they come."""
    names = [x for x in _in_order(tree, {}) if x not in constants and not x.isdigit()]
    if len(names) > len(_LETTERS):
        return tree, names
    turned = {x: ("name", f"{x}_") for x in names}
    back = {f"{x}_": ("name", letter) for x, letter in zip(names, _LETTERS)}
    return _put(_put(tree, turned), back), list(_LETTERS[:len(names)])


def _turned(tree):
    """The formula with each equation in it both ways."""
    if tree[0] == "=":
        return [tree, ("=", tree[2], tree[1])]
    if tree[0] in ("and", "->", "or", "not", "<->"):
        return [(tree[0], *parts) for parts in product(*map(_turned, tree[1:]))]
    return [tree]


def _forms(tree, constants):
    """What two statements "for all x, y, ...: ..." have in common if they only differ in their letters and the sides of equations."""
    while tree[0] == "forall" and tree[2] is None:
        tree = tree[3]
    tree, found = basic(tree), []
    if tree[0] == "->" and tree[1][0] == "and" and len(tree[1]) == 3:
        ways = [tree, ("->", ("and", tree[1][2], tree[1][1]), tree[2])]
    else:
        ways = [tree]
    parts = [part for way in ways for part in (way[1:] if way[0] == "and" else (way,))]
    for part in parts:
        if len(str(part)) < 2000:
            found.append(min((_tidy(way, constants)[0] for way in _turned(part)), key=repr))
    return found


def _known(theory):
    """{form: (name, the Theorem)} of everything in the theory, and in the library if all axioms of a theory there hold here."""
    from ..formal_mathematics import formal_library
    found, here = {}, {}
    for t in theory._entries.values():
        here[same_form(t._tree)] = t.name
        if t.kind != "schema":
            for form in _forms(t._tree, theory._constants):
                found.setdefault(form, (t.name, t))
    library = formal_library()
    for name in library:
        place, entries = name, []
        while place:
            entries = [*library._entries[place].values(), *entries]
            place = library._sources[place].base
        given = [entry for entry in entries if entry.kind in ("axiom", "schema")]
        if given and all(same_form(entry._tree) in here for entry in given):
            constants = {c for source in library._sources.values() for c in source.constants} & theory._constants
            for entry in library._entries[name].values():
                if entry.kind == "theorem":
                    for form in _forms(entry._tree, constants):
                        found.setdefault(form, (f"{entry.name} in {name}", entry))
    return found


# ----- all together -----

def conjecture_laws(theory, signs=None, size=5, variables=3, conditions=0, examples=None, meaning=None, seconds=20):
    """Guess laws of a theory from examples, throw out those with a counterexample, and try to prove the rest.

    Parameters
    ----------
    theory : Theory or str
        The theory, or the short name of one in the library, such as "groups".
    signs : str or list of str, optional
        The signs to make statements with, as in ``"* inv e"``. Without it, all that the theory has.
    size : int, optional
        How many signs and variables a side of an equation can have. ``x*(y + z)`` has 5. Each step up takes many times longer.
    variables : int, optional
        How many different variables there can be, at most 6.
    conditions : int, optional
        0 for equations and relations, such as ``x <= x + y``. With 1 there are also statements "if p, then q", and with 2 they can have
        two conditions, as in "if x <= y and y <= z, then x <= z".
    examples : list of Structure, optional
        Where the axioms hold. Without it, ashmath looks for some itself. For a theory with induction it takes the
        numbers 0, 1, 2, ...
    meaning : dict, optional
        For a theory with induction, what its own signs mean, as Python functions: ``{"f": lambda n: 2*n}``. Those with a definition, and
        ``0``, ``s``, ``+`` and ``*``, are known.
    seconds : float, optional
        About how long to look for proofs and counterexamples. One proof gets at most an eighth of it.

    Returns
    -------
    list of Conjecture
        The laws, small ones first. Each is proven or open. What follows from the laws before it, by putting something in for the
        variables, is left out.

    Raises
    ------
    ValueError
        If there is no such sign, no example is found, or an example doesn't fit the axioms.

    See Also
    --------
    Conjecture : What you get.
    Theory.follows : Tries to prove one statement.
    formal_library : Where it looks if a law is known.
    find_congruences : Guesses about the coefficients of a series.
    find_series_relations : Guesses equations between series.

    Notes
    -----
    ``c.known_as`` says what a law is called in the theory or the library, and ``c.is_new`` is True if it isn't there.

    It starts with small finite structures, which find_model gives. If a guess has no quick proof, it looks for a larger structure where it is false.
    That one becomes an example too, and the guessing starts again. So commutative groups alone don't make it think that all groups are commutative.

    A law that was proven helps with the next ones. ``print(c.theorem)`` shows the proof, where these laws have their own text as a name, without commas.

    Examples
    --------
    >>> for c in conjecture_laws(Theory.groups()):
    ...     print(c.statement, "|", c.known_as)
    inv(e) = e | inverse of e in groups
    forall x: inv(inv(x)) = x | inverse of the inverse in groups
    forall x: e*x = x | left identity
    forall x: x*e = x | right identity in groups
    forall x, y: inv(x*y) = inv(y)*inv(x) | socks and shoes in groups
    forall x: x*inv(x) = e | right inverse in groups
    forall x: inv(x)*x = e | left inverse
    forall x, y, z: x*y*z = x*(y*z) | associative

    With conditions, and only what isn't in the library:

    >>> [c for c in conjecture_laws("groups", "* e", conditions=1) if c.is_new]
    [<proven: forall x, y: x*y = x -> y = e>, <proven: forall x, y: x*y = y -> x = e>, <proven: forall x, y: x*y = e -> y*x = e>]
    """
    from ..formal_mathematics import formal_theory
    if isinstance(theory, str):
        theory = formal_theory(theory)
    if not isinstance(theory, Theory):
        raise TypeError("conjecture_laws needs a Theory, or the name of one in the library")
    for value, name, least, most in ((size, "size", 1, 15), (variables, "variables", 1, 6), (conditions, "conditions", 0, 2)):
        if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
            raise ValueError(f"{name} must be a whole number from {least} to {most}")
    used = _chosen(theory, signs)
    letters = tuple(x for x in _LETTERS if x not in theory._constants)[:variables]
    has_induction = bool(theory._schemas())
    table = _Examples(letters)
    if has_induction and examples is None:
        numbers = _Numbers(theory, meaning or {})
        table.add(numbers, list(range(5)) + [7, 10, 12])
        _check_numbers(theory, numbers)
    else:
        if meaning:
            raise ValueError("meaning is for a theory with induction, so give examples")
        for S in _small_models(theory) if examples is None else examples:
            _add_structure(table, S, theory)
    if not table.parts:
        raise ValueError(f"there is no small example of {theory.name}, so give some")
    known, work, sure, no, slow = _known(theory), theory.extend(theory.name), {}, set(), set()
    end = monotonic() + seconds                       # reading the library doesn't count
    while True:
        guesser = _Guesser(used, letters, size, conditions, table, max(end, monotonic() + max(seconds, 5)))
        laws = [((), ("=", a, b)) for a, b in guesser.equations()] + guesser.statements()
        found, seen, again = [], set(), False
        for given, then in laws:
            tree, names = _tidy(_law(given, then), theory._constants)
            form = _forms(tree, theory._constants)[0]
            if form not in sure:
                sure[form] = _proven(work, known, form, _closed(tree, names), len(table), end, seconds / 40)
            c = sure[form]
            if form in seen:
                continue
            seen.add(form)
            if c is None:
                if not has_induction and form not in no:
                    no.add(form)
                    S = _larger_model(theory, _closed(tree, names), end, seconds / 10)
                    if S is not None:
                        _add_structure(table, S, theory)
                        sure = {key: value for key, value in sure.items() if value is not None}
                        again = True
                        break
                if form not in slow:                  # it seems to be true, so look for a proof for longer
                    slow.add(form)
                    c = sure[form] = _proven(work, known, form, _closed(tree, names), len(table), end, seconds / 8)
            if c is None:
                formula = FirstOrderFormula._of(_closed(tree, names))
                c = Conjecture._make(str(formula), _holds_in(formula), len(table.parts) if not has_induction else len(table))
            found.append(c)
        if not again:
            return found


def _chosen(theory, signs):
    """The signs to use, as (kind, name, number of inputs)."""
    there = set()
    for t in theory._entries.values():
        if t.kind == "theorem":                       # it can be about any map f
            continue
        there |= {sign for sign in _signs(t._tree) if t.kind != "schema" or sign[:2] != ("relation", t._letter)}
    there = {sign for sign in there if not (sign[0] == "relation" and sign[1] == "=")}
    if signs is None:
        return sorted(there, key=lambda sign: (sign[0] != "constant", sign[0] == "relation", sign[2], sign[1]))
    found = []
    for name in signs.split() if isinstance(signs, str) else signs:
        some = [sign for sign in sorted(there) if sign[1] == name]
        if not some:
            raise ValueError(f"{theory.name} has no sign {name!r}. It has {', '.join(sorted({sign[1] for sign in there}))}")
        found += some
    return found


def _small_models(theory):
    """Finite structures with the axioms, as many small ones as there are in a short time."""
    axioms = [t.statement for t in theory._entries.values() if t.kind != "theorem"]
    for S in _ready_made(theory):
        try:
            fits = all(S.holds(axiom) for axiom in axioms)
        except ValueError:                            # a sign has no meaning in it
            continue
        if fits:
            yield S
    start = monotonic()
    for n in range(1, 5):
        for k, S in enumerate(all_models(axioms, n)):
            yield S
            if k == 15 or monotonic() - start > 1:
                break
        if monotonic() - start > 0.3 and n > 1:
            return


def _with_definitions(theory, items, meaning):
    """A structure that also has the relations that the theory defines with "for all x, y: R(x, y) <-> ..."."""
    for name in theory.definitions:
        tree, S = theory[name]._tree, Structure(items, meaning)
        while tree[0] == "forall":
            tree = tree[3]
        if tree[0] != "<->":
            continue
        head, says = basic(tree[1]), FirstOrderFormula._of(tree[2])
        inputs = [t[1] for t in head[2:]]
        meaning = {**meaning, head[1]: {now for now in product(items, repeat=len(inputs)) if S.holds(says, dict(zip(inputs, now)))}}
    return Structure(items, meaning)


def _ready_made(theory):
    """Two well-known structures that are too large to find quickly, if they fit: the ways to move three things, and small matrices."""
    names = {name for t in theory._entries.values() if t.kind in ("axiom", "assumed") for _, name, _ in _signs(t._tree)}
    if names <= {"*", "e", "inv"}:
        moves = list(permutations(range(3)))
        yield _with_definitions(theory, moves, {"*": lambda a, b: tuple(a[k] for k in b), "e": (0, 1, 2), "inv": lambda a: tuple(a.index(k) for k in range(3))})
    if names <= {"+", "*", "-", "0", "1"}:            # (a, b, d) is the matrix with a b above 0 d
        yield _with_definitions(theory, list(product(range(3), repeat=3)), {
            "+": lambda p, q: tuple((a + b) % 3 for a, b in zip(p, q)), "-": lambda p: tuple(-a % 3 for a in p), "0": (0, 0, 0), "1": (1, 0, 1),
            "*": lambda p, q: (p[0]*q[0] % 3, (p[0]*q[1] + p[1]*q[2]) % 3, p[2]*q[2] % 3)})


def _larger_model(theory, tree, end, most):
    """A structure where the axioms hold and this doesn't. If one size takes more than so many seconds, it stops, because the next one takes about ten times longer."""
    statement = FirstOrderFormula._of(tree)
    for n in range(1, 9):
        start = monotonic()
        if start > end:
            return None
        S = theory.counterexample(statement, n)
        if S is not None:
            return S
        if monotonic() - start > most:
            return None
    return None


def _add_structure(table, S, theory):
    if not isinstance(S, Structure):
        raise TypeError("the examples must be a list of Structure")
    for t in theory._entries.values():
        if t.kind in ("axiom", "assumed", "definition") and not S.holds(t.statement):
            raise ValueError(f"{t.name} doesn't hold in {S!r}")
    table.add(_Finite(S), list(S.items))


def _check_numbers(theory, numbers):
    for t in theory._entries.values():
        if t.kind in ("axiom", "assumed"):
            tree, names = t._tree, []
            while tree[0] == "forall":
                names.append(tree[1])
                tree = tree[3]
            if not all(numbers.holds(basic(tree), dict(zip(names, now))) for now in product(range(4), repeat=len(names))):
                raise ValueError(f"{t.name} doesn't hold for the numbers 0, 1, 2, ..., so say in meaning what its signs mean, or give examples")


def _holds_in(formula):
    def holds(S):
        if not isinstance(S, Structure):
            raise TypeError("a law can be tested with a Structure")
        return S.holds(formula)
    return holds


def _proven(work, known, form, tree, tested, end, each):
    """The Conjecture with its proof, or None."""
    formula = FirstOrderFormula._of(tree)
    if form in known:
        name, t = known[form]
        return Conjecture._make(str(formula), _holds_in(formula), tested, theorem=t if hasattr(t, "uses") else t.theorem, known_as=name)
    left = end - monotonic()
    if left <= 0:
        return None
    inner = tree
    while inner[0] == "forall":
        inner = inner[3]
    name = _write(inner).replace(",", "")
    t = work.follows(formula, seconds=min(each, left))
    if t is None:
        return None
    if name not in work:
        t = work.prove(name, formula, t._plan.saved() if t._plan else t.text or None)
    return Conjecture._make(str(formula), _holds_in(formula), tested, theorem=t)
