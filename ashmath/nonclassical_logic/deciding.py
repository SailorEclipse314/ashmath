"""Finds a Kripke model where a formula of modal logic holds, or shows that there is none."""

from ..logic.solver import _Solver

__all__ = []

# ---------------------------------------------------------------------------
# Formulas are the trees of logic/reading.py. Here a diamond is written with "not" and a box, so there are only boxes.
#
# Within one world, a formula is a statement about variables and boxes that are each true or false, which the SAT solver
# can handle. What is left is that a true box must hold in all worlds that can be seen, and that a false box needs a
# world where it fails. There are two methods for this:
#
# _by_labels, for logics where nothing leads back to where you came from. A world is named after what must hold in it, so
# there are only finitely many. A world that turns out to be impossible is reported to those that need it, which then look
# for something else. What is left at the end is a model.
#
# _by_places, for logics where worlds see each other. All worlds that could be needed are written down first, with a
# variable for "it exists", and one question to the SAT solver settles everything.
# ---------------------------------------------------------------------------

# What the arrows of each logic are like: reflexive, serial, symmetric, transitive, euclidean, and "ends" if no way goes on forever.
_LOGICS = {"K": "", "D": "serial", "T": "reflexive", "KB": "symmetric", "KDB": "serial symmetric", "B": "reflexive symmetric",
           "K4": "transitive", "D4": "serial transitive", "S4": "reflexive transitive", "GL": "transitive ends",
           "K5": "euclidean", "D5": "serial euclidean", "K45": "transitive euclidean", "KD45": "serial transitive euclidean",
           "S5": "reflexive symmetric transitive euclidean"}
_LOGICS = {name: frozenset(text.split()) for name, text in _LOGICS.items()}
_OTHER_NAMES = {"KT": "T", "M": "T", "KD": "D", "KTB": "B", "KT4": "S4", "KD4": "D4", "KD5": "D5", "D45": "KD45", "KT5": "S5",
                "KT45": "S5", "KW": "GL", "G": "GL"}


def _logic_of(name):
    if not isinstance(name, str):
        raise TypeError(f"a logic is a name such as 'S4', not {type(name).__name__}")
    name = _OTHER_NAMES.get(name.upper(), name.upper())
    if name not in _LOGICS:
        raise ValueError(f"there is no logic {name!r}. There are {', '.join(_LOGICS)}")
    return name


def _boxes_only(tree):
    """The same formula, with "not box not" for each diamond."""
    op = tree[0]
    if op == "var":
        return tree
    parts = [_boxes_only(part) for part in tree[1:]]
    if isinstance(op, tuple) and op[0] == "diamond":
        return ("not", (("box", op[1]), _opposite(parts[0])))
    return (op, *parts)


def _opposite(tree):
    return tree[1] if tree[0] == "not" else ("not", tree)


class _Clauses:
    """Collects clauses for the SAT solver. A literal is 2v or, for the opposite, 2v + 1."""

    def __init__(self):
        self.count, self.clauses = 0, []

    def new(self):
        self.count += 1
        return 2 * (self.count - 1)

    def literal(self, tree, atom, known):
        """A literal that is true just when the formula is. atom gives one for a variable or box."""
        op = tree[0]
        if op == "not":
            return self.literal(tree[1], atom, known) ^ 1
        if tree in known:
            return known[tree]
        clauses = self.clauses
        if op == "var" or isinstance(op, tuple):
            x = atom(tree)
        elif op in ("true", "false"):
            x = self.new()
            clauses.append([x if op == "true" else x ^ 1])
        elif op in ("and", "or", "->"):
            parts = [self.literal(part, atom, known) for part in tree[1:]]
            if op == "->":
                parts[0] ^= 1
            x, side = self.new(), op == "and"              # "and" is "or" with everything turned around
            clauses.append([y ^ side for y in parts] + [x ^ (not side)])
            clauses.extend([y ^ (not side), x ^ side] for y in parts)
        else:
            x, *rest = (self.literal(part, atom, known) for part in tree[1:])
            for y in rest:
                z = self.new()
                clauses.extend([[z ^ 1, x, y], [z ^ 1, x ^ 1, y ^ 1], [z, x ^ 1, y], [z, x, y ^ 1]])
                x = z
            if op == "<->":
                x ^= 1
        known[tree] = x
        return x

    def solver(self):
        solver = _Solver(self.count)
        for clause in self.clauses:
            solver.add(clause)
        return solver


def _find_model(tree, logic):
    """(number of worlds, {agent: pairs}, {name: worlds}) with the formula true in world 0, or None if there is none."""
    rules, tree = _LOGICS[logic], _boxes_only(tree)
    return (_by_places if rules & {"symmetric", "euclidean"} else _by_labels)(tree, rules)


# ---------------------------------------------------------------------------
# Worlds that are named after what must hold in them
# ---------------------------------------------------------------------------

class _Labelled:

    def __init__(self, label, rules):
        self.parents, self.children, self.possible = set(), [], True
        clauses, known, self.names, self.boxes = _Clauses(), {}, {}, {}
        new = []

        def atom(tree):
            x = clauses.new()
            if tree[0] == "var":
                self.names[tree[1]] = x
            else:
                self.boxes[tree] = x
                new.append(tree)
            return x

        for tree in label:
            clauses.clauses.append([clauses.literal(tree, atom, known)])
        while new and "reflexive" in rules:                # what is true in all worlds is true here
            tree = new.pop()
            clauses.clauses.append([self.boxes[tree] ^ 1, clauses.literal(tree[1], atom, known)])
        self.solver = clauses.solver()
        for x in self.boxes.values():                      # a true box needs no world, so try that first
            self.solver.last[x >> 1] = 0


def _by_labels(tree, rules):
    start = frozenset([tree])
    worlds = {start: _Labelled(start, rules)}
    todo = [start]
    while todo:
        label = todo.pop()
        world = worlds[label]
        while world.possible:
            if not world.solver.solve():
                world.possible = False
                todo.extend(world.parents)
                break
            value = world.solver.value
            true, false = {}, []
            for box, x in world.boxes.items():
                if value[x] == 1:
                    true.setdefault(box[0], []).append(box)
                else:
                    false.append(box)
            needed = [(box[0], box) for box in false]
            if "serial" in rules:
                needed += [(sign, None) for sign in true if all(sign != other for other, _ in needed)]
            world.children = []
            for sign, box in needed:
                seen = true.get(sign, [])
                child = {b[1] for b in seen}
                if "transitive" in rules:
                    child.update(seen)
                if box:
                    child.add(_opposite(box[1]))
                    if "ends" in rules:                    # the last world where it fails
                        child.add(box)
                child = frozenset(child)
                if child not in worlds:
                    worlds[child] = _Labelled(child, rules)
                    todo.append(child)
                if not worlds[child].possible:
                    clause = [world.boxes[b] ^ 1 for b in seen] + ([world.boxes[box]] if box else [])
                    world.solver.add(clause)
                    break
                worlds[child].parents.add(label)
                world.children.append((sign[1], child))
            else:
                break
    if not worlds[start].possible:
        return None
    number, todo = {start: 0}, [start]
    for label in todo:
        for _, child in worlds[label].children:
            if child not in number:
                number[child] = len(number)
                todo.append(child)
    arrows, values = {}, {}
    for label, k in number.items():
        for agent, child in worlds[label].children:
            arrows.setdefault(agent, set()).add((k, number[child]))
        for name, x in worlds[label].names.items():
            if worlds[label].solver.value[x] == 1:
                values.setdefault(name, set()).add(k)
    for agent in _agents_in(tree):
        arrows[agent] = _completed(arrows.get(agent, set()), len(number), rules)
    return len(number), arrows, values


def _agents_in(tree):
    found, todo = set(), [tree]
    while todo:
        tree = todo.pop()
        if isinstance(tree[0], tuple):
            found.add(tree[0][1])
        if tree[0] != "var":
            todo.extend(tree[1:])
    return sorted(found)


def _completed(pairs, count, rules):
    """The arrows with those that the logic needs as well."""
    rows = [0] * count
    for a, b in pairs:
        rows[a] |= 1 << b
    for a in range(count):
        if "reflexive" in rules or "serial" in rules and not rows[a]:
            rows[a] |= 1 << a
    if "transitive" in rules and "euclidean" not in rules:
        for b in range(count):
            for a in range(count):
                if rows[a] >> b & 1:
                    rows[a] |= rows[b]
    return {(a, b) for a in range(count) for b in range(count) if rows[a] >> b & 1}


# ---------------------------------------------------------------------------
# All worlds that could be needed, written down at once
# ---------------------------------------------------------------------------

class _Sight:
    """The worlds that one or more worlds can see. A box is true if it holds in all of them that exist."""

    def __init__(self, agent, also=None):
        self.agent, self.also = agent, also        # new worlds go to "also" too
        self.home = also                           # what these worlds see themselves, if the logic is euclidean
        self.members, self.boxes = [], {}


class _Place:

    def __init__(self, exists, agent=None, parent=None, home=None):
        self.exists, self.agent, self.parent, self.home = exists, agent, parent, home
        self.names, self.known, self.sights = {}, {}, {}


def _by_places(tree, rules):
    clauses = _Clauses()
    yes = clauses.new()
    clauses.clauses.append([yes])
    places, todo = [_Place(yes)], []

    def new_place(sight, home, parent, exists):
        place = _Place(exists, sight.agent, parent, home)
        places.append(place)
        join(sight, place)
        return place

    def join(sight, place):
        sight.members.append(place)
        todo.extend((x, place, inner) for inner, x in sight.boxes.items())
        if sight.also:
            join(sight.also, place)

    def sight_of(place, agent):
        """The worlds that this one sees."""
        if agent in place.sights:
            return place.sights[agent]
        if "euclidean" in rules and place.agent == agent:              # all that were seen from the same world see each other
            sight = home = place.home
        elif "euclidean" in rules:
            home = _Sight(agent)
            home.home = home
            sight = home if rules & {"transitive"} else _Sight(agent, also=home)
        else:
            sight, home = _Sight(agent), None
        place.sights[agent] = sight
        if sight is not place.home:
            if "reflexive" in rules:
                join(sight, place)
            if "symmetric" in rules and "euclidean" not in rules and place.agent == agent:
                join(sight, place.parent)
            if "serial" in rules and not sight.members:
                new_place(sight, home, place, yes)
        return sight

    def literal(place, tree):
        def atom(tree):
            if tree[0] == "var":
                return place.names.setdefault(tree[1], clauses.new())
            sight, inner = sight_of(place, tree[0][1]), tree[1]
            if inner not in sight.boxes:
                x = sight.boxes[inner] = clauses.new()
                todo.extend((x, member, inner) for member in sight.members)
                exists = clauses.new()
                other = new_place(sight, sight.home, place, exists)
                clauses.clauses.append([x, exists])                    # if the box is false, there is a world where it fails
                todo.append((None, other, inner))
                failing[other, inner] = x
            return sight.boxes[inner]
        return clauses.literal(tree, atom, place.known)

    failing = {}
    clauses.clauses.append([literal(places[0], tree)])
    while todo:
        x, place, inner = todo.pop()
        if x is None:
            clauses.clauses.append([failing[place, inner], literal(place, inner) ^ 1])
        else:
            clauses.clauses.append([x ^ 1, place.exists ^ 1, literal(place, inner)])
    solver = clauses.solver()
    if not solver.solve():
        return None
    value = solver.value

    # Only what can be reached matters. Worlds that the logic lets see each other do so.
    def seen_from(place, agent):
        sight = place.sights.get(agent)
        if sight is None and "euclidean" in rules and place.agent == agent:
            sight = place.home
        if sight is not None:
            found = sight.members
        elif "symmetric" in rules and place.agent == agent:
            found = [place.parent]
        else:
            found = []
        return [other for other in found if value[other.exists] == 1]
    agents, number, order = _agents_in(tree), {places[0]: 0}, [places[0]]
    arrows = {agent: set() for agent in agents}
    for place in order:
        for agent in agents:
            for other in seen_from(place, agent):
                if other not in number:
                    number[other] = len(order)
                    order.append(other)
                arrows[agent].add((number[place], number[other]))
    values = {}
    for place, k in number.items():
        for name, x in place.names.items():
            if value[x] == 1:
                values.setdefault(name, set()).add(k)
    return len(order), {agent: _completed(pairs, len(order), rules) for agent, pairs in arrows.items()}, values
