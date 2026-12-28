"""Decides what to try, and for how long, to prove a theorem in a theory without help."""

from time import monotonic

from ..logic.first_order import _write
from .automatic import Found, rebuild, turns
from .induction import Ideas
from .kernel import basic, same_form
from .search import find_proof

# ---------------------------------------------------------------------------
# A proof has one or more parts, the last of which shows the goal. The parts
# before it show small theorems that later parts can use. Each part is
#     (formula, which axiom like induction it uses, for which variable,
#      how many of the earlier parts it could use, record)
# where the record is what automatic.rebuild needs to make it again. A Plan with
# all parts can be saved, and gives the same proof without looking for it.
# ---------------------------------------------------------------------------

# About how many clauses a search looks at in a second. The searches take turns by this number and not by the clock, so that slow and fast
# computers find the same proofs, only not after the same time.
_IN_A_SECOND = 12000


class DoesNotFollow(Exception):
    """The goal doesn't follow, which is certain."""


class Plan:
    """names has the facts that were given, and parts is explained above."""

    def __init__(self, names, parts, lines):
        self.names, self.parts, self.lines = names, parts, lines

    def saved(self):
        return self.names, tuple(self.parts)


class Planner:
    """Proves things in a theory. script is a _Script, which makes the sequents that a proof can start from."""

    def __init__(self, script, theorems):
        self.script, self.theory = script, script.theory
        self.names = tuple(t.name for t in theorems)
        self.plain, self.sources, self.endless = [], [], []
        for t in theorems:
            if t.kind != "schema":
                self.plain.append(t._sequent)
                self.sources.append(t.name)
                script.cite(t._sequent, t.name)
            if t.kind == "schema" or self.theory._letters(t):
                self.endless.append(t)
        self.parts, self.shown, self.lemmas = [], [], []        # lemmas are sequents

    def ways(self, goal, count=None):
        """(name of an axiom or None, number of the variable, sequents to use, formula to show, what to do at the end)"""
        found = [(None, 0, self.plain + self.lemmas[:count], goal, lambda p: p)]
        for t in self.endless:                        # such as induction, for each variable in turn
            found += self.with_axiom(t, goal, count)
        return found

    def with_axiom(self, t, goal, count=None):
        from .script import _each_first, _in_order
        for names, part, k in _each_first(goal, self.theory._constants):
            form = self.theory._fitting(t, part)
            if form:
                p = self.theory._for_formula(t, *form)
                for name in sorted(names):
                    p = self.script.about(p, name)
                self.script.cite(p, t.name)
                yield (t.name, k, self.plain + self.lemmas[:count] + [p], part,
                       lambda q, names=names, k=k: _in_order(q, names, k, goal))

    def small(self, goal):
        """A proof with only small steps, or None."""
        ways = self.ways(goal)
        for effort in (1, 2):
            for _, _, given, part, ending in ways:
                p = find_proof(given, part, effort)
                if p is not None:
                    return ending(p)
        return None

    def done(self, goal, way, found):
        """A sequent for the goal, which is kept as a part of the plan."""
        name, k, given, _, ending = way
        count = len(given) - len(self.plain) - (name is not None)
        self.parts.append((goal, name, k, count, found.record))
        self.shown.append((goal, name, count, found.lines))
        return ending(found.sequent)

    def show(self, goal, seconds):
        """A sequent for the goal. None if it finds none in this time, and DoesNotFollow if there is none."""
        end = monotonic() + seconds
        ways = self.ways(goal)
        running = [self.begin(way, seconds) for way in ways]
        first = _IN_A_SECOND * min(1.0 if len(ways) == 1 else 0.4, seconds / (4 * len(ways)))
        p = self.take_turns(goal, running, first, end)
        self.short, self.missed = 0.4 * _IN_A_SECOND, False
        if p is None and len(ways) > 1:
            p = self.more_lemmas(goal, end)
        while p is None and (running or self.missed) and monotonic() < end:
            first *= 2
            p = self.take_turns(goal, running, first, end)
            if p is None and self.missed:             # it may have missed a small theorem that needs a longer search
                self.short *= 2
                p = self.more_lemmas(goal, end)
        return p

    def more_lemmas(self, goal, end):
        """Try all the small theorems, each for a short time, in at most half of the time that is left."""
        self.tried, self.missed = {same_form(goal)}, False
        return self.with_lemmas(goal, 3, monotonic() + (end - monotonic()) / 2)

    def begin(self, way, seconds):
        """(way, the search for it, a list with how many clauses it looked at)"""
        work = [0]
        return way, turns(way[2], way[3], seconds, work=work), work

    def take_turns(self, goal, running, clauses, end):
        """Go on with each search until it looked at this many more clauses."""
        for pair in list(running):
            way, search, work = pair
            stop = work[0] + clauses
            while work[0] < stop and monotonic() < end:
                found = next(search, "over")
                if found is None:
                    continue
                if found is False and not self.endless:
                    raise DoesNotFollow
                if isinstance(found, Found):
                    return self.done(goal, way, found)
                running.remove(pair)
                break
        return None

    def with_lemmas(self, goal, depth, end):
        """Look for small theorems first, and then show the goal with them."""
        if not depth:
            return None
        for t in self.endless:
            for number, way in enumerate(list(self.with_axiom(t, goal))):
                for _ in range(4):                    # each small theorem can show where the next one is missing
                    if monotonic() > end:
                        return None
                    ideas = Ideas([p.says for p in self.plain + self.lemmas], t._tree)
                    news = [tree for tree in ideas.after(basic(way[2][-1].says), way[3])
                            if same_form(tree) not in self.tried][:6]
                    for tree in news:
                        p = self.lemma(tree, depth, end)
                        if p is not None:
                            self.lemmas.append(p)
                            break
                    else:
                        break
                    way = list(self.with_axiom(t, goal))[number]        # now it has the new theorem too
                    p = self.one(goal, way, end)
                    if p is not None:
                        return p
        return None

    def lemma(self, tree, depth, end):
        """A sequent for a small theorem, or None."""
        self.tried.add(same_form(tree))
        for way in self.ways(tree):
            p = self.one(tree, way, end)
            if p is not None:
                return p
        return self.with_lemmas(tree, depth - 1, end)

    def one(self, goal, way, end):
        """The same in only one way, for a short time."""
        running = [self.begin(way, end - monotonic())]
        p = self.take_turns(goal, running, self.short, end)
        self.missed |= p is None and bool(running)        # it could still find one with more time
        return p

    def plan(self):
        """The Plan for what was shown last."""
        need, plain = {len(self.shown) - 1}, len(self.plain)
        for k in range(len(self.shown) - 1, -1, -1):
            if k in need:
                _, _, count, found = self.shown[k]
                need |= {source - plain for _, source, _ in found if type(source) is int and plain <= source < plain + count}
        return Plan(self.names, self.parts, self.told(need))

    def again(self, saved):
        """A sequent for the last part of a plan."""
        p = None
        for goal, name, k, count, record in saved:
            if p is not None:
                self.lemmas.append(p)
            way = self.ways(goal, count)[0] if name is None else \
                next(way for way in self.with_axiom(self.theory[name], goal, count) if way[1] == k)
            p = self.done(goal, way, rebuild(way[2], way[3], record))
        return p

    def told(self, need):
        """The proof in lines for people."""
        lines, names = [], {}
        for k in sorted(need):
            goal, axiom, count, found = self.shown[k]
            last = k == len(self.shown) - 1
            if len(need) > 1:
                names[k] = f"({len(names) + 1})"
                lines.append(("" if last else names[k] + " ") + _write(goal, symbols=True) + (f"   by {axiom}" if axiom else ""))
            elif axiom:
                lines.append(f"By {axiom}:")
            rows = []
            for number, (says, source, before) in enumerate(found, 1):
                if source is None:
                    why = "suppose the opposite"
                elif source is False:
                    why = "from " + ", ".join(str(j + 1) for j in before)
                elif source < len(self.plain):
                    why = self.sources[source]
                elif source - len(self.plain) < count:
                    why = names[source - len(self.plain)]
                else:
                    why = axiom
                rows.append((number, says, why))
            wide = min(60, max(len(says) for _, says, _ in rows))
            inner = "    " if len(need) > 1 else ""
            lines += [f"{inner}{number:>{len(str(len(rows)))}}. {says:<{wide}}   [{why}]" for number, says, why in rows]
        return "\n".join(lines)
