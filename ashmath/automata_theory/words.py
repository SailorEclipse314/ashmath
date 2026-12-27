"""Words and their symbols, and what all machines with states have in common."""

__all__ = []


def _letters(word):
    """The symbols of a word: a text, or a list of anything that can be in a set."""
    if isinstance(word, (str, list, tuple)):
        return tuple(word)
    raise TypeError(f"a word must be a text or a list, not {type(word).__name__}")


def _word(letters):
    """The symbols as a text if each one is a single letter, and as a tuple otherwise."""
    letters = tuple(letters)
    return "".join(letters) if all(isinstance(c, str) and len(c) == 1 for c in letters) else letters


def _in_order(items):
    """Sorted if that is possible, and otherwise in the order they come in."""
    items = list(dict.fromkeys(items))
    try:
        return sorted(items)
    except TypeError:
        return items


def _states(given):
    """One state or a set of them, as a list."""
    return list(given) if isinstance(given, (set, frozenset, list)) else [given]


def _count(n, what, least=0):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"{what} must be a whole number, not {type(n).__name__}")
    if n < least:
        raise ValueError(f"{what} must be {least} or more")
    return n


class _Machine:
    """Something with states and arrows between them, which Plot.draw can show."""

    __slots__ = ()

    def _arrows(self):
        """(state, state, what is written at the arrow) for each step, the starts, and the states with a second ring."""
        raise NotImplementedError

    def _diagram(self):
        """The DirectedGraph with one edge for all arrows between the same states. Its weight k stands for entry k - 1
        of the texts. Then come these texts, the starts and the states with a second ring."""
        from ..graph_theory import DirectedGraph
        arrows, starts, ends = self._arrows()
        texts = {}
        for p, q, text in arrows:
            texts.setdefault((p, q), []).append(text)
        edges = [(p, q, k + 1) for k, (p, q) in enumerate(texts)]
        joined = [("; " if any("," in t for t in some) else ", ").join(dict.fromkeys(some)) for some in texts.values()]
        return DirectedGraph(edges, on=self._shown_states()), joined, list(starts), set(ends)

    def _shown_states(self):
        return self.states

    def graph(self):
        """The states as a DirectedGraph, with an edge wherever a step leads from one to another."""
        from ..graph_theory import DirectedGraph
        return DirectedGraph(list(dict.fromkeys((p, q) for p, q, _ in self._arrows()[0])), on=self.states)
