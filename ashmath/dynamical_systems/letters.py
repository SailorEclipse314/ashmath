"""Orbits as sequences of letters: subshifts and their entropy."""

from ..core.expressions import _Formula, _K, _simplify, Expr
from ..core.functions import ln
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..linear_algebra.eigen import eigenvalues

__all__ = ["Subshift"]


class Subshift:
    """All endless sequences of letters in which only some letters may follow each other, with the map that leaves out the first letter.

    Parameters
    ----------
    A : Matrix or list of list
        A[i][j] is how many ways there are to go from i to j: 0 if j may not follow i, and usually 1 if it may.
    letters : str or list, optional
        Names for the rows. The numbers from 0 if you leave them out.

    Raises
    ------
    ValueError
        If the matrix isn't square or has something else than whole numbers of 0 or more.

    See Also
    --------
    Subshift.without : From words that must not occur.
    IteratedMap : Many chaotic maps are the same as a subshift, seen through letters for the places.
    RegularExpression : Finite words with rules.

    Notes
    -----
    It is also called a subshift of finite type or a topological Markov chain. The sequences go on in both directions, or only to the right: that makes no difference
    for what is counted here.

    Examples
    --------
    No two ones next to each other:

    >>> golden = Subshift.without("11", letters="01")
    >>> golden
    <subshift with 2 states and entropy 0.481212>
    >>> golden.words(3)
    ['000', '001', '010', '100', '101']
    >>> [golden.count_periodic(n) for n in range(1, 8)]
    [1, 3, 4, 7, 11, 18, 29]
    >>> golden.zeta_function()
    lambda t: 1/(1 - t**2 - t)
    """

    def __init__(self, A, letters=None):
        rows = [[_whole_number(v, "an entry") for v in row] for row in getattr(A, "entries", A)]
        if not rows or any(len(row) != len(rows) for row in rows) or any(v < 0 for row in rows for v in row):
            raise ValueError("the matrix must be square, with whole numbers of 0 or more")
        self.rows = rows
        self.letters = list(letters) if letters is not None else list(range(len(rows)))
        if len(self.letters) != len(rows):
            raise ValueError("there must be a letter for each row")
        self._ends = self.letters                      # what a state adds to a word

    @classmethod
    def without(cls, *words, letters=None):
        """All sequences of the letters in which none of these words occurs. letters is a text, those in the words if you leave it out."""
        letters = "".join(sorted(set("".join(words)))) if letters is None else letters
        if any(not w or set(w) - set(letters) for w in words):
            raise ValueError("the words must be made of the letters, and not be empty")
        size = max([len(w) for w in words] + [2]) - 1
        states = [""]
        for _ in range(size):
            states = [s + c for s in states for c in letters if not any((s + c).endswith(w) for w in words)]
        follow = [[int(s[1:] == t[:-1] and not any(w in s + t[-1] for w in words)) for t in states] for s in states]
        keep = set(range(len(states)))                 # only states with a way in and a way out, again and again
        while True:
            good = {i for i in keep if any(follow[i][j] for j in keep) and any(follow[j][i] for j in keep)}
            if good == keep:
                break
            keep = good
        if not keep:
            raise ValueError("no endless sequence is left")
        keep = sorted(keep)
        out = cls([[follow[i][j] for j in keep] for i in keep], [states[i] for i in keep])
        out._ends = [states[i][-1] for i in keep]
        return out

    @property
    def matrix(self):
        """The matrix that says what may follow what."""
        return Matrix(self.rows)

    def _power(self, k):
        n = range(len(self.rows))
        out, base = [[int(i == j) for j in n] for i in n], self.rows

        def times(A, B):
            columns = list(zip(*B))
            return [[sum(a * b for a, b in zip(r, c)) for c in columns] for r in A]
        while k:
            if k % 2:
                out = times(out, base)
            base, k = times(base, base), k // 2
        return out

    def count_periodic(self, n):
        """How many sequences are the same after leaving out n letters."""
        n = _whole_number(n, "n")
        if n < 1:
            raise ValueError("n must be 1 or more")
        return sum(row[i] for i, row in enumerate(self._power(n)))

    def count_words(self, n):
        """How many paths with n states there are. If a state is one letter, these are the words of n letters."""
        n = _whole_number(n, "n")
        if n < 1:
            raise ValueError("n must be 1 or more")
        return sum(map(sum, self._power(n - 1)))

    def words(self, n):
        """All words with n letters that can occur, in order."""
        n = _whole_number(n, "n")
        if n < 1:
            raise ValueError("n must be 1 or more")
        parts, long = [str(s) for s in self.letters], isinstance(self.letters[0], str)
        size = len(parts[0]) if long and all(len(s) == len(parts[0]) for s in parts) else 1
        if n <= size:
            return sorted({s[k:k + n] for s in parts for k in range(size - n + 1)})
        ways = [(s, i) for i, s in enumerate(parts)]
        for _ in range(n - size):
            ways = [(w + str(self._ends[j]), j) for w, i in ways for j, v in enumerate(self.rows[i]) if v]
        return sorted({w for w, _ in ways})

    def _growth(self):
        old = Num.precision
        try:
            Num.precision = old + 10
            return max(abs(v) for v in eigenvalues(self.matrix))
        finally:
            Num.precision = old

    def entropy(self):
        """The topological entropy: the number of words with n letters grows like exp(entropy*n). It is ln of the largest eigenvalue."""
        size = self._growth()
        if not size:
            raise ValueError("there is no endless sequence")
        value = ln(size) + 0
        return value if abs(value) > Num(10) ** (5 - Num.precision) else Num(0)

    def is_transitive(self):
        """Can every state be reached from every other? Then some orbit comes close to everything."""
        n = len(self.rows)
        for forward in (True, False):
            seen, waiting = {0}, [0]
            while waiting:
                i = waiting.pop()
                for j in range(n):
                    if j not in seen and (self.rows[i][j] if forward else self.rows[j][i]):
                        seen.add(j)
                        waiting.append(j)
            if len(seen) < n:
                return False
        return bool(any(self.rows[0]))

    def is_mixing(self):
        """Can every state be reached from every other in the same number of steps?"""
        n = len(self.rows)
        reach = [[bool(v) for v in row] for row in self.rows]
        k = 1
        while k < n * n - 2 * n + 2:                   # Wielandt: that many steps are always enough
            reach, k = [[any(a and b for a, b in zip(r, c)) for c in zip(*reach)] for r in reach], 2 * k
        return all(map(all, reach))

    def zeta_function(self):
        """The zeta function of Artin and Mazur, as a formula in t. It holds the numbers of periodic sequences: its ln is the sum of
        count_periodic(n)*t**n/n."""
        traces, c = [self.count_periodic(k) for k in range(1, len(self.rows) + 1)], [1]
        for k in range(1, len(self.rows) + 1):         # the determinant of 1 - t A, with Newton's identities
            c.append(-sum(traces[j - 1] * c[k - j] for j in range(1, k + 1)) // k)
        t, bottom = Expr("x", 0), _K(0)
        for k, v in enumerate(c):
            bottom = bottom + v * t**k if k else bottom + v
        return _Formula(_simplify(1 / bottom), ["t"])

    def parry_measure(self):
        """The Markov chain that visits everything as evenly as possible, as (chances of the states, matrix of the chances to go from one to
        the next). Its entropy is the topological entropy. The subshift must be transitive."""
        if not self.is_transitive():
            raise ValueError("this needs a transitive subshift")
        from .resting_points import _null_vector
        n, old = range(len(self.rows)), Num.precision
        try:
            Num.precision = old + 15
            size, small = self._growth(), Num(10) ** -old
            right = _null_vector([[self.rows[i][j] - (size if i == j else 0) + Num(0) for j in n] for i in n], small)
            left = _null_vector([[self.rows[j][i] - (size if i == j else 0) + Num(0) for j in n] for i in n], small)
            total = sum((a * b for a, b in zip(left, right)), Num(0))
            chances = [a * b / total for a, b in zip(left, right)]
            steps = [[self.rows[i][j] * right[j] / (size * right[i]) for j in n] for i in n]
        finally:
            Num.precision = old
        return [v + 0 for v in chances], Matrix([[v + 0 for v in row] for row in steps])

    def __repr__(self):
        try:
            entropy = self.entropy()
        except ValueError:
            return f"<subshift with {len(self.rows)} states, without endless sequences>"
        n = len(self.rows)
        return f"<subshift with {n} state{'s' * (n > 1)} and entropy {entropy:.6}>"
