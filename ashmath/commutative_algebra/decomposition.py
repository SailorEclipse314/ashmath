"""Primary decomposition of ideals of polynomials: which curves, surfaces and points a set of equations consists of, and how often each counts.

The method is that of Gianni, Trager and Zacharias. Take as many variables u as possible that no polynomial of the ideal is made of alone. Over the field of
fractions in u, the ideal has finitely many zeros. There, for any combination l of the other variables, the polynomial of smallest
degree that has l as a zero is found and factored, and that splits the ideal. What the fractions lose is where some h(u) is 0, so the ideal with h added is next.

Fractions in u are never written down: it is all done with Groebner bases for an order that looks at the other variables first.
"""

from itertools import combinations

from ..abstract_algebra.ideals import Ideal
from ..abstract_algebra.many_variables import _divides, groebner, ManyVariables
from ..abstract_algebra.rings import MatrixRing, RingElement
from ..core.randomness import Random

__all__ = []


def saturated(I, f):
    """The elements that some power of f takes into I."""
    R = I.ring
    if not f:
        return Ideal(R, 1)
    if f.is_unit():
        return I
    t = "t"
    while t in R.names:
        t += "_"
    S = ManyVariables(R.base, (t,) + R.names, "block 1")     # t f = 1
    one = S._sub(S._one, S._mul(S._read(S.variables[0]), S._read(f)))
    found = groebner(S, [S._read(g) for g in I.generators] + [one])
    return Ideal(R, *[RingElement(R, R._make({m[1:]: c for m, c in a})) for a in found if not a[0][0][0]])


def saturated_by_ideal(I, J):
    """The elements that some power of the ideal J takes into I."""
    out = None
    for f in J.generators:
        part = saturated(I, f)
        out = part if out is None else out & part
    return Ideal(I.ring, 1) if out is None else out


class _OverFractions:
    """Work with ideals of K(u)[x], given by generators in K[u, x]."""

    def __init__(self, R, free):
        self.R = R
        self.x = [n for i, n in enumerate(R.names) if i not in free]
        self.u = [n for i, n in enumerate(R.names) if i in free]

    def _ring(self, first, others, k):
        return ManyVariables(self.R.base, tuple(first) + tuple(others), f"block {k}")

    def basis(self, I):
        """(ring with the x first, a Groebner basis for that order)"""
        S = self._ring(self.x, self.u, len(self.x))
        return S, groebner(S, [S._read(g) for g in I.generators])

    def size(self, I):
        """The dimension of K(u)[x] modulo this, as a vector space over K(u)."""
        S, found = self.basis(I)
        k = len(self.x)
        leads = [a[0][0][:k] for a in found]
        if any(not any(m) for m in leads):
            return 0
        count, todo = 0, [(0,) * k]
        seen = set(todo)
        for m in todo:                                       # it grows
            if any(_divides(n, m) for n in leads):
                continue
            count += 1
            for i in range(k):
                n = m[:i] + (m[i] + 1,) + m[i + 1:]
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
        return count

    def leading(self, I):
        """A polynomial h(u): if it isn't 0, nothing is lost by the fractions."""
        S, found = self.basis(I)
        k, h = len(self.x), self.R(1)
        for a in found:
            m = a[0][0][:k]
            if any(b is not a and _divides(b[0][0][:k], m) and b[0][0][:k] != m for b in found):
                continue                                     # not needed over K(u)
            c = self.R(RingElement(S, S._make({(0,) * k + n[k:]: x for n, x in a if n[:k] == m})))
            for g, _ in c.factor()[1]:
                if h.degree() < 0 or not g.divides(h):
                    h = h * g
        return h

    def polynomial_of(self, I, l):
        """[(factor, power), ...] of the polynomial p(z) over K(u) of smallest degree with p(l) in I, with l put in for z again. Third is the degree of the factor in z."""
        z = "z"
        while z in self.R.names:
            z += "_"
        S = self._ring(self.x + [z], self.u, len(self.x))    # the x first, then z and u
        T = ManyVariables(self.R.base, (z,) + tuple(self.u), "block 1")
        gap = S._sub(S._read(S.variables[len(self.x)]), S._read(l))
        found = groebner(S, [S._read(g) for g in I.generators] + [gap])
        k = len(self.x)
        small = [T._make({m[k:]: c for m, c in a}) for a in found if not any(a[0][0][:k])]
        small = [RingElement(T, a) for a in groebner(T, small)]
        p = min(small, key=lambda f: f.degree(z))
        out, values = [], [l] + [getattr(self.R, n) for n in self.u]
        for f, k in p.factor()[1]:
            d = f.degree(z)
            if d:
                if not f.derivative(z):
                    raise ValueError("this needs a root of a variable, which only happens for finite fields. That isn't supported")
                out.append((self.R(f(*values)), k, d))
        return out

    def with_radical(self, I):
        """I with the polynomials of each x without multiple factors: the radical over K(u) (Seidenberg)."""
        more = []
        for n in self.x:
            f = self.R(1)
            for g, _, _ in self.polynomial_of(I, getattr(self.R, n)):
                f = f * g
            more.append(f)
        return Ideal(self.R, *I.generators, *more)

    def split(self, I):
        """[(Q, P), ...]: primary ideals Q over K(u) whose intersection is I, and their prime ideals P."""
        out, chance = [], Random(3)
        first = [getattr(self.R, n) for n in self.x]
        todo = [(I, self.with_radical(I), 0)]
        while todo:
            Q, P, tries = todo.pop()
            if tries < len(first):
                l = first[-1 - tries]
            else:
                size = 1 + (tries - len(first)) // 2
                l = sum((chance.randint(-size, size) * x for x in first[:-1]), first[-1])
                for _ in range((tries - len(first)) // 5):   # small finite fields can need products
                    l = l + chance.choice(first) * chance.choice(self.R.variables) ** chance.randint(1, 4)
            if tries > 60:
                raise ArithmeticError("no combination of the variables tells the zeros apart, as this finite field is too small")
            found = self.polynomial_of(Q, l)
            if len(found) == 1:
                if self.size(P) == found[0][2]:              # l generates the quotient, which is a field then
                    out.append((Q, P))
                else:
                    todo.append((Q, P, tries + 1))
                continue
            for f, k, _ in found:
                todo.append((Ideal(self.R, *Q.generators, f ** k), Ideal(self.R, *P.generators, f), tries))
        return out


def _free_variables(I):
    """As many variables as possible such that no leading term is made of them only."""
    leads = [{i for i, k in enumerate(g.value[0][0]) if k} for g in I.groebner_basis("grevlex")]
    n = len(I.ring.names)
    for size in range(n, -1, -1):
        for free in combinations(range(n), size):
            if not any(lead <= set(free) for lead in leads):
                return set(free)


def _tidy(I):
    """The same ideal with its Groebner basis as generators."""
    return Ideal(I.ring, *I.groebner_basis())


def _with_power(J, f):
    """(J + f^k, whole) with whole = J : f^infinity, so that J is the intersection of both."""
    whole, power = saturated(J, f), f
    while not all(g * power in J for g in whole.generators):
        power = power * f
    return Ideal(J.ring, *J.generators, power), whole


def _two_halves(J):
    """Two larger ideals whose intersection is J, if a factor of one of its generators gives such."""
    if len(J.generators) < 2:
        return None
    for g in J.generators:
        factors = [f for f, _ in g.factor()[1]]
        if len(factors) > 1:
            for f in factors:
                whole = saturated(J, f)
                if not whole.is_everything() and not J.contains(whole):
                    return _with_power(J, f)
    return None


def primary_parts(I):
    """[(Q, P), ...]: primary ideals whose intersection is I, with their primes. None can be left out, and the primes are different."""
    R = I.ring
    if I.is_everything():
        return []
    if I.is_zero():
        return [(I, I)]
    if len(I.generators) == 1:
        return [(Ideal(R, f ** k), Ideal(R, f)) for f, k in I.generators[0].factor()[1]]
    found, so_far, todo = [], Ideal(R, 1), [I]
    while todo:
        J = _tidy(todo.pop())
        if J.is_everything() or J.contains(so_far):
            continue
        halves = _two_halves(J)
        if halves:
            todo += halves
            continue
        work = _OverFractions(R, _free_variables(J))
        for Q, P in work.split(J):
            Q, P = saturated(Q, work.leading(Q)), saturated(P, work.leading(P))
            if not Q.contains(so_far):
                found.append((Q, P))
                so_far = so_far & Q
        if I.contains(so_far):
            break
        todo.append(_with_power(J, work.leading(J))[0])
    joined = []
    for Q, P in found:
        for k, (other, prime) in enumerate(joined):
            if prime == P:
                joined[k] = other & Q, P
                break
        else:
            joined.append((Q, P))
    k = 0
    while k < len(joined):                                   # leave out what the others do already
        rest = Ideal(R, 1)
        for j, (Q, _) in enumerate(joined):
            if j != k:
                rest = rest & Q
        if len(joined) > 1 and joined[k][0].contains(rest):
            joined.pop(k)
        else:
            k += 1
    return _sorted([(_tidy(Q), _tidy(P)) for Q, P in joined])


def _sorted(parts):
    return sorted(parts, key=lambda t: (-t[1].dimension(), len(t[1].generators), repr(t[1])))


def smallest_primes(I):
    """The primes over I that have no other one inside: the pieces of the set where I is 0."""
    R = I.ring
    if I.is_everything():
        return []
    if I.is_zero():
        return [I]
    out, todo = [], [I]
    while todo:
        J = _tidy(todo.pop())
        if J.is_everything() or any(J.contains(P) for P in out):
            continue
        # a product is 0 where one of its factors is
        parts = None
        for g in J.generators:
            factors = [f for f, _ in g.factor()[1]]
            if len(factors) > 1 or factors[0].degree() < g.degree():
                parts = factors
                break
        if parts:
            todo += [Ideal(R, *J.generators, f) for f in parts]
            continue
        if len(J.generators) == 1:
            out.append(J)
            continue
        work = _OverFractions(R, _free_variables(J))
        h = work.leading(J)
        for _, P in work.split(J):
            out.append(saturated(P, work.leading(P)))
        if not h.is_unit():
            todo.append(Ideal(R, *J.generators, h))
    kept = []
    for k, P in enumerate(out):
        if not any(P.contains(Q) and (j < k or not Q.contains(P)) for j, Q in enumerate(out) if j != k):
            kept.append((None, _tidy(P)))
    return [P for _, P in _sorted(kept)]


def radical_of(I):
    """All elements with a power in I."""
    out = Ideal(I.ring, 1)
    for P in smallest_primes(I):
        out = out & P
    return _tidy(out)


def multiplicity(I, point):
    """How often a point counts as a zero of I."""
    R = I.ring
    if len(point) != len(R.names):
        raise ValueError(f"this needs {len(R.names)} numbers")
    point = [R.base(c) for c in point]
    if any(g(*point) for g in I.generators):
        return 0
    here = Ideal(R, *[x - c for x, c in zip(R.variables, point)])
    others = saturated_by_ideal(I, here)                     # all other zeros
    f = next((g for g in others.generators if g(*point)), None)
    if f is None:
        raise ValueError("this point is on a curve or surface of zeros, so it doesn't count finitely often")
    return len(saturated(I, f).monomial_basis())


def singular_part(I):
    """The ideal with the determinants of the derivatives added."""
    R = I.ring
    size = len(R.names) - I.dimension()
    if I.is_everything() or not size:
        return Ideal(R, 1)
    generators = [g for g in I.generators]
    rows = [[g.derivative(n) for n in R.names] for g in generators]
    M = MatrixRing(R, size)
    more = [M([[row[i] for i in places] for row in some]).det()
            for some in combinations(rows, size) for places in combinations(range(len(R.names)), size)]
    return _tidy(Ideal(R, *generators, *more))
