"""Umbral calculus: Sheffer sequences, shift-invariant operators and the umbral map.

Run it with: python tests/test_umbral.py
"""

from checks import close, raises, run

from ashmath import (
    Matrix, Num, Polynomial, PowerSeries, ShefferSequence, ShiftInvariantOperator, appell_sequence, atan, bell,
    bernfrac, bernoulli, bernpoly, binomial, binomial_sequence, eulerpoly, exp, factorial,
    falling_factorial, falling_powers, from_falling_powers, hermite, laguerre, ln, pi, rising_factorial, sin, stirling1, stirling2,
    umbral, umbral_sequence)

X = Polynomial([0, 1])
NAMES = ["powers", "falling", "rising", "central", "abel", "touchard", "bessel", "mittag_leffler", "laguerre",
         "bernoulli", "euler", "bernoulli_second", "hermite", "hermite_e"]
MIXED = ShefferSequence(lambda t: 2 + sin(t), lambda t: atan(3*t))


def product(factors):
    out = Polynomial([1])
    for f in factors:
        out = out * f
    return out


def test_known_sequences():
    known = {
        "powers": lambda n: product([X] * n),
        "falling": lambda n: falling_factorial(X, n) + Polynomial([0]),
        "rising": lambda n: rising_factorial(X, n) + Polynomial([0]),
        "central": lambda n: product([X] * (n > 0) + [X + Num(n)/2 - j for j in range(1, n)]),
        "abel": lambda n: product([X] * (n > 0) + [X - n] * (n - 1)),
        "touchard": lambda n: Polynomial([stirling2(n, k) for k in range(n + 1)]),
        "laguerre": lambda n: laguerre(n) * factorial(n),
        "bernoulli": bernpoly, "euler": eulerpoly, "hermite": hermite}
    for name, right in known.items():
        S = umbral_sequence(name)
        for n in range(12):
            assert S[n] == right(n), (name, n)
    for n in range(8):
        assert umbral_sequence("laguerre", 2)[n] == laguerre(n, 2) * factorial(n)
        assert umbral_sequence("abel", "1/2")[n] == product([X] * (n > 0) + [X - Num(n)/2] * (n - 1))
    assert umbral_sequence("bessel")[4] == Polynomial([0, 15, 15, 6, 1])
    assert umbral_sequence("mittag_leffler")[3] == Polynomial([0, 4, 0, 8])
    assert umbral_sequence("bernoulli_second")[2] * 6 == Polynomial([-1, 0, 6])
    assert umbral_sequence("hermite_e")[4] == Polynomial([3, 0, -6, 0, 1])
    assert umbral_sequence("bernoulli")[40] == bernpoly(40)
    raises(ValueError, umbral_sequence, "nothing")
    raises(ValueError, umbral_sequence, "falling", 2)


def test_rules():
    """What every Sheffer sequence does."""
    for S in [umbral_sequence(name) for name in NAMES] + [MIXED]:
        P, y = S.associated, Num("1.5")
        for n in range(7):
            assert S.lowering(S[n]) == (S[n - 1] * n if n else 0)
            assert S.raising(S[n]) == S[n + 1]
            assert S.expand(S[n]) == [0] * n + [1]
            moved = ShiftInvariantOperator(lambda D: exp(D * 3/2))(S[n])
            assert moved == sum((S[k] * (binomial(n, k) * P[n - k](y)) for k in range(n + 1)), Polynomial([0]))
        assert P.is_binomial()
        p = Polynomial([3, 0, "0.25", -1, 7])
        c = S.expand(p)                               # exact, from QQ
        assert all(PowerSeries(p)[i] == sum((c[k] * PowerSeries(S[k])[i] for k in range(5)), c[0] * 0) for i in range(5))


def test_generating():
    S = ShefferSequence.from_generating(lambda t: 1/(1 - t), lambda t: ln(1 + t))
    assert S[2] == X*X + X + 2                        # 1/(1 - t)*(1 + t)**x
    assert S.f.agrees(PowerSeries(lambda k: (1 if k else 0, factorial(k))))
    assert ShefferSequence(S.g, S.f).agrees(S)
    B = umbral_sequence("bernoulli")
    assert ShefferSequence.from_generating(B.A, B.B).agrees(B)
    assert B.A[4] == PowerSeries([(-1, 720)])[0]


def test_composition():
    falling, touchard = umbral_sequence("falling"), umbral_sequence("touchard")
    assert falling.compose(touchard).agrees(umbral_sequence("powers"))
    assert falling.inverse().agrees(touchard)
    assert falling.matrix(6) == Matrix([[stirling1(n, k) for k in range(6)] for n in range(6)])
    for S, T in ((MIXED, umbral_sequence("laguerre")), (umbral_sequence("hermite"), umbral_sequence("bernoulli"))):
        both = S.compose(T)
        for n in range(7):
            assert both[n] == umbral(S[n], T)
        close(both.matrix(7), S.matrix(7) * T.matrix(7))
        assert S.compose(S.inverse()).agrees(umbral_sequence("powers"), 10)
    raises(TypeError, falling.compose, 3)


def test_kinds():
    assert [name for name in NAMES if umbral_sequence(name).is_appell()] == \
        ["powers", "bernoulli", "euler", "hermite_e"]
    assert [name for name in NAMES if not umbral_sequence(name).is_binomial()] == \
        ["laguerre", "bernoulli", "euler", "bernoulli_second", "hermite", "hermite_e"]
    assert repr(MIXED).startswith("<Sheffer sequence")
    assert repr(binomial_sequence(lambda t: exp(t) - 1)) == \
        "<binomial sequence 1, x, x**2 - x, x**3 - 3*x**2 + 2*x, ...>"
    assert appell_sequence([1, 0, (1, 2)])[2] == X*X - 1
    raises(ValueError, appell_sequence, sin)          # starts with 0
    raises(ValueError, binomial_sequence, exp)
    raises(ValueError, binomial_sequence, lambda t: t**2)
    raises(ValueError, binomial_sequence, lambda t: pi()*t)
    raises(TypeError, binomial_sequence, None)
    raises(ValueError, lambda: MIXED[-1])
    raises(TypeError, lambda: MIXED == MIXED)
    raises(TypeError, iter, MIXED)


def test_operators():
    D = ShiftInvariantOperator([0, 1])
    delta = ShiftInvariantOperator(lambda D: exp(D) - 1)
    p = Polynomial([1, -2, 0, 5, "0.5"])
    assert D(p) == p.derivative() and (D**3)(p) == p.derivative().derivative().derivative()
    assert delta(p) == through_falling(p)
    assert (delta * D)(p) == delta(D(p)) and (delta + D)(p) == delta(p) + D(p)
    assert (1 - delta)(p) == p - delta(p) and (2 * delta)(p) == delta(p) * 2 and (-delta)(p) == -delta(p)
    assert (1 / (1 + D))((1 + D)(p)) == p
    assert delta.is_delta() and not (1 + D).is_delta()
    assert delta.sequence().agrees(umbral_sequence("falling"))
    assert binomial_sequence(delta).agrees(umbral_sequence("falling"))
    assert delta.expand(D).agrees(PowerSeries([1, 1]).ln())
    assert (D / delta).agrees(umbral_sequence("bernoulli").A)
    assert D(Polynomial([5])) == 0
    assert repr(delta - D).startswith("<operator D**2/2 + D**3/6")
    raises(ValueError, lambda: 1 / D)
    raises(ValueError, D, sin)
    raises(TypeError, lambda: D == D)


def through_falling(p):
    """The difference of p, by its falling powers."""
    c = falling_powers(p)                             # each falling_factorial(x, n) becomes n times the one below
    return from_falling_powers([k * v for k, v in enumerate(c)][1:])


def test_umbral():
    for n in range(2, 12):
        assert umbral(lambda B: (B + 1)**n - B**n, bernfrac) == 0
        assert umbral(lambda B: (B + 1)**n, bell) == bell(n + 1)
        assert umbral(X, [0, 7]) == 7
    assert umbral(lambda x: x**2/2 + 3, bernoulli) == Num(37)/12
    assert umbral(lambda x: x**3, umbral_sequence("falling")) == umbral_sequence("falling")[3]
    assert umbral(lambda x: x + 1, lambda k: X if k else 4) == X + 4
    assert umbral(lambda x: 0, bell) == 0
    raises(ValueError, umbral, lambda x: x**3, [1, 2, 3])
    raises(ValueError, umbral, sin, bell)
    raises(ValueError, umbral, lambda x: x, lambda k: pi())
    raises(TypeError, umbral, lambda x: x, 5)


if __name__ == "__main__":
    run(globals())
