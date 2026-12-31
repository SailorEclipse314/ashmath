"""Checks gradients that go backwards, against those that go forwards, formulas and small steps: python tests/test_automatic_differentiation.py"""

import random

from checks import close, method_examples, raises, run
from ashmath import *


def numbers(count, seed, low=-2, high=2):
    r = random.Random(seed)
    return [Num(r.randint(low * 1000, high * 1000)) / 1000 for _ in range(count)]


def matrix(n, seed, m=None):
    v = numbers(n * (m or n), seed)
    return Matrix([v[k:k + (m or n)] for k in range(0, len(v), m or n)])


def test_examples():
    method_examples(ODEGradient)


def test_every_function():
    """Backwards must be the same as forwards, for each function by itself, and twice."""
    some = [sqrt, exp, ln, log, sin, cos, tan, sec, csc, cot, asin, acos, atan, asec, acsc, acot, sinh, cosh, tanh, sech, csch, coth, asinh, atanh, abs, gamma, erf, zeta, lambertw,
            lambda x: root(x, 3), lambda x: x**x, lambda x: 2**x, lambda x: x**3, lambda x: 1/x, lambda x: atan2(x, 3), lambda x: x % 1, lambda x: besselj(1, x),
            lambda x: floor(3*x) + x, lambda x: beta(x, 3), lambda x: real(exp(I*x)), lambda x: imag((x + 2*I)**3), lambda x: abs(x + I), lambda x: arg(1 + x*I),
            lambda x: conjugate(x*I)*x, lambda x: sign(x + 3*I).real]
    for f in some:
        x = Num("0.4") if f not in (asec, acsc) else Num("2.4")
        close(reverse_gradient(f, x), derivative(f)(x))
    for f in (exp, ln, tan, atan, lambda x: x**x, lambda x: abs(x + I), gamma):
        x = Num("0.4")
        close(reverse_gradient(lambda x: reverse_gradient(f, x), x), derivative(f, 2)(x), 40)
        close(derivative(lambda x: reverse_gradient(f, x))(x), derivative(f, 2)(x), 40)
        close(reverse_gradient(derivative(f), x), derivative(f, 2)(x), 40)


def test_several_inputs():
    def f(x, y, z):
        return x*y**2 + sin(x*z)/y - exp(y - z)*x
    at = numbers(3, 1)
    value, slopes = value_and_gradient(f, *at)
    close(value, f(*at))
    close(slopes, [partial(f, k)(*at) for k in range(3)])
    # the same numbers in other shapes
    close(reverse_gradient(lambda v: f(*v), Vector(at)), slopes)
    found = reverse_gradient(lambda d: f(d["a"], *d["b"]), {"a": at[0], "b": at[1:]})
    close([found["a"], found["b"]], [slopes[0], slopes[1:]])
    found = reverse_gradient(lambda v, how: f(*v) if how == "yes" else 0, at, "yes")
    close(found[0], slopes)
    assert found[1] == "yes"
    assert value_and_gradient(lambda x: 5, 3) == (5, 0)
    raises(TypeError, value_and_gradient, lambda x: "text", 1)
    raises(TypeError, value_and_gradient, lambda x: Vector(x, x), 1)
    raises(TypeError, value_and_gradient, sin)
    raises(TypeError, reverse_gradient, lambda x: x, Quantity("3 m"))


def test_loops_and_branches():
    def f(x):
        total = Num(0)
        for k in range(50):
            x = sin(x) + k*x/100 if x > 0 else x**2 + 1
            total += x/(k + 1)
        return total
    for x in ("0.3", "-1.2"):
        close(reverse_gradient(f, Num(x)), derivative(f)(Num(x)), 40)
    # very long chains must not use up Python's stack
    assert reverse_gradient(lambda x: sum([x]*20000), 1) == 20000

    def long(x):
        for _ in range(20000):
            x = x + 1
        return x*x
    assert reverse_gradient(long, 1) == 40002


def test_complex():
    for f in (exp, sin, lambda z: z**3 - I*z, lambda z: 1/(1 + z*z), sqrt):
        z = Num("0.4+0.7i")
        close(reverse_gradient(f, z), derivative(f)(z))
    raises(ValueError, reverse_gradient, abs, 1 + I)
    raises(ValueError, reverse_gradient, lambda z: conjugate(z), 1 + I)
    # real inputs, complex numbers on the way
    f = lambda x, y: abs((x + y*I)**3/(1 + x*I))**2
    close(reverse_gradient(f, Num(2), Num(3)), [partial(f, k)(2, 3) for k in range(2)])
    f = lambda x: exp(I*x)*x
    close(reverse_gradient(f, 2), derivative(f)(2))


def test_matrices():
    A, B, v = matrix(4, 1), matrix(4, 2), Vector(numbers(4, 3))
    E = lambda i, j: Matrix([[int((a, b) == (i, j)) for b in range(4)] for a in range(4)])
    back = lambda f: Matrix([[pushforward(f, A, E(i, j))[1] for j in range(4)] for i in range(4)])
    for f in (det, lambda M: inverse(M)[1, 2], lambda M: (M @ B @ M)[0, 3], lambda M: (M**3).trace(), lambda M: norm(solve(M, v)), lambda M: solve(M, B @ M)[1, 1],
              lambda M: dot(v, M @ v), lambda M: abs(M @ v), lambda M: expm(M)[0, 1], lambda M: det(M @ M.T + B)):
        gradient = reverse_gradient(f, A)
        close(gradient, back(f), 38)
        assert check_gradient(f, A) < Num("1e-30")
    close(reverse_gradient(det, A), det(A)*inverse(A).T, 40)
    # a matrix without an inverse still has a derivative of its determinant
    close(reverse_gradient(det, Matrix([[1, 2], [2, 4]])), Matrix([[4, -2], [-2, 1]]))
    close(derivative(lambda x: det(Matrix([[x, 2], [2, 4]])))(1), 4)
    raises(ZeroDivisionError, reverse_gradient, lambda M: inverse(M)[0, 0], Matrix([[1, 2], [2, 4]]))
    # complex ones
    C = A + I*B
    f = lambda M: det(M) + (inverse(M) @ B)[0, 1]
    close(reverse_gradient(f, C), Matrix([[pushforward(f, C, E(i, j))[1] for j in range(4)] for i in range(4)]), 40)
    f = lambda x: abs(det(A + x*I*B))
    close(reverse_gradient(f, 2), derivative(f)(2), 40)
    # not square
    P, Q = matrix(2, 5, 3), matrix(3, 6, 2)
    f = lambda P, Q: (P @ Q).trace()
    close(reverse_gradient(f, P, Q), [Q.T, P.T])
    # second derivatives through products and solutions
    f = lambda x: solve(Matrix([[x, 1], [1, -1]]), Vector(1, 2))[0]                # 3/(x + 1)
    close([derivative(derivative(f))(2), reverse_gradient(lambda x: reverse_gradient(f, x), 2), derivative(lambda x: reverse_gradient(f, x))(2)], [Num(2)/9]*3)
    f = lambda x: (Matrix([[x, 1], [1, -1]]) @ Matrix([[x, 1], [x, -1]]))[0, 0]
    assert derivative(derivative(f))(2) == 2 == reverse_gradient(lambda x: reverse_gradient(f, x), 2)


def test_eigenvalues():
    A = matrix(4, 8)
    S = A + A.T
    values = eigenvalues(S)
    for k in range(4):
        v = eigenvectors(S)[k][2][0]
        close(reverse_gradient(lambda M: eigenvalues(M)[k], S), Matrix([[a*b/dot(v, v) for b in v] for a in v]), 40)
    close(reverse_gradient(lambda M: sum(eigenvalues(M)), A), Matrix.identity(4), 40)
    close(derivative(lambda x: eigenvalues(Matrix([[x, 1], [1, 3]]))[0])(2), (1 + 1/sqrt(5))/2)
    close(derivative(derivative(lambda x: eigenvalues(Matrix([[x, 1], [1, 3]]))[0]))(2), -2/sqrt(5)**3, 40)
    raises(ZeroDivisionError, reverse_gradient, lambda M: eigenvalues(M)[0], Matrix.identity(2))
    assert len(values) == 4


def test_solvers():
    for how in (lambda f, x: derivative(f)(x), reverse_gradient):
        close(how(lambda a: find_root(lambda x: x**2 - a, 1), 2), 1/sqrt(8))
        close(how(lambda a: find_root(lambda x: cos(x) - a*x, (0, 1)), 1), -dottie_number()/(1 + sin(dottie_number())))
        close(how(lambda a: find_root(lambda x, y: [x*y - a, x - y], [1, 2])[0], 2), 1/sqrt(8))
        close(how(lambda a: find_root([lambda x, y: x*y - a, lambda x, y: x - y], [1, 2])[0], 2), 1/sqrt(8))
        close(how(lambda a: polyroots([1, 0, -a])[1], 2), 1/sqrt(8))
        close(how(lambda a: integral(0, 1, lambda x: exp(a*x)), 2), (exp(2) + 1)/4, 13)
        close(how(lambda a: integral(a, a**2, lambda x: exp(a*x)), Num("1.2")), derivative(lambda a: (exp(a**3) - exp(a**2))/a)(Num("1.2")), 13)
        close(how(lambda a: integral(-inf, inf, lambda x: exp(-a*x*x)), 2), -sqrt(pi()/32), 13)
        close(how(lambda a: integral(0, 1, lambda x, y: x*exp(a*y), n=2), 1), Num(1)/2, 13)
        close(how(lambda a: integral(0, 1, lambda x: integral(0, x, lambda y: a**2*x*y, precision=25)), 3), Num(6)/8, 13)
        close(how(lambda a: nsum(lambda k: 1/k**a, 1, inf), 2), derivative(zeta)(2), 40)
        close(how(lambda a: nsum(lambda k: a**k, 0, inf), Num("0.5")), 4)
        close(how(lambda a: nsum(lambda k: a*k, 1, 10), 3), 55)
        close(how(lambda a: minimize(lambda x: (x - a)**2 + a*x, 0).x, 2), Num(1)/2)
        close(how(lambda a: maximize(lambda x: a*x - x**4, 1).value, 4), 1)
        close(how(lambda a: minimize(lambda x, y: (x - a)**2 + (y - a*x)**2 + y**2, [0, 0]).value, 2), Num(32)/9, 40)
        close(how(lambda a: minimize(lambda x: a*x, (1, 2)).x, 3), 0)
        close(how(lambda a: abs(fft([a, a**2, 1, 2])[1])**2, 3), derivative(lambda a: (a - 1)**2 + (a**2 - 2)**2)(3))
        close(how(lambda a: ifft([a, 1, 1])[1].real, 3), Num(1)/3)
        close(how(lambda a: sum(convolve([a*k for k in range(20)], [a]*20)), 3), 6*20*190, 40)
        # second derivatives
        close(how(lambda b: how(lambda a: find_root(lambda x: x**2 - a, 1), b), 2), -1/sqrt(128))
        close(how(lambda b: how(lambda a: find_root(lambda x, y: [x*y - a, x - y], [1, 2])[0], b), 2), -1/sqrt(128))
        close(how(lambda b: how(lambda a: integral(0, 1, lambda x: x*exp(a*x)), b), 0), Num(1)/4, 13)
        close(how(lambda b: how(lambda a: minimize(lambda x: x**4/4 - a*x, 1).x, b), 1), -Num(2)/9, 40)
    raises(ZeroDivisionError, reverse_gradient, lambda a: find_root(lambda x: (x - a)**2, 1), 2)
    raises(TypeError, reverse_gradient, lambda a: solve_ode(lambda t, y: a*y, 0, 1)(1), 2)
    raises(TypeError, derivative(lambda a: solve_ode(lambda t, y: a*y, 0, 1)(1)), 2)
    raises(TypeError, derivative(lambda a: minimize(lambda x, y: x + y, [a, 1], zero=lambda x, y: x*y - a).value), 2)


def test_pullback_and_pushforward():
    f = lambda v: Vector(v[0]*v[1], sin(v[2]), v[0] + v[2]**2, 7)
    x, d, w = Vector(numbers(3, 4)), Vector(numbers(3, 5)), Vector(numbers(4, 6))
    J = Matrix([[x[1], x[0], 0], [0, 0, cos(x[2])], [1, 0, 2*x[2]], [0, 0, 0]])
    value, change = pushforward(f, x, d)
    close([value, change], [f(x), J @ d])
    value, back = pullback(f, x)
    close([value, back(w)], [f(x), J.T @ w])
    raises(ValueError, back, Vector(1, 2))
    raises(ValueError, pushforward, f, x, Vector(1, 2))
    value, change = pushforward(lambda a, b: {"sum": a + b, "times": [a*b]}, (2, 3), (1, 1))
    assert value == {"sum": 5, "times": [6]} and change == {"sum": 2, "times": [5]}


def test_hessians():
    f = lambda x, y, z: x*y**2 + exp(x*z)/y
    at, d = numbers(3, 9), Vector(numbers(3, 10))
    H = hessian(f)(*at)
    close(hessian_times(lambda v: f(*v), Vector(at), d), H @ d)
    close(hessian_times(f, tuple(at), tuple(d)), H @ d)
    A = matrix(3, 11)
    D = matrix(3, 12)
    inv = inverse(A)
    want = det(A)*((inv @ D).trace()*inv - inv @ D @ inv).T                          # how det(A) A**-T changes
    close(hessian_times(det, A, D), want, 38)


def test_sparse_jacobian():
    n = 30

    def f(v):
        return [v[i]**2*v[(i + 1) % n] - (sin(v[i - 1]) if i else 0) for i in range(n)]
    x = Vector(numbers(n, 13))
    J = sparse_jacobian(f, x)
    assert J.count == 3*n - 1
    for i in range(n):
        close(J[i, i], 2*x[i]*x[(i + 1) % n])
        close(J[i, (i + 1) % n], x[i]**2)
    runs = [0]

    def wide(v):                                                 # one answer needs all inputs: better backwards
        runs[0] += 1
        return Vector([sum(v)**2] + [3*c for c in v])
    J = sparse_jacobian(wide, x)
    assert runs == [1] and J.count == 2*n
    close(J[0, 5], 2*sum(x))

    def tall(v):                                                 # one input is in all answers: better forwards
        runs[0] += 1
        return Vector([v[0]*c for c in v])
    runs[0] = 0
    J = sparse_jacobian(tall, x)
    assert runs[0] <= 4 and J.count == 2*n - 1
    close([J[7, 0], J[7, 7], J[0, 0]], [x[7], x[0], 2*x[0]])
    g = lambda v: sum(v[i]*v[i + 1]**2 for i in range(3))
    close(sparse_jacobian(lambda v: reverse_gradient(g, v), Vector(1, 2, 3, 4)).to_matrix(), hessian(lambda a, b, c, d: g([a, b, c, d]))(1, 2, 3, 4))
    A = matrix(3, 14)
    close(sparse_jacobian(lambda v: solve(A, v), Vector(1, 2, 3)).to_matrix(), inverse(A))


def test_own_rules():
    calls = []

    def cube(x):
        calls.append(x)
        return x**3
    f = with_slopes(cube, lambda x: 3*x**2)
    assert f(2) == 8 and derivative(f)(2) == 12 == reverse_gradient(f, 2)
    assert all(isinstance(x, (int, Num)) for x in calls)         # it never saw anything else
    assert derivative(derivative(f))(2) == 12
    length = with_slopes(lambda v, k: k*abs(v), lambda v, k: k*v/abs(v), lambda v, k: abs(v))
    close(reverse_gradient(lambda v, k: length(v, k)**2, Vector(3, 4), 2), [Vector(24, 32), 100])
    raises(TypeError, with_slopes, sin)
    raises(TypeError, f, 1, 2)
    assert check_gradient(with_slopes(lambda x: x**3, lambda x: 2*x**2), 2) == Num("0.5")
    assert check_gradient(lambda v: sin(v[0])*v[1], Vector(1, 2)) < Num("1e-30")


def test_checkpointed():
    r = Num("3.7")

    def steps(x, r):
        for _ in range(20):
            x = Vector(r*x[0]*(1 - x[0]), x[1] + x[0])
        return x

    def many(step):
        def f(x, r):
            v = Vector(x, 0)
            for _ in range(5):
                v = step(v, r)
            return v[1]
        return f
    saved = checkpointed(steps)
    close(value_and_gradient(many(steps), Num("0.3"), r), value_and_gradient(many(saved), Num("0.3"), r), 30)
    close(pushforward(lambda x: many(saved)(x, r), Num("0.3"), 1)[1], reverse_gradient(many(saved), Num("0.3"), r)[0], 30)
    f = lambda x: checkpointed(lambda x: x**3)(x)
    assert reverse_gradient(lambda x: reverse_gradient(f, x), 2) == 12 == derivative(lambda x: reverse_gradient(f, x))(2)
    raises(ValueError, reverse_gradient, lambda a: checkpointed(lambda x: a*x)(a), 2)


def test_ode_gradient():
    g = ode_gradient(lambda t, y, k: -k*y, 0, 3, 2, [Num("0.5")])
    close([g.value, g.initial[0], g.parameters[0], g.t1, g.t0], [3*exp(-1), exp(-1), -6*exp(-1), -Num("1.5")*exp(-1), Num("1.5")*exp(-1)], 13)
    swing = lambda t, a, v, k: Vector(v, -k*sin(a))

    def end(a, v, k, t0=0, t1=2):
        return solve_ode(lambda t, a, v: swing(t, a, v, k), t0, [a, v], precision=30)(t1)[0]
    g = ode_gradient(swing, 0, [1, 0], 2, [9], loss=lambda a, v: a, precision=20)
    h = Num("1e-6")
    small = lambda f: (f(h) - f(-h))/(2*h)
    close(g.value, end(1, 0, 9), 19)
    close([*g.initial, g.parameters[0], g.t0, g.t1], [small(lambda h: end(1 + h, 0, 9)), small(lambda h: end(1, h, 9)), small(lambda h: end(1, 0, 9 + h)),
                                                       small(lambda h: end(1, 0, 9, t0=h)), small(lambda h: end(1, 0, 9, t1=2 + h))], 9)
    # backwards in time, with an if, and no time at all
    g = ode_gradient(lambda t, y: y if y > 0 else -y, 1, 2, 0)
    close([g.value, g.initial[0]], [2*exp(-1), exp(-1)], 13)
    assert g.parameters is None
    g = ode_gradient(lambda t, x, y: Vector(y, x), 0, [1, 2], 0, loss=lambda x, y: x*y)
    assert g.value == 2 and g.initial == Vector(2, 1)
    raises(ValueError, ode_gradient, lambda t, y: y, 0, 1, 1, [2])
    raises(ValueError, ode_gradient, lambda t, x, y: Vector(x, y), 0, [1, 2], 1)


if __name__ == "__main__":
    run(globals())
